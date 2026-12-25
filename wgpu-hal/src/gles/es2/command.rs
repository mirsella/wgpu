use alloc::{sync::Arc, vec::Vec};
use core::{mem, ops::Range};

use super::{
    buffer::Binding,
    device::PipelineLayout,
    pipeline::Pipeline,
    texture::{linear_to_srgb, Texture},
    Api, BindGroup, Buffer, RenderPipeline, TextureView, Unsupported,
};
use crate::DeviceError;

/// What a pass renders to. Queues turn the commands into GL calls.
#[derive(Debug)]
pub(super) struct Attachment<T> {
    pub texture: Texture,
    pub mip_level: u32,
    /// `None` keeps the contents.
    pub clear_value: Option<T>,
}

impl<T> Attachment<T> {
    fn new(view: &TextureView, ops: crate::AttachmentOps, clear_value: T) -> Self {
        Self {
            texture: view.texture.clone(),
            mip_level: view.mip_level,
            // Clearing also saves the GPU from loading contents that do not matter.
            clear_value: (!ops.contains(crate::AttachmentOps::LOAD)).then_some(clear_value),
        }
    }
}

#[derive(Debug)]
pub(super) enum Command {
    BeginPass {
        color: Option<Attachment<[f32; 4]>>,
        depth: Option<Attachment<f32>>,
        extent: wgt::Extent3d,
    },
    SetPipeline(Arc<Pipeline>),
    SetBindGroup {
        index: usize,
        group: BindGroup,
        dynamic_offsets: Vec<wgt::DynamicOffset>,
    },
    SetVertexBuffer(usize, Binding),
    SetIndexBuffer(Binding, wgt::IndexFormat),
    SetViewport([i32; 4], [f32; 2]),
    SetScissor([i32; 4]),
    SetBlendConstant([f32; 4]),
    Draw {
        first_vertex: u32,
        vertex_count: u32,
        instances: Range<u32>,
    },
    DrawIndexed {
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
        instances: Range<u32>,
    },

    ClearBuffer(Buffer, Range<usize>),
    CopyBufferToBuffer {
        source: Buffer,
        target: Buffer,
        copy: crate::BufferCopy,
    },
    CopyBufferToTexture {
        source: Buffer,
        target: Texture,
        copy: crate::BufferTextureCopy,
    },
    CopyTextureToTexture {
        source: Texture,
        target: Texture,
        copy: crate::TextureCopy,
    },
    CopyTextureToBuffer {
        source: Texture,
        target: Buffer,
        copy: crate::BufferTextureCopy,
    },
}

#[derive(Debug, Default)]
pub struct CommandBuffer(pub(super) Vec<Command>);

#[derive(Debug)]
pub struct CommandEncoder(pub(super) CommandBuffer);

impl CommandEncoder {
    fn push(&mut self, command: Command) {
        self.0 .0.push(command);
    }
}

impl crate::CommandEncoder for CommandEncoder {
    type A = Api;

    unsafe fn begin_encoding(&mut self, _label: crate::Label) -> Result<(), DeviceError> {
        Ok(())
    }

    unsafe fn discard_encoding(&mut self) {
        self.0 .0.clear();
    }

    unsafe fn end_encoding(&mut self) -> Result<CommandBuffer, DeviceError> {
        Ok(mem::take(&mut self.0))
    }

    unsafe fn reset_all<I>(&mut self, _command_buffers: I) {}

    // GL keeps track of what depends on what.
    unsafe fn transition_buffers<'a, T>(&mut self, _barriers: T)
    where
        T: Iterator<Item = crate::BufferBarrier<'a, Buffer>>,
    {
    }

    unsafe fn transition_textures<'a, T>(&mut self, _barriers: T)
    where
        T: Iterator<Item = crate::TextureBarrier<'a, Texture>>,
    {
    }

    unsafe fn clear_buffer(&mut self, buffer: &Buffer, range: crate::MemoryRange) {
        let range = range.start as usize..range.end as usize;
        self.push(Command::ClearBuffer(buffer.clone(), range));
    }

    unsafe fn copy_buffer_to_buffer<T>(&mut self, src: &Buffer, dst: &Buffer, regions: T)
    where
        T: Iterator<Item = crate::BufferCopy>,
    {
        for copy in regions {
            self.push(Command::CopyBufferToBuffer {
                source: src.clone(),
                target: dst.clone(),
                copy,
            });
        }
    }

    unsafe fn copy_texture_to_texture<T>(
        &mut self,
        src: &Texture,
        _src_usage: wgt::TextureUses,
        dst: &Texture,
        regions: T,
    ) where
        T: Iterator<Item = crate::TextureCopy>,
    {
        for copy in regions {
            self.push(Command::CopyTextureToTexture {
                source: src.clone(),
                target: dst.clone(),
                copy,
            });
        }
    }

    unsafe fn copy_buffer_to_texture<T>(&mut self, src: &Buffer, dst: &Texture, regions: T)
    where
        T: Iterator<Item = crate::BufferTextureCopy>,
    {
        for copy in regions {
            self.push(Command::CopyBufferToTexture {
                source: src.clone(),
                target: dst.clone(),
                copy,
            });
        }
    }

    unsafe fn copy_texture_to_buffer<T>(
        &mut self,
        src: &Texture,
        _src_usage: wgt::TextureUses,
        dst: &Buffer,
        regions: T,
    ) where
        T: Iterator<Item = crate::BufferTextureCopy>,
    {
        for copy in regions {
            self.push(Command::CopyTextureToBuffer {
                source: src.clone(),
                target: dst.clone(),
                copy,
            });
        }
    }

    unsafe fn begin_query(&mut self, set: &Unsupported, _index: u32) {
        match *set {}
    }

    unsafe fn end_query(&mut self, set: &Unsupported, _index: u32) {
        match *set {}
    }

    unsafe fn write_timestamp(&mut self, set: &Unsupported, _index: u32) {
        match *set {}
    }

    unsafe fn reset_queries(&mut self, set: &Unsupported, _range: Range<u32>) {
        match *set {}
    }

    unsafe fn copy_query_results(
        &mut self,
        set: &Unsupported,
        _range: Range<u32>,
        _buffer: &Buffer,
        _offset: wgt::BufferAddress,
        _stride: wgt::BufferSize,
    ) {
        match *set {}
    }

    unsafe fn begin_render_pass(
        &mut self,
        desc: &crate::RenderPassDescriptor<Unsupported, TextureView>,
    ) -> Result<(), DeviceError> {
        self.push(Command::BeginPass {
            color: desc.color_attachments.iter().flatten().next().map(|color| {
                let wgt::Color { r, g, b, a } = color.clear_value;
                let view = color.target.view;
                let encode = |value| match view.is_srgb {
                    true => linear_to_srgb(value as f32),
                    false => value as f32,
                };
                let clear_value = [encode(r), encode(g), encode(b), a as f32];
                Attachment::new(view, color.ops, clear_value)
            }),
            depth: desc.depth_stencil_attachment.as_ref().map(|depth| {
                Attachment::new(depth.target.view, depth.depth_ops, depth.clear_value.0)
            }),
            extent: desc.extent,
        });
        Ok(())
    }

    unsafe fn end_render_pass(&mut self) {}

    unsafe fn set_bind_group(
        &mut self,
        _layout: &PipelineLayout,
        index: u32,
        group: &BindGroup,
        dynamic_offsets: &[wgt::DynamicOffset],
    ) {
        self.push(Command::SetBindGroup {
            index: index as usize,
            group: group.clone(),
            dynamic_offsets: dynamic_offsets.to_vec(),
        });
    }

    unsafe fn set_immediates(&mut self, _layout: &PipelineLayout, _offset: u32, _data: &[u32]) {
        unreachable!("the limit for immediates is 0")
    }

    unsafe fn insert_debug_marker(&mut self, _label: &str) {}
    unsafe fn begin_debug_marker(&mut self, _group_label: &str) {}
    unsafe fn end_debug_marker(&mut self) {}

    unsafe fn set_render_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.push(Command::SetPipeline(pipeline.0.clone()));
    }

    unsafe fn set_index_buffer<'a>(
        &mut self,
        binding: crate::BufferBinding<'a, Buffer>,
        format: wgt::IndexFormat,
    ) {
        self.push(Command::SetIndexBuffer(Binding::new(&binding), format));
    }

    unsafe fn set_vertex_buffer<'a>(
        &mut self,
        index: u32,
        binding: crate::BufferBinding<'a, Buffer>,
    ) {
        self.push(Command::SetVertexBuffer(
            index as usize,
            Binding::new(&binding),
        ));
    }

    unsafe fn set_viewport(&mut self, rect: &crate::Rect<f32>, depth_range: Range<f32>) {
        self.push(Command::SetViewport(
            [rect.x, rect.y, rect.w, rect.h].map(|value| value as i32),
            [depth_range.start, depth_range.end],
        ));
    }

    unsafe fn set_scissor_rect(&mut self, rect: &crate::Rect<u32>) {
        let rect = [rect.x, rect.y, rect.w, rect.h].map(|value| value as i32);
        self.push(Command::SetScissor(rect));
    }

    /// No format has stencil bits.
    unsafe fn set_stencil_reference(&mut self, _value: u32) {}

    unsafe fn set_blend_constants(&mut self, color: &[f32; 4]) {
        self.push(Command::SetBlendConstant(*color));
    }

    unsafe fn draw(
        &mut self,
        first_vertex: u32,
        vertex_count: u32,
        first_instance: u32,
        instance_count: u32,
    ) {
        self.push(Command::Draw {
            first_vertex,
            vertex_count,
            instances: first_instance..first_instance + instance_count,
        });
    }

    unsafe fn draw_indexed(
        &mut self,
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
        first_instance: u32,
        instance_count: u32,
    ) {
        self.push(Command::DrawIndexed {
            first_index,
            index_count,
            base_vertex,
            instances: first_instance..first_instance + instance_count,
        });
    }

    unsafe fn draw_mesh_tasks(&mut self, _x: u32, _y: u32, _z: u32) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_indirect(&mut self, _: &Buffer, _: wgt::BufferAddress, _: u32) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_indexed_indirect(&mut self, _: &Buffer, _: wgt::BufferAddress, _: u32) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_mesh_tasks_indirect(&mut self, _: &Buffer, _: wgt::BufferAddress, _: u32) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_indirect_count(&mut self, _: &Buffer, _: u64, _: &Buffer, _: u64, _: u32) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_indexed_indirect_count(
        &mut self,
        _: &Buffer,
        _: u64,
        _: &Buffer,
        _: u64,
        _: u32,
    ) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn draw_mesh_tasks_indirect_count(
        &mut self,
        _: &Buffer,
        _: u64,
        _: &Buffer,
        _: u64,
        _: u32,
    ) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn begin_compute_pass(&mut self, _desc: &crate::ComputePassDescriptor<Unsupported>) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn end_compute_pass(&mut self) {}

    unsafe fn set_compute_pipeline(&mut self, pipeline: &Unsupported) {
        match *pipeline {}
    }

    unsafe fn dispatch(&mut self, _count: [u32; 3]) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn dispatch_indirect(&mut self, _buffer: &Buffer, _offset: wgt::BufferAddress) {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn build_acceleration_structures<'a, T>(&mut self, _count: u32, _descriptors: T)
    where
        Api: 'a,
        T: IntoIterator<
            Item = crate::BuildAccelerationStructureDescriptor<'a, Buffer, Unsupported>,
        >,
    {
        unreachable!("{NOT_REPORTED}")
    }

    unsafe fn place_acceleration_structure_barrier(
        &mut self,
        _: crate::AccelerationStructureBarrier,
    ) {
    }

    unsafe fn read_acceleration_structure_compact_size(&mut self, set: &Unsupported, _: &Buffer) {
        match *set {}
    }

    unsafe fn copy_acceleration_structure_to_acceleration_structure(
        &mut self,
        src: &Unsupported,
        _dst: &Unsupported,
        _copy: wgt::AccelerationStructureCopy,
    ) {
        match *src {}
    }

    unsafe fn set_acceleration_structure_dependencies(_: &[&CommandBuffer], _: &[&Unsupported]) {}
}

const NOT_REPORTED: &str = "wgpu-core rejects what the adapter does not report";
