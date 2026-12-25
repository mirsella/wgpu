use alloc::{sync::Arc, vec::Vec};
use core::{ptr::NonNull, sync::atomic::Ordering, time::Duration};

use glow::HasContext as _;

use super::{
    buffer::Binding, pipeline::Slot, texture::Texture, Api, Buffer, CommandBuffer, CommandEncoder,
    ProgramCache, Queue, RenderPipeline, Sampler, Shared, TextureView, Unsupported,
};
use crate::{AtomicFenceValue, DeviceError};

#[derive(Debug)]
pub struct ShaderModule(pub(super) crate::NagaShader);

/// The entries in the order of their bindings, which bind groups keep.
#[derive(Debug)]
pub struct BindGroupLayout(Vec<wgt::BindGroupLayoutEntry>);

/// The bindings of each group.
#[derive(Debug)]
pub struct PipelineLayout(Vec<Vec<u32>>);

impl PipelineLayout {
    pub(super) fn slot(&self, binding: naga::ResourceBinding) -> Slot {
        let group = binding.group as usize;
        Slot {
            group,
            index: self.0[group]
                .binary_search(&binding.binding)
                .expect("the layout has all bindings of the shaders"),
        }
    }
}

#[derive(Debug)]
pub(super) enum Resource {
    UniformBuffer {
        binding: Binding,
        /// Which of the dynamic offsets belongs to it.
        dynamic_offset: Option<usize>,
    },
    Texture {
        texture: Texture,
        has_mips: bool,
    },
    Sampler(Sampler),
}

#[derive(Clone, Debug)]
pub struct BindGroup(pub(super) Arc<[Resource]>);

/// Queues signal it when they return, because GL keeps the order of everything after that.
#[derive(Debug)]
pub struct Fence(AtomicFenceValue);

impl Fence {
    pub(super) fn signal(&self, value: crate::FenceValue) {
        self.0.store(value, Ordering::Release);
    }
}

#[derive(Debug)]
pub struct Device {
    shared: Arc<Shared>,
}

impl Device {
    pub(super) fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

fn unsupported(what: &str) -> DeviceError {
    log::error!("OpenGL ES 2.0 does not implement {what}");
    DeviceError::Unexpected
}

impl crate::Device for Device {
    type A = Api;

    unsafe fn create_buffer(&self, desc: &crate::BufferDescriptor) -> Result<Buffer, DeviceError> {
        Ok(Buffer::new(desc.size as usize))
    }

    unsafe fn destroy_buffer(&self, buffer: Buffer) {
        let copies = core::mem::take(&mut *buffer.copies());
        if copies.iter().any(Option::is_some) {
            let gl = self.shared.context.lock();
            for copy in copies.into_iter().flatten() {
                unsafe { gl.delete_buffer(copy.raw) };
            }
        }
    }

    unsafe fn add_raw_buffer(&self, _buffer: &Buffer) {}

    unsafe fn map_buffer(
        &self,
        buffer: &Buffer,
        range: crate::MemoryRange,
    ) -> Result<crate::BufferMapping, DeviceError> {
        assert!(
            buffer.copies().iter().all(Option::is_none),
            "vertex and index buffers cannot be mapped"
        );
        let bytes = &mut buffer.bytes()[range.start as usize..range.end as usize];
        Ok(crate::BufferMapping {
            ptr: NonNull::from(bytes).cast(),
            is_coherent: true,
        })
    }

    unsafe fn unmap_buffer(&self, _buffer: &Buffer) {}
    unsafe fn flush_mapped_ranges<I>(&self, _buffer: &Buffer, _ranges: I) {}
    unsafe fn invalidate_mapped_ranges<I>(&self, _buffer: &Buffer, _ranges: I) {}

    unsafe fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> Result<Texture, DeviceError> {
        unsafe { Texture::new(&self.shared.context.lock(), desc) }
    }

    unsafe fn destroy_texture(&self, texture: Texture) {
        unsafe { texture.delete(&self.shared.context.lock()) };
    }

    unsafe fn add_raw_texture(&self, _texture: &Texture) {}

    unsafe fn create_texture_view(
        &self,
        texture: &Texture,
        desc: &crate::TextureViewDescriptor,
    ) -> Result<TextureView, DeviceError> {
        let mip_level = desc.range.base_mip_level;
        if mip_level > 0 && !self.shared.renders_to_mips {
            return Err(unsupported("views of smaller mip levels here"));
        }
        Ok(TextureView {
            has_mips: mip_level == 0 && texture.has_all_mips(desc.range.mip_level_count),
            texture: texture.clone(),
            mip_level,
            is_srgb: desc.format.is_srgb(),
        })
    }

    unsafe fn destroy_texture_view(&self, _view: TextureView) {}

    unsafe fn create_sampler(
        &self,
        desc: &crate::SamplerDescriptor,
    ) -> Result<Sampler, DeviceError> {
        Ok(Sampler::new(desc))
    }

    unsafe fn destroy_sampler(&self, _sampler: Sampler) {}

    unsafe fn create_command_encoder(
        &self,
        _desc: &crate::CommandEncoderDescriptor<Queue>,
    ) -> Result<CommandEncoder, DeviceError> {
        Ok(CommandEncoder(CommandBuffer::default()))
    }

    unsafe fn create_bind_group_layout(
        &self,
        desc: &crate::BindGroupLayoutDescriptor,
    ) -> Result<BindGroupLayout, DeviceError> {
        let mut entries = desc.entries.to_vec();
        entries.sort_unstable_by_key(|entry| entry.binding);
        Ok(BindGroupLayout(entries))
    }

    unsafe fn destroy_bind_group_layout(&self, _layout: BindGroupLayout) {}

    unsafe fn create_pipeline_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<BindGroupLayout>,
    ) -> Result<PipelineLayout, DeviceError> {
        let groups = desc.bind_group_layouts.iter().map(|layout| {
            let entries = layout.iter().flat_map(|layout| &layout.0);
            entries.map(|entry| entry.binding).collect()
        });
        Ok(PipelineLayout(groups.collect()))
    }

    unsafe fn destroy_pipeline_layout(&self, _layout: PipelineLayout) {}

    unsafe fn create_bind_group(
        &self,
        desc: &crate::BindGroupDescriptor<
            BindGroupLayout,
            Buffer,
            Sampler,
            TextureView,
            Unsupported,
        >,
    ) -> Result<BindGroup, DeviceError> {
        let mut dynamic_offsets = 0;
        let resources: Result<Vec<_>, _> = desc
            .layout
            .0
            .iter()
            .map(|layout| {
                let entry = desc
                    .entries
                    .iter()
                    .find(|entry| entry.binding == layout.binding);
                let index = entry.expect("all bindings have a resource").resource_index as usize;
                Ok(match layout.ty {
                    wgt::BindingType::Buffer {
                        ty: wgt::BufferBindingType::Uniform,
                        has_dynamic_offset,
                        ..
                    } => Resource::UniformBuffer {
                        binding: Binding::new(&desc.buffers[index]),
                        dynamic_offset: has_dynamic_offset.then(|| {
                            dynamic_offsets += 1;
                            dynamic_offsets - 1
                        }),
                    },
                    wgt::BindingType::Texture { .. } => {
                        let view = desc.textures[index].view;
                        if view.mip_level > 0 {
                            return Err(unsupported("sampling from a smaller mip level on"));
                        }
                        Resource::Texture {
                            texture: view.texture.clone(),
                            has_mips: view.has_mips,
                        }
                    }
                    wgt::BindingType::Sampler(_) => Resource::Sampler(*desc.samplers[index]),
                    _ => return Err(unsupported("bindings other than uniforms and textures")),
                })
            })
            .collect();
        Ok(BindGroup(resources?.into()))
    }

    unsafe fn destroy_bind_group(&self, _group: BindGroup) {}

    unsafe fn create_shader_module(
        &self,
        _desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<ShaderModule, crate::ShaderError> {
        match shader {
            crate::ShaderInput::Naga(shader) => Ok(ShaderModule(shader)),
            _ => Err(unsupported("shaders that naga did not read").into()),
        }
    }

    unsafe fn destroy_shader_module(&self, _module: ShaderModule) {}

    unsafe fn create_render_pipeline(
        &self,
        desc: &crate::RenderPipelineDescriptor<PipelineLayout, ShaderModule, ProgramCache>,
    ) -> Result<RenderPipeline, crate::PipelineError> {
        unsafe { RenderPipeline::new(&self.shared, desc) }
    }

    unsafe fn destroy_render_pipeline(&self, pipeline: RenderPipeline) {
        unsafe { pipeline.delete(&self.shared) };
    }

    unsafe fn create_compute_pipeline(
        &self,
        _desc: &crate::ComputePipelineDescriptor<PipelineLayout, ShaderModule, ProgramCache>,
    ) -> Result<Unsupported, crate::PipelineError> {
        Err(unsupported("compute shaders").into())
    }

    unsafe fn destroy_compute_pipeline(&self, pipeline: Unsupported) {
        match pipeline {}
    }

    unsafe fn create_pipeline_cache(
        &self,
        desc: &crate::PipelineCacheDescriptor<'_>,
    ) -> Result<ProgramCache, crate::PipelineCacheError> {
        Ok(ProgramCache::new(desc.data.unwrap_or_default()))
    }

    fn pipeline_cache_validation_key(&self) -> Option<[u8; 16]> {
        // For the layout of the data. The key of each program names the driver.
        Some(*b"GLES2 programs 3")
    }

    unsafe fn pipeline_cache_get_data(&self, cache: &ProgramCache) -> Option<Vec<u8>> {
        Some(cache.data())
    }

    unsafe fn destroy_pipeline_cache(&self, _cache: ProgramCache) {}

    unsafe fn create_query_set(
        &self,
        _desc: &wgt::QuerySetDescriptor<crate::Label>,
    ) -> Result<Unsupported, DeviceError> {
        Err(unsupported("queries"))
    }

    unsafe fn destroy_query_set(&self, set: Unsupported) {
        match set {}
    }

    unsafe fn create_fence(&self) -> Result<Fence, DeviceError> {
        Ok(Fence(AtomicFenceValue::new(0)))
    }

    unsafe fn destroy_fence(&self, _fence: Fence) {}

    unsafe fn get_fence_value(&self, fence: &Fence) -> Result<crate::FenceValue, DeviceError> {
        Ok(fence.0.load(Ordering::Acquire))
    }

    unsafe fn wait(
        &self,
        fence: &Fence,
        value: crate::FenceValue,
        _timeout: Option<Duration>,
    ) -> Result<bool, DeviceError> {
        Ok(fence.0.load(Ordering::Acquire) >= value)
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        false
    }

    unsafe fn stop_graphics_debugger_capture(&self) {}

    unsafe fn create_acceleration_structure(
        &self,
        _desc: &crate::AccelerationStructureDescriptor,
    ) -> Result<Unsupported, DeviceError> {
        Err(unsupported("ray tracing"))
    }

    unsafe fn get_acceleration_structure_build_sizes<'a>(
        &self,
        _desc: &crate::GetAccelerationStructureBuildSizesDescriptor<'a, Buffer>,
    ) -> crate::AccelerationStructureBuildSizes {
        unreachable!("there is no ray tracing")
    }

    unsafe fn get_acceleration_structure_device_address(&self, structure: &Unsupported) -> u64 {
        match *structure {}
    }

    unsafe fn destroy_acceleration_structure(&self, structure: Unsupported) {
        match structure {}
    }

    fn tlas_instance_to_bytes(&self, _instance: crate::TlasInstance) -> Vec<u8> {
        unreachable!("there is no ray tracing")
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        Default::default()
    }

    fn check_if_oom(&self) -> Result<(), DeviceError> {
        Ok(())
    }
}
