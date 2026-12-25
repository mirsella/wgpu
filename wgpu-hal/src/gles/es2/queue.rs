//! Turns recorded commands into plain uniforms, texture parameters and vertex attributes.

use alloc::{collections::VecDeque, sync::Arc, vec::Vec};
use core::{iter, mem, ops::Range};

use glow::HasContext as _;
use parking_lot::Mutex;

use super::{
    buffer::{Binding, GlCopy},
    command::Command,
    device::Resource,
    out_of_memory,
    pipeline::{Pipeline, Slot, UniformSource},
    state::{Arrays, Pointer, State, TextureUnits, VertexState},
    texture, Api, BindGroup, Buffer, CommandBuffer, Fence, Shared, Surface, Texture,
};
use crate::DeviceError;

/// Indices have 16 bits, so draws reach that many vertices.
const MAX_VERTICES: u32 = 1 << 16;

/// Copying more vertices for each instance costs more than the draw calls it saves.
const MAX_COPIED_VERTICES: u32 = 192;

#[derive(Debug)]
pub struct Queue {
    shared: Arc<Shared>,
    executor: Mutex<Executor>,
}

/// What stays from one submission to the next.
#[derive(Debug)]
struct Executor {
    /// Numbers all vertices that a draw can reach, because GLSL ES 1.00 has no `gl_VertexID`.
    vertex_indices: glow::Buffer,
    /// For the source of copies.
    copy_framebuffer: glow::Framebuffer,
    /// The vertices of the draws in [`Submission::expanded`].
    stream: glow::Buffer,
    gamma_table: [u8; 256],
    /// Whether to log it once if a texture repeats that cannot.
    checks_repeating: bool,
    /// Counts the writes to buffers, and the submissions because anything can happen in between.
    write_count: u64,
}

impl Queue {
    pub(super) unsafe fn new(shared: Arc<Shared>) -> Result<Self, DeviceError> {
        let gl = shared.context.lock();
        // Rows of textures and buffers have no padding.
        unsafe { gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1) };
        unsafe { gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1) };

        let indices: Vec<u8> = (0..MAX_VERTICES)
            .flat_map(|index| (index as f32).to_le_bytes())
            .collect();
        let vertex_indices = unsafe { gl.create_buffer() }.map_err(out_of_memory)?;
        unsafe { gl.bind_buffer(glow::ARRAY_BUFFER, Some(vertex_indices)) };
        unsafe { gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &indices, glow::STATIC_DRAW) };
        let copy_framebuffer = unsafe { gl.create_framebuffer() }.map_err(out_of_memory)?;
        let stream = unsafe { gl.create_buffer() }.map_err(out_of_memory)?;
        drop(gl);
        Ok(Self {
            executor: Mutex::new(Executor {
                vertex_indices,
                copy_framebuffer,
                stream,
                gamma_table: texture::gamma_table(),
                checks_repeating: !shared.repeats_all_sizes,
                write_count: 0,
            }),
            shared,
        })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        let gl = self.shared.context.lock();
        let executor = self.executor.get_mut();
        unsafe { gl.delete_buffer(executor.vertex_indices) };
        unsafe { gl.delete_framebuffer(executor.copy_framebuffer) };
        unsafe { gl.delete_buffer(executor.stream) };
    }
}

impl crate::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        _surface_textures: &[&Texture],
        (fence, value): (&mut Fence, crate::FenceValue),
    ) -> Result<(), DeviceError> {
        // Taking the context is slow (0.25 to 0.74 ms on Mali-400).
        if command_buffers.iter().any(|buffer| !buffer.0.is_empty()) {
            let gl = &*self.shared.context.lock();
            let mut executor = self.executor.lock();
            executor.write_count += 1;
            let mut submission = Submission::new(&mut executor, gl);
            let mut commands = command_buffers.iter().flat_map(|buffer| &buffer.0);
            let mut result = Ok(());
            while let (Ok(()), Some(command)) = (&result, commands.next()) {
                result = unsafe { submission.run(command, commands.clone()) };
            }
            unsafe { submission.vertices.set_arrays(gl, &[]) };
            result?;
            if self.shared.validates {
                let error = unsafe { gl.get_error() };
                if error != glow::NO_ERROR {
                    log::error!("GL error {error:#x} in a submission");
                }
            }
        }
        fence.signal(value);
        Ok(())
    }

    unsafe fn present(
        &self,
        surface: &Surface,
        _texture: Texture,
    ) -> Result<(), crate::SurfaceError> {
        unsafe { surface.present() }
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        1.0
    }
}

/// Runs the commands of one submission.
///
/// What it knows of GL's state starts over with each submission, because presentation and resource
/// creation change it in between.
struct Submission<'a> {
    executor: &'a mut Executor,
    gl: &'a glow::Context,

    inputs: Inputs<'a>,
    /// Where the next draws that need the stream start in it. `None` if they lack vertices.
    expanded: VecDeque<Option<i32>>,
    /// With their dynamic offsets.
    groups: [Option<(&'a BindGroup, &'a [wgt::DynamicOffset])>; crate::MAX_BIND_GROUPS],
    /// Whether the textures or samplers of the next draw can differ from the last one.
    textures_changed: bool,
    extent: wgt::Extent3d,

    state: State,
    units: TextureUnits,
    vertices: VertexState,
}

impl<'a> Submission<'a> {
    fn new(executor: &'a mut Executor, gl: &'a glow::Context) -> Self {
        Self {
            executor,
            gl,
            inputs: Inputs::default(),
            expanded: VecDeque::new(),
            groups: Default::default(),
            textures_changed: true,
            extent: wgt::Extent3d::default(),
            state: State::default(),
            units: TextureUnits::default(),
            vertices: VertexState::default(),
        }
    }

    /// `rest` are the commands that follow.
    unsafe fn run(
        &mut self,
        command: &'a Command,
        rest: impl Iterator<Item = &'a Command>,
    ) -> Result<(), DeviceError> {
        let gl = self.gl;
        match *command {
            Command::BeginPass {
                ref color,
                ref depth,
                extent,
            } => {
                let depth_texture = depth.as_ref().map(|depth| &depth.texture);
                let (target, mip_level, depth_texture) = match (color, depth_texture) {
                    (Some(color), depth) => (&color.texture, color.mip_level, depth),
                    (None, Some(depth)) => (depth, 0, None),
                    (None, None) => return Ok(()),
                };
                unsafe { target.bind_framebuffer(gl, mip_level, depth_texture) }?;

                self.extent = extent;
                let size = [0, 0, extent.width as i32, extent.height as i32];
                unsafe { self.state.viewport(gl, size, [0.0, 1.0]) };
                unsafe { self.state.scissor(gl, None) };
                let mut buffers = 0;
                if let Some([r, g, b, a]) = color.as_ref().and_then(|color| color.clear_value) {
                    unsafe { self.state.color_mask(gl, [true; 4]) };
                    unsafe { gl.clear_color(r, g, b, a) };
                    buffers |= glow::COLOR_BUFFER_BIT;
                }
                if let Some(value) = depth.as_ref().and_then(|depth| depth.clear_value) {
                    unsafe { self.state.depth_mask(gl, true) };
                    unsafe { gl.clear_depth_f32(value) };
                    buffers |= glow::DEPTH_BUFFER_BIT;
                }
                if buffers != 0 {
                    unsafe { gl.clear(buffers) };
                }
            }
            Command::SetPipeline(ref pipeline) => {
                unsafe { self.state.pipeline(gl, pipeline) };
                self.inputs.set(command);
                self.textures_changed = true;
            }
            Command::SetBindGroup {
                index,
                ref group,
                ref dynamic_offsets,
            } => {
                self.groups[index] = Some((group, dynamic_offsets));
                self.textures_changed = true;
            }
            Command::SetVertexBuffer(..) | Command::SetIndexBuffer(..) => self.inputs.set(command),
            Command::SetViewport(rect, depth) => unsafe { self.state.viewport(gl, rect, depth) },
            Command::SetScissor(rect) => {
                let size = [0, 0, self.extent.width as i32, self.extent.height as i32];
                unsafe { self.state.scissor(gl, (rect != size).then_some(rect)) };
            }
            Command::SetBlendConstant([r, g, b, a]) => unsafe { gl.blend_color(r, g, b, a) },

            Command::Draw { .. } | Command::DrawIndexed { .. } => {
                unsafe { self.draw(command, rest) };
            }

            Command::ClearBuffer(ref buffer, ref range) => {
                buffer.bytes()[range.clone()].fill(0);
                self.mark_written(buffer, range);
            }
            Command::CopyBufferToBuffer {
                ref source,
                ref target,
                ref copy,
            } => {
                let size = copy.size.get() as usize;
                let (from, to) = (copy.src_offset as usize, copy.dst_offset as usize);
                target.bytes()[to..to + size].copy_from_slice(&source.bytes()[from..from + size]);
                self.mark_written(target, &(to..to + size));
            }
            Command::CopyBufferToTexture {
                ref source,
                ref target,
                ref copy,
            } => {
                if let Some(raw) = target.raw() {
                    unsafe { self.units.bind_any(gl, raw) };
                    let gamma = &self.executor.gamma_table;
                    unsafe { target.upload(gl, &source.bytes(), copy, gamma) };
                }
            }
            Command::CopyTextureToTexture {
                ref source,
                ref target,
                ref copy,
            } => {
                let Some(raw) = target.raw() else {
                    return Ok(());
                };
                if !unsafe { self.bind_copy_source(source, copy.src_base.mip_level) } {
                    return Ok(());
                }
                unsafe {
                    self.units.bind_any(gl, raw);
                    gl.copy_tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        copy.dst_base.mip_level as i32,
                        copy.dst_base.origin.x as i32,
                        copy.dst_base.origin.y as i32,
                        copy.src_base.origin.x as i32,
                        copy.src_base.origin.y as i32,
                        copy.size.width as i32,
                        copy.size.height as i32,
                    );
                    self.release_copy_source();
                }
            }
            Command::CopyTextureToBuffer {
                ref source,
                ref target,
                ref copy,
            } => {
                if !unsafe { self.bind_copy_source(source, copy.texture_base.mip_level) } {
                    return Ok(());
                }
                // All textures that can be copied from have four bytes per pixel.
                let row_bytes = copy.size.width as usize * 4;
                let stride = copy.buffer_layout.bytes_per_row;
                let stride = stride.map_or(row_bytes, |stride| stride as usize);
                let start = copy.buffer_layout.offset as usize;
                // One call for all rows: each call takes 0.14 ms on Mali-400.
                let mut pixels = vec![0; row_bytes * copy.size.height as usize];
                unsafe {
                    gl.read_pixels(
                        copy.texture_base.origin.x as i32,
                        copy.texture_base.origin.y as i32,
                        copy.size.width as i32,
                        copy.size.height as i32,
                        glow::RGBA,
                        glow::UNSIGNED_BYTE,
                        glow::PixelPackData::Slice(Some(&mut pixels)),
                    );
                    self.release_copy_source();
                };
                if source.is_bgra() {
                    pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
                }
                for (row, pixels) in pixels.chunks_exact(row_bytes).enumerate() {
                    target.bytes()[start + row * stride..][..row_bytes].copy_from_slice(pixels);
                }
                let size = target.bytes().len();
                self.mark_written(target, &(0..size));
            }
        }
        Ok(())
    }

    /// Returns whether the texture has contents to copy.
    unsafe fn bind_copy_source(&self, texture: &Texture, mip_level: u32) -> bool {
        if texture.raw().is_none() {
            log::error!("OpenGL ES 2.0 cannot copy from {texture:?}");
            return false;
        }
        let framebuffer = Some(self.executor.copy_framebuffer);
        unsafe { self.gl.bind_framebuffer(glow::FRAMEBUFFER, framebuffer) };
        unsafe { texture.attach(self.gl, mip_level) };
        true
    }

    /// Drivers keep a texture as long as it is attached, even if it is deleted.
    unsafe fn release_copy_source(&self) {
        let (gl, target, kind) = (self.gl, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D);
        unsafe { gl.framebuffer_texture_2d(glow::FRAMEBUFFER, target, kind, None, 0) };
    }

    fn mark_written(&mut self, buffer: &Buffer, range: &Range<usize>) {
        self.executor.write_count += 1;
        buffer.mark_written(range);
    }

    fn resource(&self, slot: Slot) -> (&'a Resource, &'a [wgt::DynamicOffset]) {
        let (group, dynamic_offsets) = self.groups[slot.group].expect("a bind group is set");
        (&group.0[slot.index], dynamic_offsets)
    }

    /// Sets the uniforms and the textures for a draw.
    unsafe fn prepare_draw(&mut self) -> &'a Pipeline {
        let gl = self.gl;
        let pipeline = self.inputs.pipeline();
        let mut guard = pipeline.program.values.lock();
        let values = &mut *guard;

        for block in &mut values.blocks {
            let (
                Resource::UniformBuffer {
                    binding,
                    dynamic_offset,
                },
                dynamic_offsets,
            ) = self.resource(block.slot)
            else {
                unreachable!("the layout has a uniform buffer here");
            };
            let dynamic_offset = dynamic_offset.map_or(0, |index| dynamic_offsets[index] as usize);
            let offset = binding.offset + dynamic_offset;
            let source = Some(UniformSource {
                write_count: self.executor.write_count,
                address: binding.buffer.address(),
                offset,
            });
            if block.source == source {
                continue;
            }
            let bytes = &binding.buffer.bytes()[offset..][..binding.size];
            let end = block.range.end.min(binding.size);
            unsafe { block.set(gl, &bytes[block.range.start..end]) };
            block.source = source;
        }

        if mem::take(&mut self.textures_changed) {
            for (unit, slot) in pipeline.program.textures.iter().enumerate() {
                let (Resource::Texture { texture, has_mips }, _) = self.resource(slot.texture)
                else {
                    unreachable!("the layout has a texture here");
                };
                let Some(raw) = texture.raw() else {
                    log::error!("OpenGL ES 2.0 cannot sample {texture:?}");
                    continue;
                };
                unsafe { self.units.bind(gl, unit, raw) };
                if let Some(Resource::Sampler(sampler)) = slot.sampler.map(|s| self.resource(s).0) {
                    let parameters = sampler.parameters(*has_mips);
                    if texture.parameters() != Some(parameters) {
                        if self.executor.checks_repeating
                            && parameters[2..] != [glow::CLAMP_TO_EDGE; 2]
                            && !texture.size().iter().all(|&s| (s as u32).is_power_of_two())
                        {
                            log::error!("This device shows {texture:?} black if it repeats");
                            self.executor.checks_repeating = false;
                        }
                        unsafe { self.units.activate(gl, unit) };
                        unsafe { texture.set_parameters(gl, parameters) };
                    }
                }
                if !slot.sizes.is_empty() {
                    let size @ [width, height] = texture.size();
                    if values.sizes[unit].replace(size) != Some(size) {
                        for location in &slot.sizes {
                            unsafe { gl.uniform_2_f32(Some(location), width, height) };
                        }
                    }
                }
            }
        }
        pipeline
    }

    unsafe fn draw(&mut self, command: &'a Command, rest: impl Iterator<Item = &'a Command>) {
        let gl = self.gl;
        let pipeline = unsafe { self.prepare_draw() };
        let (first, count, base_vertex, instances) = match *command {
            Command::Draw {
                first_vertex,
                vertex_count,
                ref instances,
            } => (first_vertex, vertex_count, None, instances),
            Command::DrawIndexed {
                first_index,
                index_count,
                base_vertex,
                ref instances,
            } => (first_index, index_count, Some(base_vertex), instances),
            _ => unreachable!("the caller has a draw"),
        };
        if self.inputs.needs_stream(count, instances) {
            if self.expanded.is_empty() {
                unsafe { self.expand(iter::once(command).chain(rest)) };
            }
            let first = self.expanded.pop_front().expect("the stream has this draw");
            let Some(first) = first else {
                return pipeline.refuse_draw("it reads past the end of a vertex buffer");
            };
            let count = count * instances.len() as u32;
            unsafe { self.bind_stream(pipeline) };
            unsafe { gl.draw_arrays(pipeline.topology, first, count as i32) };
            return;
        }

        if pipeline.program.vertex_index.is_some() {
            let highest = match base_vertex {
                None => (first + count).checked_sub(1),
                // Indices have 16 bits, so they only get further with a base.
                Some(..=0) => None,
                Some(base) => self
                    .inputs
                    .read_indices(first, count, base)
                    .into_iter()
                    .max(),
            };
            if highest.is_some_and(|vertex| vertex >= MAX_VERTICES) {
                return pipeline.refuse_draw("it numbers more than 65536 vertices");
            }
        }
        let arrays = unsafe { self.vertex_arrays(pipeline, base_vertex.unwrap_or(0)) };
        let Some(arrays) = arrays else {
            return pipeline.refuse_draw("its base vertex is before the start of a buffer");
        };
        unsafe { self.vertices.set_arrays(gl, &arrays) };
        let start = base_vertex.map(|_| {
            let (binding, format) = self.inputs.indices();
            let copy = GlCopy::indices(format);
            let buffer = unsafe { self.vertices.copy_of(gl, &binding.buffer, copy) };
            unsafe { self.vertices.bind_indices(gl, buffer) };
            // GL has all indices with 16 bits.
            (binding.offset / format.byte_size() + first as usize) as i32 * 2
        });
        for instance in instances.clone() {
            if let Some(location) = pipeline.program.instance_index {
                unsafe { self.vertices.set_number(gl, location, instance) };
            }
            let (mode, count) = (pipeline.topology, count as i32);
            match start {
                Some(start) => unsafe {
                    gl.draw_elements(mode, count, glow::UNSIGNED_SHORT, start)
                },
                None => unsafe { gl.draw_arrays(mode, first as i32, count) },
            }
        }
    }

    /// Fills the stream for the draws among `commands` that need it, up to the next command that
    /// writes to a buffer.
    unsafe fn expand(&mut self, commands: impl Iterator<Item = &'a Command>) {
        let mut inputs = self.inputs.clone();
        let mut stream = Vec::new();
        for command in commands {
            if let Some((vertices, instances)) = inputs.expanded(command) {
                let layout = &inputs.pipeline().stream;
                let buffers = &inputs.vertex_buffers;
                let first = layout.expand(&mut stream, buffers, &vertices, instances);
                self.expanded.push_back(first.map(|first| first as i32));
            }
            match command {
                Command::ClearBuffer(..)
                | Command::CopyBufferToBuffer { .. }
                | Command::CopyTextureToBuffer { .. } => break,
                _ => inputs.set(command),
            }
        }
        unsafe { self.vertices.bind_buffer(self.gl, self.executor.stream) };
        unsafe {
            self.gl
                .buffer_data_u8_slice(glow::ARRAY_BUFFER, &stream, glow::STREAM_DRAW)
        };
    }

    unsafe fn bind_stream(&mut self, pipeline: &Pipeline) {
        let (buffer, layout) = (self.executor.stream, &pipeline.stream);
        let stride = layout.stride as u32;
        let numbers = layout.numbers.iter().flatten();
        let arrays: Arrays = pipeline
            .attributes
            .iter()
            .map(|a| Pointer::attribute(buffer, a, stride, layout.offset(a)))
            .chain(numbers.map(|&(at, offset)| Pointer::number(at, buffer, stride, offset as u32)))
            .collect();
        unsafe { self.vertices.set_arrays(self.gl, &arrays) };
    }

    /// `None` if a buffer would have to start before its first byte.
    unsafe fn vertex_arrays(&mut self, pipeline: &Pipeline, base_vertex: i32) -> Option<Arrays> {
        let start = |offset: usize, stride: u32| {
            let start = offset as i64 + i64::from(base_vertex) * i64::from(stride);
            u32::try_from(start).ok()
        };
        let mut arrays = Arrays::new();
        for attribute in &pipeline.attributes {
            let binding = self.inputs.vertex_buffers[attribute.buffer];
            let binding = binding.expect("a vertex buffer is set");
            let copy = GlCopy::Vertices;
            let buffer = unsafe { self.vertices.copy_of(self.gl, &binding.buffer, copy) };
            let offset = start(binding.offset, attribute.stride)? + attribute.offset;
            arrays.push(Pointer::attribute(
                buffer,
                attribute,
                attribute.stride,
                offset,
            ));
        }
        if let Some(location) = pipeline.program.vertex_index {
            let buffer = self.executor.vertex_indices;
            arrays.push(Pointer::number(location, buffer, 4, start(0, 4)?));
        }
        Some(arrays)
    }
}

/// What draws read their vertices from. It is tracked twice: ahead of time to fill the stream, and
/// by the draws.
#[derive(Clone, Default)]
struct Inputs<'a> {
    pipeline: Option<&'a Pipeline>,
    vertex_buffers: [Option<&'a Binding>; crate::MAX_VERTEX_BUFFERS],
    index_buffer: Option<(&'a Binding, wgt::IndexFormat)>,
}

impl<'a> Inputs<'a> {
    fn set(&mut self, command: &'a Command) {
        match *command {
            Command::SetPipeline(ref pipeline) => self.pipeline = Some(pipeline),
            Command::SetVertexBuffer(index, ref binding) => {
                self.vertex_buffers[index] = Some(binding);
            }
            Command::SetIndexBuffer(ref binding, format) => {
                self.index_buffer = Some((binding, format));
            }
            _ => {}
        }
    }

    fn pipeline(&self) -> &'a Pipeline {
        self.pipeline.expect("a pipeline is set")
    }

    fn indices(&self) -> (&'a Binding, wgt::IndexFormat) {
        self.index_buffer.expect("an index buffer is set")
    }

    fn needs_stream(&self, vertex_count: u32, instances: &Range<u32>) -> bool {
        let pipeline = self.pipeline();
        let is_small = vertex_count <= MAX_COPIED_VERTICES && pipeline.topology == glow::TRIANGLES;
        let has_number = pipeline.program.instance_index.is_some();
        pipeline.has_instance_data || is_small && has_number && instances.len() > 1
    }

    /// The numbers of the vertices and instances of a draw that needs the stream.
    fn expanded(&self, command: &Command) -> Option<(Vec<u32>, Range<u32>)> {
        match *command {
            Command::Draw {
                first_vertex: first,
                vertex_count: count,
                ref instances,
            } if self.needs_stream(count, instances) => {
                Some(((first..first + count).collect(), instances.clone()))
            }
            Command::DrawIndexed {
                first_index,
                index_count,
                base_vertex,
                ref instances,
            } if self.needs_stream(index_count, instances) => {
                let vertices = self.read_indices(first_index, index_count, base_vertex);
                Some((vertices, instances.clone()))
            }
            _ => None,
        }
    }

    /// The numbers of the vertices of an indexed draw.
    fn read_indices(&self, first_index: u32, index_count: u32, base_vertex: i32) -> Vec<u32> {
        let (binding, format) = self.indices();
        let size = format.byte_size();
        let bytes = binding.buffer.bytes();
        let indices = bytes[binding.offset + first_index as usize * size..]
            .chunks_exact(size)
            .take(index_count as usize);
        let vertices = indices.map(|index| {
            let mut bytes = [0; 4];
            bytes[..size].copy_from_slice(index);
            u32::from_le_bytes(bytes).wrapping_add_signed(base_vertex)
        });
        vertices.collect()
    }
}
