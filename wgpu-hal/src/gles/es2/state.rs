//! Remembers what is set in GL, because calls are slow even if they change nothing (5 to 12 us on
//! Mali-400).

use core::mem;

use arrayvec::ArrayVec;
use glow::HasContext as _;

use super::{
    buffer::{Buffer, Copied, GlCopy},
    pipeline::{Attribute, Pipeline},
};
use crate::gles::BlendDesc;

pub const MAX_TEXTURES: usize = 16;
pub const MAX_ATTRIBUTES: usize = 16;

/// If the GPU still reads a buffer, the driver copies what a partial write keeps of it: 20 ms for
/// 1 MiB on Mali-400, where writing all of it again takes 1 ms.
const MAX_KEPT_BYTES: usize = 32 << 10;

/// Stores `value` and returns whether it differs from what was known.
fn changes<T: PartialEq>(known: &mut Option<T>, value: T) -> bool {
    let changes = known.as_ref() != Some(&value);
    *known = Some(value);
    changes
}

unsafe fn set_enabled(
    gl: &glow::Context,
    known: &mut Option<bool>,
    capability: u32,
    is_enabled: bool,
) {
    if changes(known, is_enabled) {
        match is_enabled {
            true => unsafe { gl.enable(capability) },
            false => unsafe { gl.disable(capability) },
        }
    }
}

/// Fixed-function state.
#[derive(Default)]
pub struct State {
    program: Option<glow::Program>,
    front_face: Option<u32>,
    culls: Option<bool>,
    cull_face: Option<u32>,
    tests_depth: Option<bool>,
    depth_function: Option<u32>,
    depth_mask: Option<bool>,
    color_mask: Option<[bool; 4]>,
    blends: Option<bool>,
    blend: Option<BlendDesc>,
    viewport: Option<([i32; 4], [f32; 2])>,
    has_scissor: Option<bool>,
    scissor: Option<[i32; 4]>,
}

impl State {
    pub unsafe fn pipeline(&mut self, gl: &glow::Context, pipeline: &Pipeline) {
        if changes(&mut self.program, pipeline.program.raw) {
            unsafe { gl.use_program(Some(pipeline.program.raw)) };
        }
        if changes(&mut self.front_face, pipeline.front_face) {
            unsafe { gl.front_face(pipeline.front_face) };
        }
        let culls = pipeline.cull_face.is_some();
        unsafe { set_enabled(gl, &mut self.culls, glow::CULL_FACE, culls) };
        if let Some(face) = pipeline.cull_face {
            if changes(&mut self.cull_face, face) {
                unsafe { gl.cull_face(face) };
            }
        }
        let tests_depth = pipeline.depth.is_some();
        unsafe { set_enabled(gl, &mut self.tests_depth, glow::DEPTH_TEST, tests_depth) };
        if let Some((function, writes)) = pipeline.depth {
            if changes(&mut self.depth_function, function) {
                unsafe { gl.depth_func(function) };
            }
            unsafe { self.depth_mask(gl, writes) };
        }
        unsafe { self.color_mask(gl, pipeline.color_mask) };
        let blends = pipeline.blend.is_some();
        unsafe { set_enabled(gl, &mut self.blends, glow::BLEND, blends) };
        if let Some(ref blend) = pipeline.blend {
            if changes(&mut self.blend, blend.clone()) {
                let BlendDesc { color, alpha } = blend;
                unsafe { gl.blend_equation_separate(color.equation, alpha.equation) };
                unsafe { gl.blend_func_separate(color.src, color.dst, alpha.src, alpha.dst) };
            }
        }
    }

    pub unsafe fn color_mask(&mut self, gl: &glow::Context, mask: [bool; 4]) {
        if changes(&mut self.color_mask, mask) {
            unsafe { gl.color_mask(mask[0], mask[1], mask[2], mask[3]) };
        }
    }

    pub unsafe fn depth_mask(&mut self, gl: &glow::Context, mask: bool) {
        if changes(&mut self.depth_mask, mask) {
            unsafe { gl.depth_mask(mask) };
        }
    }

    pub unsafe fn viewport(&mut self, gl: &glow::Context, rect: [i32; 4], depth: [f32; 2]) {
        if changes(&mut self.viewport, (rect, depth)) {
            unsafe { gl.viewport(rect[0], rect[1], rect[2], rect[3]) };
            unsafe { gl.depth_range_f32(depth[0], depth[1]) };
        }
    }

    pub unsafe fn scissor(&mut self, gl: &glow::Context, rect: Option<[i32; 4]>) {
        let has_scissor = rect.is_some();
        unsafe { set_enabled(gl, &mut self.has_scissor, glow::SCISSOR_TEST, has_scissor) };
        if let Some(rect) = rect {
            if changes(&mut self.scissor, rect) {
                unsafe { gl.scissor(rect[0], rect[1], rect[2], rect[3]) };
            }
        }
    }
}

#[derive(Default)]
pub struct TextureUnits {
    active: Option<usize>,
    textures: [Option<glow::Texture>; MAX_TEXTURES],
}

impl TextureUnits {
    pub unsafe fn activate(&mut self, gl: &glow::Context, unit: usize) {
        if changes(&mut self.active, unit) {
            unsafe { gl.active_texture(glow::TEXTURE0 + unit as u32) };
        }
    }

    pub unsafe fn bind(&mut self, gl: &glow::Context, unit: usize, texture: glow::Texture) {
        if self.textures[unit] != Some(texture) {
            unsafe { self.activate(gl, unit) };
            unsafe { gl.bind_texture(glow::TEXTURE_2D, Some(texture)) };
            self.textures[unit] = Some(texture);
        }
    }

    /// Binds a texture to change it. Draws bind theirs again.
    pub unsafe fn bind_any(&mut self, gl: &glow::Context, texture: glow::Texture) {
        let unit = self.active.unwrap_or(0);
        unsafe { self.activate(gl, unit) };
        unsafe { self.bind(gl, unit, texture) };
    }
}

pub type Arrays = ArrayVec<Pointer, MAX_ATTRIBUTES>;

#[derive(Clone, Copy, PartialEq)]
pub struct Pointer {
    location: u32,
    buffer: glow::Buffer,
    count: i32,
    format: u32,
    normalized: bool,
    stride: u32,
    offset: u32,
}

impl Pointer {
    pub fn attribute(
        buffer: glow::Buffer,
        attribute: &Attribute,
        stride: u32,
        offset: u32,
    ) -> Self {
        Self {
            location: attribute.location,
            buffer,
            count: attribute.count,
            format: attribute.format,
            normalized: attribute.normalized,
            stride,
            offset,
        }
    }

    pub fn number(location: u32, buffer: glow::Buffer, stride: u32, offset: u32) -> Self {
        Self {
            location,
            buffer,
            count: 1,
            format: glow::FLOAT,
            normalized: false,
            stride,
            offset,
        }
    }
}

#[derive(Default)]
pub struct VertexState {
    array_buffer: Option<glow::Buffer>,
    index_buffer: Option<glow::Buffer>,
    /// Locations that read an array, as bits. There are none between submissions, because buffers
    /// can be deleted there, and drivers may read enabled arrays even if no program does.
    arrays: u32,
    pointers: [Option<Pointer>; MAX_ATTRIBUTES],
    /// What the other locations read.
    numbers: [Option<u32>; MAX_ATTRIBUTES],
}

impl VertexState {
    pub unsafe fn bind_buffer(&mut self, gl: &glow::Context, buffer: glow::Buffer) {
        if changes(&mut self.array_buffer, buffer) {
            unsafe { gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer)) };
        }
    }

    pub unsafe fn bind_indices(&mut self, gl: &glow::Context, buffer: glow::Buffer) {
        if changes(&mut self.index_buffer, buffer) {
            unsafe { gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(buffer)) };
        }
    }

    /// Returns what GL has of a buffer, with all writes in it.
    pub unsafe fn copy_of(
        &mut self,
        gl: &glow::Context,
        buffer: &Buffer,
        copy: GlCopy,
    ) -> glow::Buffer {
        let mut copies = buffer.copies();
        let copied = copies[copy as usize].get_or_insert_with(|| Copied {
            raw: unsafe { gl.create_buffer() }.expect("GL has a buffer name left"),
            outdated: 0..buffer.bytes().len(),
        });
        let outdated = mem::take(&mut copied.outdated);
        if !outdated.is_empty() {
            unsafe { self.bind_buffer(gl, copied.raw) };
            let bytes = buffer.bytes();
            let kept = bytes.len() - outdated.len();
            if (1..=MAX_KEPT_BYTES).contains(&kept) {
                copy.convert(&bytes, outdated, |start, bytes| unsafe {
                    gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, start as i32, bytes)
                });
            } else {
                copy.convert(&bytes, 0..bytes.len(), |_, bytes| unsafe {
                    gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::DYNAMIC_DRAW)
                });
            }
        }
        copied.raw
    }

    /// Lets exactly these attributes read an array.
    pub unsafe fn set_arrays(&mut self, gl: &glow::Context, pointers: &[Pointer]) {
        let arrays = pointers.iter().fold(0, |bits, p| bits | 1 << p.location);
        let changed = mem::replace(&mut self.arrays, arrays) ^ arrays;
        for location in 0..MAX_ATTRIBUTES as u32 {
            if changed & 1 << location == 0 {
                continue;
            }
            if arrays & 1 << location != 0 {
                unsafe { gl.enable_vertex_attrib_array(location) };
                // Draws that read an array leave the constant undefined.
                self.numbers[location as usize] = None;
            } else {
                unsafe { gl.disable_vertex_attrib_array(location) };
            }
        }
        for pointer in pointers {
            if self.pointers[pointer.location as usize] == Some(*pointer) {
                continue;
            }
            unsafe { self.bind_buffer(gl, pointer.buffer) };
            unsafe {
                gl.vertex_attrib_pointer_f32(
                    pointer.location,
                    pointer.count,
                    pointer.format,
                    pointer.normalized,
                    pointer.stride as i32,
                    pointer.offset as i32,
                )
            };
            self.pointers[pointer.location as usize] = Some(*pointer);
        }
    }

    pub unsafe fn set_number(&mut self, gl: &glow::Context, location: u32, number: u32) {
        if changes(&mut self.numbers[location as usize], number) {
            unsafe { gl.vertex_attrib_1_f32(location, number as f32) };
        }
    }
}
