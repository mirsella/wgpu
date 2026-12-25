//! Shows the swapchain texture on the window with a draw, because ES 2.0 has no blits.

use alloc::{string::ToString as _, vec::Vec};

use glow::HasContext as _;

use super::{pipeline::link_program, texture::Texture};

const VERTEX_SHADER: &str = "#version 100
attribute vec2 position;
varying vec2 uv;
void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    // Rendering is upside down compared to the window.
    uv = vec2(0.5, -0.5) * position + 0.5;
}";

const FRAGMENT_SHADER: &str = "#version 100
precision mediump float;
varying vec2 uv;
uniform sampler2D image;
void main() {
    gl_FragColor = texture2D(image, uv);
}";

const CORNERS: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];

#[derive(Debug)]
pub(super) struct Presenter {
    pub texture: Texture,
    extent: wgt::Extent3d,
    program: glow::Program,
    corners: glow::Buffer,
}

impl Presenter {
    pub unsafe fn new(
        gl: &glow::Context,
        extent: wgt::Extent3d,
    ) -> Result<Self, crate::DeviceError> {
        let attributes = [(0, "position".to_string())];
        let program = unsafe { link_program(gl, VERTEX_SHADER, FRAGMENT_SHADER, &attributes) }
            .map_err(|error| {
                log::error!("The program for presentation does not work: {error}");
                crate::DeviceError::Unexpected
            })?;
        let corners = unsafe { gl.create_buffer() }.map_err(|_| crate::DeviceError::OutOfMemory)?;
        let bytes: Vec<u8> = CORNERS.into_iter().flat_map(f32::to_ne_bytes).collect();
        unsafe { gl.bind_buffer(glow::ARRAY_BUFFER, Some(corners)) };
        unsafe { gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &bytes, glow::STATIC_DRAW) };

        let texture = unsafe { Texture::new_color(gl, extent) }?;
        Ok(Self {
            texture,
            extent,
            program,
            corners,
        })
    }

    /// Changes GL state freely, because submissions start over with theirs.
    pub unsafe fn draw(&self, gl: &glow::Context) {
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.viewport(0, 0, self.extent.width as i32, self.extent.height as i32);
            gl.color_mask(true, true, true, true);
            for capability in [
                glow::BLEND,
                glow::DEPTH_TEST,
                glow::SCISSOR_TEST,
                glow::CULL_FACE,
            ] {
                gl.disable(capability);
            }
            gl.use_program(Some(self.program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, self.texture.raw());
            self.texture.set_parameters(
                gl,
                [
                    glow::NEAREST,
                    glow::NEAREST,
                    glow::CLAMP_TO_EDGE,
                    glow::CLAMP_TO_EDGE,
                ],
            );
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.corners));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 0, 0);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.disable_vertex_attrib_array(0);
            // The next frame renders to the texture.
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    pub unsafe fn delete(self, gl: &glow::Context) {
        unsafe { self.texture.delete(gl) };
        unsafe { gl.delete_program(self.program) };
        unsafe { gl.delete_buffer(self.corners) };
    }
}
