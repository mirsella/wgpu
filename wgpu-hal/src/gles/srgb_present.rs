//! Puts an sRGB swapchain texture on a window whose framebuffer does not convert to sRGB itself.

use alloc::string::String;

use glow::HasContext;

pub(super) unsafe fn create_program(gl: &glow::Context) -> glow::Program {
    // Phones may round `mediump` to 1/2048 of the window, which would repeat and skip rows of a tall one.
    let source = |text: &str| match cfg!(native) {
        true => text.replace("mediump float;", "highp float; precision highp sampler2D;"),
        false => String::from(text),
    };
    let program = unsafe { gl.create_program() }.expect("Could not create shader program");
    let vertex = unsafe { gl.create_shader(glow::VERTEX_SHADER) }.expect("Could not create shader");
    unsafe { gl.shader_source(vertex, &source(include_str!("./shaders/srgb_present.vert"))) };
    unsafe { gl.compile_shader(vertex) };
    let fragment =
        unsafe { gl.create_shader(glow::FRAGMENT_SHADER) }.expect("Could not create shader");
    unsafe {
        gl.shader_source(
            fragment,
            &source(include_str!("./shaders/srgb_present.frag")),
        )
    };
    unsafe { gl.compile_shader(fragment) };
    unsafe { gl.attach_shader(program, vertex) };
    unsafe { gl.attach_shader(program, fragment) };
    unsafe { gl.link_program(program) };
    unsafe { gl.delete_shader(vertex) };
    unsafe { gl.delete_shader(fragment) };
    unsafe { gl.bind_texture(glow::TEXTURE_2D, None) };

    program
}

/// Draws `texture` over the whole window that is current.
pub(super) unsafe fn draw(
    gl: &glow::Context,
    program: Option<glow::Program>,
    texture: Option<glow::Texture>,
    extent: wgt::Extent3d,
) {
    // Important to set the viewport since we don't know in what state the user left it.
    unsafe { gl.viewport(0, 0, extent.width as _, extent.height as _) };
    unsafe { gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None) };
    unsafe { gl.bind_sampler(0, None) };
    unsafe { gl.active_texture(glow::TEXTURE0) };
    unsafe { gl.bind_texture(glow::TEXTURE_2D, texture) };
    unsafe { gl.use_program(program) };
    unsafe { gl.disable(glow::DEPTH_TEST) };
    unsafe { gl.disable(glow::STENCIL_TEST) };
    unsafe { gl.disable(glow::SCISSOR_TEST) };
    unsafe { gl.disable(glow::BLEND) };
    unsafe { gl.disable(glow::CULL_FACE) };
    unsafe { gl.draw_buffers(&[glow::BACK]) };
    unsafe { gl.draw_arrays(glow::TRIANGLES, 0, 3) };
}
