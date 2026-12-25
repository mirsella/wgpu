//! OpenGL ES 2.0, for phones that have nothing newer.
//!
//! This is an implementation of its own next to the one for ES 3.0, because ES 2.0 lacks uniform
//! buffers, sampler objects, instancing, vertex array objects and buffer copies, and its shaders
//! lack integers. [`glsl`] and [`queue`] stand in for them. [`Instance`] refuses devices with
//! ES 3.0, so that only one of the two is ever used.
//!
//! ES 2.0 has no sRGB textures either. **Sampling one returns encoded colors**, in gamma 2.2, which
//! products of colors keep. Shaders that need linear ones have to decode them. Passes with an sRGB
//! target take linear colors and encode them in the shader, but blend the encoded ones. They write true
//! sRGB, so a sampled render target is slightly off in dark tones, and what was uploaded in sRGB does
//! not read back as the same bytes.

mod adapter;
mod buffer;
mod command;
mod device;
mod egl;
mod glsl;
mod pipeline;
mod present;
mod programs;
mod queue;
mod state;
mod stream;
mod texture;

use alloc::{string::String, sync::Arc};

use parking_lot::Mutex;

pub use self::{
    adapter::Adapter,
    buffer::Buffer,
    command::{CommandBuffer, CommandEncoder},
    device::{BindGroup, BindGroupLayout, Device, Fence, PipelineLayout, ShaderModule},
    egl::{Context, Instance, Surface},
    pipeline::RenderPipeline,
    programs::ProgramCache,
    queue::Queue,
    texture::{Sampler, Texture, TextureView},
};

#[derive(Clone, Debug)]
pub struct Api;

impl crate::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Gl;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = Texture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = Unsupported;
    type Fence = Fence;
    type AccelerationStructure = Unsupported;
    type PipelineCache = ProgramCache;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type ComputePipeline = Unsupported;
}

/// Something that ES 2.0 does not have, so there is never a value of it.
#[derive(Debug)]
pub enum Unsupported {}

crate::impl_dyn_resource!(
    Adapter,
    BindGroup,
    BindGroupLayout,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    Device,
    Fence,
    Instance,
    PipelineLayout,
    ProgramCache,
    Queue,
    RenderPipeline,
    Sampler,
    ShaderModule,
    Surface,
    Texture,
    TextureView,
    Unsupported
);

impl crate::DynAccelerationStructure for Unsupported {}
impl crate::DynBindGroup for BindGroup {}
impl crate::DynBindGroupLayout for BindGroupLayout {}
impl crate::DynBuffer for Buffer {}
impl crate::DynCommandBuffer for CommandBuffer {}
impl crate::DynComputePipeline for Unsupported {}
impl crate::DynFence for Fence {}
impl crate::DynPipelineCache for ProgramCache {}
impl crate::DynPipelineLayout for PipelineLayout {}
impl crate::DynQuerySet for Unsupported {}
impl crate::DynRenderPipeline for RenderPipeline {}
impl crate::DynSampler for Sampler {}
impl crate::DynShaderModule for ShaderModule {}
impl crate::DynSurfaceTexture for Texture {}
impl crate::DynTexture for Texture {}
impl crate::DynTextureView for TextureView {}

impl core::borrow::Borrow<dyn crate::DynTexture> for Texture {
    fn borrow(&self) -> &dyn crate::DynTexture {
        self
    }
}

/// What the adapter, its devices and their queues have in common.
#[derive(Debug)]
struct Shared {
    context: Arc<Context>,
    /// How many `vec4` uniforms a stage can have.
    uniform_vectors: u32,
    /// `GL_OES_fbo_render_mipmap`
    renders_to_mips: bool,
    /// `GL_OES_texture_npot`
    repeats_all_sizes: bool,
    /// Its renderer and version, because saved programs only work with the same one.
    driver: String,
    /// Whether to look for GL errors after each submission.
    validates: bool,
    programs: Mutex<pipeline::Programs>,
}

fn out_of_memory(error: String) -> crate::DeviceError {
    log::error!("Creating a GL object failed: {error}");
    crate::DeviceError::OutOfMemory
}
