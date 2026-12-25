use alloc::{format, string::String, sync::Arc, vec, vec::Vec};

use glow::HasContext as _;
use parking_lot::Mutex;

use super::{
    glsl, pipeline::Programs, state, texture, Api, Context, Device, Queue, Shared, Surface,
};

const MAX_UNIFORM_BUFFERS_PER_STAGE: u32 = 12;

#[derive(Debug)]
pub struct Adapter {
    shared: Arc<Shared>,
}

/// Leaves a device out that could not draw every shader.
pub(super) fn expose(
    context: Arc<Context>,
    flags: wgt::InstanceFlags,
) -> Option<crate::ExposedAdapter<Api>> {
    let gl = context.lock();
    let extensions = gl.supported_extensions();
    let parameter = |name| unsafe { gl.get_parameter_i32(name) } as u32;
    let string = |name| unsafe { gl.get_parameter_string(name) };

    let mut features = wgt::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    // ETC1 blocks are valid ETC2 blocks, but not the other way around: textures have to come from
    // an ETC1 encoder.
    features.set(
        wgt::Features::TEXTURE_COMPRESSION_ETC2,
        extensions.contains("GL_OES_compressed_ETC1_RGB8_texture"),
    );

    // Android and Mesa know its functions by the names of ES 3.0 too, which glow uses.
    features.set(
        wgt::Features::PIPELINE_CACHE,
        extensions.contains("GL_OES_get_program_binary")
            && parameter(glow::NUM_PROGRAM_BINARY_FORMATS) > 0,
    );

    let mut downlevel_flags = wgt::DownlevelFlags::BASE_VERTEX
        | wgt::DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        | wgt::DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED
        // Only shaders and clears know whether a color is encoded.
        | wgt::DownlevelFlags::VIEW_FORMATS
        | wgt::DownlevelFlags::SURFACE_VIEW_FORMATS;
    downlevel_flags.set(
        wgt::DownlevelFlags::NON_POWER_OF_TWO_MIPMAPPED_TEXTURES,
        extensions.contains("GL_OES_texture_npot"),
    );

    let uniform_vectors = parameter(glow::MAX_VERTEX_UNIFORM_VECTORS)
        .min(parameter(glow::MAX_FRAGMENT_UNIFORM_VECTORS));
    let name = string(glow::RENDERER);
    if !extensions.contains("GL_OES_standard_derivatives") {
        log::error!("{name} lacks GL_OES_standard_derivatives");
        return None;
    }
    if uniform_vectors < glsl::MIN_UNIFORM_VECTORS {
        log::error!(
            "{name} has {uniform_vectors} uniform vectors in a stage and needs {}",
            glsl::MIN_UNIFORM_VECTORS
        );
        return None;
    }
    let texture_units = parameter(glow::MAX_TEXTURE_IMAGE_UNITS).min(state::MAX_TEXTURES as u32);
    // The limits that stay belong to things that ES 2.0 does not have.
    let limits = wgt::Limits {
        max_texture_dimension_2d: parameter(glow::MAX_TEXTURE_SIZE)
            .min(parameter(glow::MAX_RENDERBUFFER_SIZE)),
        max_bind_groups: crate::MAX_BIND_GROUPS as u32,
        max_bindings_per_bind_group: 65535,
        max_dynamic_uniform_buffers_per_pipeline_layout: 8,
        max_sampled_textures_per_shader_stage: texture_units,
        max_samplers_per_shader_stage: texture_units,
        max_uniform_buffers_per_shader_stage: MAX_UNIFORM_BUFFERS_PER_STAGE,
        // The uniform buffers of a shader share the vectors, so the largest one leaves some.
        max_uniform_buffer_binding_size: u64::from(uniform_vectors) * 5 / 8 * 16,
        min_uniform_buffer_offset_alignment: 16,
        max_vertex_buffers: crate::MAX_VERTEX_BUFFERS as u32,
        // One is left for the number of the vertex or the instance.
        max_vertex_attributes: parameter(glow::MAX_VERTEX_ATTRIBS)
            .min(state::MAX_ATTRIBUTES as u32)
            .saturating_sub(1),
        max_vertex_buffer_array_stride: u32::MAX,
        max_buffer_size: i32::MAX as u64,
        max_inter_stage_shader_variables: parameter(glow::MAX_VARYING_VECTORS),
        max_color_attachments: 1,
        // WebGPU counts `Rgba8Unorm` as 8 bytes.
        max_color_attachment_bytes_per_sample: 8,
        max_immediate_size: 0,
        max_non_sampler_bindings: u32::MAX,
        ..wgt::Limits::downlevel_webgl2_defaults()
    };

    let shared = Arc::new(Shared {
        uniform_vectors,
        renders_to_mips: extensions.contains("GL_OES_fbo_render_mipmap"),
        repeats_all_sizes: extensions.contains("GL_OES_texture_npot"),
        driver: format!("{name}\0{}", string(glow::VERSION)),
        validates: flags.contains(wgt::InstanceFlags::VALIDATION),
        programs: Mutex::new(Programs::default()),
        context: context.clone(),
    });
    Some(crate::ExposedAdapter {
        adapter: Adapter { shared },
        info: wgt::AdapterInfo {
            name,
            vendor: 0,
            device: 0,
            device_type: wgt::DeviceType::IntegratedGpu,
            device_pci_bus_id: String::new(),
            driver: string(glow::VENDOR),
            driver_info: string(glow::VERSION),
            backend: wgt::Backend::Gl,
            subgroup_min_size: wgt::MINIMUM_SUBGROUP_MIN_SIZE,
            subgroup_max_size: wgt::MAXIMUM_SUBGROUP_MAX_SIZE,
            transient_saves_memory: false,
        },
        features,
        capabilities: crate::Capabilities {
            limits,
            alignments: crate::Alignments {
                buffer_copy_offset: wgt::BufferSize::new(4).unwrap(),
                buffer_copy_pitch: wgt::BufferSize::MIN,
                uniform_bounds_check_alignment: wgt::BufferSize::MIN,
                raw_tlas_instance_size: 0,
                ray_tracing_scratch_buffer_alignment: 0,
            },
            downlevel: wgt::DownlevelCapabilities {
                flags: downlevel_flags,
                limits: wgt::DownlevelLimits {},
                shader_model: wgt::ShaderModel::Sm2,
            },
            cooperative_matrix_properties: Vec::new(),
        },
    })
}

impl crate::Adapter for Adapter {
    type A = Api;

    unsafe fn open(
        &self,
        _features: wgt::Features,
        _limits: &wgt::Limits,
        _memory_hints: &wgt::MemoryHints,
    ) -> Result<crate::OpenDevice<Api>, crate::DeviceError> {
        Ok(crate::OpenDevice {
            queue: unsafe { Queue::new(self.shared.clone()) }?,
            device: Device::new(self.shared.clone()),
        })
    }

    unsafe fn texture_format_capabilities(
        &self,
        format: wgt::TextureFormat,
    ) -> crate::TextureFormatCapabilities {
        texture::format_capabilities(format)
    }

    unsafe fn surface_capabilities(
        &self,
        _surface: &Surface,
    ) -> Option<crate::SurfaceCapabilities> {
        Some(crate::SurfaceCapabilities {
            formats: vec![wgt::TextureFormat::Rgba8Unorm],
            maximum_frame_latency: 2..=2,
            current_extent: None,
            usage: wgt::TextureUses::COLOR_TARGET,
            present_modes: vec![wgt::PresentMode::Fifo],
            composite_alpha_modes: vec![wgt::CompositeAlphaMode::Opaque],
        })
    }

    unsafe fn get_presentation_timestamp(&self) -> wgt::PresentationTimestamp {
        wgt::PresentationTimestamp::INVALID_TIMESTAMP
    }

    fn get_ordered_buffer_usages(&self) -> wgt::BufferUses {
        wgt::BufferUses::INCLUSIVE | wgt::BufferUses::MAP_WRITE
    }

    fn get_ordered_texture_usages(&self) -> wgt::TextureUses {
        wgt::TextureUses::INCLUSIVE
            | wgt::TextureUses::COLOR_TARGET
            | wgt::TextureUses::DEPTH_STENCIL_WRITE
    }
}
