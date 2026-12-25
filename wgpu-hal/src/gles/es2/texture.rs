use alloc::{sync::Arc, vec::Vec};

use glow::HasContext as _;
use parking_lot::Mutex;

use super::out_of_memory;
use crate::gles::conv;

const ETC1_RGB8_OES: u32 = 0x8D64;

/// The filters and address modes of a texture, which stand in for a sampler object.
pub(super) type Parameters = [u32; 4];

const PARAMETERS: Parameters = [
    glow::TEXTURE_MIN_FILTER,
    glow::TEXTURE_MAG_FILTER,
    glow::TEXTURE_WRAP_S,
    glow::TEXTURE_WRAP_T,
];

/// Turns sRGB into gamma 2.2, which products of colors stay in.
pub(super) fn gamma_table() -> [u8; 256] {
    core::array::from_fn(|value| {
        let value = value as f32 / 255.0;
        let linear = match value > 0.04045 {
            true => ((value + 0.055) / 1.055).powf(2.4),
            false => value / 12.92,
        };
        (linear.powf(1.0 / 2.2) * 255.0).round() as u8
    })
}

pub(super) fn linear_to_srgb(linear: f32) -> f32 {
    match linear > 0.0031308 {
        true => 1.055 * linear.powf(1.0 / 2.4) - 0.055,
        false => linear * 12.92,
    }
}

/// The adapter checks the format before it creates a texture.
pub(super) fn format_capabilities(format: wgt::TextureFormat) -> crate::TextureFormatCapabilities {
    use crate::TextureFormatCapabilities as Tfc;
    use wgt::TextureFormat as Tf;

    let sampled = Tfc::COPY_DST | Tfc::SAMPLED | Tfc::SAMPLED_LINEAR;
    let target = Tfc::COLOR_ATTACHMENT | Tfc::COLOR_ATTACHMENT_BLEND;
    match format {
        Tf::Rgba8Unorm | Tf::Rgba8UnormSrgb | Tf::Bgra8UnormSrgb => {
            sampled | target | Tfc::COPY_SRC
        }
        Tf::Rgba8Uint => Tfc::COPY_DST | Tfc::COPY_SRC | Tfc::SAMPLED,
        // It has 8 bits too, so only what shaders write to it fits.
        Tf::Rgba16Float => (sampled | target) - Tfc::COPY_DST,
        // Textures with one channel are luminance, so they repeat it in green and blue.
        Tf::R8Unorm | Tf::Etc2Rgb8Unorm | Tf::Etc2Rgb8UnormSrgb => sampled,
        // They all have 16 bits.
        Tf::Depth16Unorm | Tf::Depth24Plus | Tf::Depth32Float => Tfc::DEPTH_STENCIL_ATTACHMENT,
        _ => Tfc::empty(),
    }
}

#[derive(Clone, Copy, Debug)]
enum Image {
    Texture(glow::Texture),
    /// Depth buffers, which shaders cannot read.
    Renderbuffer(glow::Renderbuffer),
    /// Stands in for textures with layers, depth or samples. Shaders that read them fail to
    /// compile, and copies from them are left out.
    Missing,
}

#[derive(Debug)]
struct Framebuffer {
    raw: glow::Framebuffer,
    mip_level: u32,
    depth: Option<Texture>,
}

#[derive(Clone, Debug)]
pub struct Texture(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    image: Image,
    format: wgt::TextureFormat,
    size: wgt::Extent3d,
    mip_level_count: u32,
    /// Made when something renders to the texture. They live as long as it does.
    framebuffers: Mutex<Vec<Framebuffer>>,
    parameters: Mutex<Option<Parameters>>,
}

impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Texture {
    /// Red and blue are stored in the other order, which only copies from and to buffers can tell.
    pub fn is_bgra(&self) -> bool {
        self.0.format == wgt::TextureFormat::Bgra8UnormSrgb
    }

    /// Leaves the new texture bound.
    pub unsafe fn new(
        gl: &glow::Context,
        desc: &crate::TextureDescriptor,
    ) -> Result<Self, crate::DeviceError> {
        let is_plain = desc.dimension == wgt::TextureDimension::D2
            && desc.size.depth_or_array_layers == 1
            && desc.sample_count == 1;
        let image = if !is_plain {
            log::debug!("OpenGL ES 2.0 does not implement the texture {desc:?}");
            Image::Missing
        } else if desc.format.is_depth_stencil_format() {
            let raw = unsafe { gl.create_renderbuffer() }.map_err(out_of_memory)?;
            unsafe { gl.bind_renderbuffer(glow::RENDERBUFFER, Some(raw)) };
            unsafe {
                gl.renderbuffer_storage(
                    glow::RENDERBUFFER,
                    glow::DEPTH_COMPONENT16,
                    desc.size.width as i32,
                    desc.size.height as i32,
                )
            };
            Image::Renderbuffer(raw)
        } else {
            let raw = unsafe { gl.create_texture() }.map_err(out_of_memory)?;
            unsafe { gl.bind_texture(glow::TEXTURE_2D, Some(raw)) };
            // Compressed levels come with their first upload.
            if let Some((_, external)) = uncompressed(desc.format) {
                for mip_level in 0..desc.mip_level_count {
                    let size = desc.size.mip_level_size(mip_level, desc.dimension);
                    unsafe {
                        gl.tex_image_2d(
                            glow::TEXTURE_2D,
                            mip_level as i32,
                            external as i32,
                            size.width as i32,
                            size.height as i32,
                            0,
                            external,
                            glow::UNSIGNED_BYTE,
                            glow::PixelUnpackData::Slice(None),
                        )
                    };
                }
            }
            Image::Texture(raw)
        };
        let texture = Self(Arc::new(Inner {
            image,
            format: desc.format,
            size: desc.size,
            mip_level_count: desc.mip_level_count,
            framebuffers: Mutex::default(),
            parameters: Mutex::default(),
        }));
        if texture.raw().is_some() {
            // For shaders that read it without a sampler. With GL's own values, which ask for mip
            // levels, they would read black.
            let (filter, wrap) = (glow::NEAREST, glow::CLAMP_TO_EDGE);
            unsafe { texture.set_parameters(gl, [filter, filter, wrap, wrap]) };
        }
        unsafe { texture.log_allocation_error(gl) };
        Ok(texture)
    }

    /// Only GL's error tells that the memory did not suffice. The texture is just black then.
    unsafe fn log_allocation_error(&self, gl: &glow::Context) {
        let error = unsafe { gl.get_error() };
        if error != glow::NO_ERROR {
            log::error!("GL error {error:#x} after allocating {:?}", self.0);
        }
    }

    /// A color target without mip levels.
    pub unsafe fn new_color(
        gl: &glow::Context,
        size: wgt::Extent3d,
    ) -> Result<Self, crate::DeviceError> {
        let desc = crate::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgt::TextureDimension::D2,
            format: wgt::TextureFormat::Rgba8Unorm,
            usage: wgt::TextureUses::COLOR_TARGET,
            memory_flags: crate::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        unsafe { Self::new(gl, &desc) }
    }

    pub unsafe fn delete(self, gl: &glow::Context) {
        for framebuffer in self.0.framebuffers.lock().drain(..) {
            unsafe { gl.delete_framebuffer(framebuffer.raw) };
        }
        match self.0.image {
            Image::Texture(raw) => unsafe { gl.delete_texture(raw) },
            Image::Renderbuffer(raw) => unsafe { gl.delete_renderbuffer(raw) },
            Image::Missing => {}
        }
    }

    /// `None` if shaders cannot read it.
    pub fn raw(&self) -> Option<glow::Texture> {
        match self.0.image {
            Image::Texture(raw) => Some(raw),
            _ => None,
        }
    }

    pub fn size(&self) -> [f32; 2] {
        [self.0.size.width as f32, self.0.size.height as f32]
    }

    /// Whether the first `count` mip levels are all that GL needs to read any of them.
    pub fn has_all_mips(&self, count: Option<u32>) -> bool {
        let count = count.unwrap_or(self.0.mip_level_count);
        count > 1 && count == self.0.size.max_mips(wgt::TextureDimension::D2)
    }

    pub fn parameters(&self) -> Option<Parameters> {
        *self.0.parameters.lock()
    }

    /// The texture has to be bound.
    pub unsafe fn set_parameters(&self, gl: &glow::Context, values: Parameters) {
        let previous = self.0.parameters.lock().replace(values);
        for (index, parameter) in PARAMETERS.into_iter().enumerate() {
            if previous.is_none_or(|previous| previous[index] != values[index]) {
                let value = values[index] as i32;
                unsafe { gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value) };
            }
        }
    }

    /// Attaches the texture to the bound framebuffer.
    pub unsafe fn attach(&self, gl: &glow::Context, mip_level: u32) {
        match self.0.image {
            Image::Texture(raw) => unsafe {
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(raw),
                    mip_level as i32,
                )
            },
            Image::Renderbuffer(raw) => unsafe {
                gl.framebuffer_renderbuffer(
                    glow::FRAMEBUFFER,
                    glow::DEPTH_ATTACHMENT,
                    glow::RENDERBUFFER,
                    Some(raw),
                )
            },
            Image::Missing => {}
        }
    }

    /// Binds the framebuffer of a mip level of the texture, with `depth`.
    ///
    /// Each level has only one. With two, a Mali-400 loses what the second drew into the texture
    /// when the first is used again.
    pub unsafe fn bind_framebuffer(
        &self,
        gl: &glow::Context,
        mip_level: u32,
        depth: Option<&Texture>,
    ) -> Result<(), crate::DeviceError> {
        let depth_buffer = match depth.map(|depth| &depth.0.image) {
            None => None,
            Some(Image::Renderbuffer(raw)) => Some(*raw),
            Some(Image::Texture(_) | Image::Missing) => {
                log::error!("{depth:?} cannot be a depth buffer");
                return Err(crate::DeviceError::Unexpected);
            }
        };
        let mut framebuffers = self.0.framebuffers.lock();
        let known = framebuffers
            .iter()
            .position(|framebuffer| framebuffer.mip_level == mip_level);
        let index = match known {
            Some(index) => {
                let framebuffer = &framebuffers[index];
                unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer.raw)) };
                if framebuffer.depth.as_ref() == depth {
                    return Ok(());
                }
                index
            }
            None => {
                let raw = unsafe { gl.create_framebuffer() }.map_err(out_of_memory)?;
                unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, Some(raw)) };
                unsafe { self.attach(gl, mip_level) };
                framebuffers.push(Framebuffer {
                    raw,
                    mip_level,
                    depth: None,
                });
                framebuffers.len() - 1
            }
        };
        // In a new framebuffer there is no other one to remove, only `self` if it is one.
        if known.is_some() || depth_buffer.is_some() {
            let (target, kind) = (glow::DEPTH_ATTACHMENT, glow::RENDERBUFFER);
            unsafe { gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, target, kind, depth_buffer) };
        }
        framebuffers[index].depth = depth.cloned();
        let status = unsafe { gl.check_framebuffer_status(glow::FRAMEBUFFER) };
        if status != glow::FRAMEBUFFER_COMPLETE {
            log::error!("Mip level {mip_level} of {self:?} cannot be rendered to: {status:#x}");
            unsafe { gl.delete_framebuffer(framebuffers.swap_remove(index).raw) };
            return Err(crate::DeviceError::Unexpected);
        }
        Ok(())
    }

    /// The texture has to be bound. `gamma` is the [`gamma_table`].
    pub unsafe fn upload(
        &self,
        gl: &glow::Context,
        bytes: &[u8],
        copy: &crate::BufferTextureCopy,
        gamma: &[u8; 256],
    ) {
        let bytes = &bytes[copy.buffer_layout.offset as usize..];
        let mip_level = copy.texture_base.mip_level as i32;
        let origin = copy.texture_base.origin;
        // Copies of compressed textures come in whole blocks, but GL wants the size of the level.
        let level = self
            .0
            .size
            .mip_level_size(copy.texture_base.mip_level, wgt::TextureDimension::D2);
        let width = copy.size.width.min(level.width);
        let height = copy.size.height.min(level.height);
        if width == 0 || height == 0 {
            return;
        }
        let Some((pixel_bytes, external)) = uncompressed(self.0.format) else {
            let row_bytes = width.div_ceil(4) * 8;
            let stride = copy.buffer_layout.bytes_per_row;
            let is_whole = origin == wgt::Origin3d::ZERO
                && (width, height) == (level.width, level.height)
                && stride.is_none_or(|stride| stride == row_bytes);
            if !is_whole {
                // wgpu clears large textures in parts. Without contents they are black anyway.
                return log::error!("ETC1 cannot write a part of {:?}", self.0);
            }
            let size = row_bytes * height.div_ceil(4);
            unsafe {
                gl.compressed_tex_image_2d(
                    glow::TEXTURE_2D,
                    mip_level,
                    ETC1_RGB8_OES as i32,
                    width as i32,
                    height as i32,
                    0,
                    size as i32,
                    &bytes[..size as usize],
                )
            };
            return unsafe { self.log_allocation_error(gl) };
        };

        let row_bytes = width as usize * pixel_bytes;
        let stride = copy.buffer_layout.bytes_per_row;
        let stride = stride.map_or(row_bytes, |stride| stride as usize);
        // ES 2.0 cannot skip the padding of rows. Packing some at a time bounds the memory it takes.
        let is_ready = stride == row_bytes && !self.0.format.is_srgb();
        let rows_per_upload = if is_ready {
            height as usize
        } else {
            (256 * 1024 / row_bytes).max(1)
        };
        let mut packed = Vec::new();
        for first_row in (0..height as usize).step_by(rows_per_upload) {
            let rows = rows_per_upload.min(height as usize - first_row);
            let source = &bytes[first_row * stride..];
            let pixels = if is_ready {
                &source[..rows * row_bytes]
            } else {
                packed.clear();
                for row in source.chunks(stride).take(rows) {
                    packed.extend_from_slice(&row[..row_bytes]);
                }
                if self.0.format.is_srgb() {
                    for pixel in packed.chunks_exact_mut(4) {
                        for channel in &mut pixel[..3] {
                            *channel = gamma[usize::from(*channel)];
                        }
                        if self.is_bgra() {
                            pixel.swap(0, 2);
                        }
                    }
                }
                &packed
            };
            unsafe {
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    mip_level,
                    origin.x as i32,
                    origin.y as i32 + first_row as i32,
                    width as i32,
                    rows as i32,
                    external,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(pixels)),
                )
            };
        }
    }
}

/// The bytes of a pixel and the GL format, or `None` for ETC1.
fn uncompressed(format: wgt::TextureFormat) -> Option<(usize, u32)> {
    use wgt::TextureFormat as Tf;

    match format {
        Tf::Rgba8Unorm
        | Tf::Rgba8UnormSrgb
        | Tf::Bgra8UnormSrgb
        | Tf::Rgba8Uint
        | Tf::Rgba16Float => Some((4, glow::RGBA)),
        Tf::R8Unorm => Some((1, glow::LUMINANCE)),
        Tf::Etc2Rgb8Unorm | Tf::Etc2Rgb8UnormSrgb => None,
        _ => unreachable!("no texture has the format {format:?}"),
    }
}

#[derive(Debug)]
pub struct TextureView {
    pub(super) texture: Texture,
    pub(super) mip_level: u32,
    /// Whether passes get linear colors to encode.
    pub(super) is_srgb: bool,
    /// Whether it has all mip levels, down to one pixel.
    pub(super) has_mips: bool,
}

/// Textures take over its values when a draw uses both.
#[derive(Clone, Copy, Debug)]
pub struct Sampler(Parameters);

impl Sampler {
    pub(super) fn new(desc: &crate::SamplerDescriptor) -> Self {
        let (min_filter, mag_filter) =
            conv::map_filter_modes(desc.min_filter, desc.mag_filter, desc.mipmap_filter);
        Self([
            min_filter,
            mag_filter,
            conv::map_address_mode(desc.address_modes[0]),
            conv::map_address_mode(desc.address_modes[1]),
        ])
    }

    pub(super) fn parameters(&self, has_mips: bool) -> Parameters {
        let mut parameters = self.0;
        // A texture without all of its mip levels is black under a filter that reads them.
        if !has_mips {
            parameters[0] = match parameters[0] {
                glow::NEAREST_MIPMAP_NEAREST | glow::NEAREST_MIPMAP_LINEAR => glow::NEAREST,
                _ => glow::LINEAR,
            };
        }
        parameters
    }
}
