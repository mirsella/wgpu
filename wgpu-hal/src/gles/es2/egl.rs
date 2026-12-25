//! The GL context and the window, through EGL.
//!
//! `gles/egl.rs` asks for OpenGL ES 3.0 all the way, so this shares nothing with it.

use alloc::{format, sync::Arc, vec::Vec};
use core::{ffi, fmt, ops::Deref, ptr, sync::atomic, time::Duration};

use khronos_egl as egl;
use parking_lot::{Mutex, MutexGuard, RwLock};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::{adapter, present::Presenter, Api, Device, Fence, Texture};

/// `EGL_OPENGL_ES3_BIT`, which is newer than EGL 1.4.
const OPENGL_ES3_BIT: egl::Int = 0x40;

fn failed<E: core::error::Error + Send + Sync + 'static>(
    what: &'static str,
) -> impl FnOnce(E) -> crate::InstanceError {
    move |error| crate::InstanceError::with_source(format!("{what} failed"), error)
}

/// The GL context, which one thread at a time can use.
pub struct Context {
    egl: egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
    config: egl::Config,
    raw: egl::Context,
    /// Stands in for a window, if the driver cannot do without.
    pbuffer: Option<egl::Surface>,
    gl: Mutex<glow::Context>,
}

// SAFETY: `gl` is only used under its lock, and only current on the thread that has it.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Context").field(&self.raw).finish()
    }
}

impl Context {
    /// Fails if the device has OpenGL ES 3.0, which the other GL backend is for.
    fn new() -> Result<Self, crate::InstanceError> {
        let egl = unsafe { egl::DynamicInstance::<egl::EGL1_4>::load_required() }
            .map_err(failed("opening libEGL"))?;
        let display = unsafe { egl.get_display(egl::DEFAULT_DISPLAY) }
            .ok_or_else(|| crate::InstanceError::new("there is no EGL display".into()))?;
        // Never terminated, because everything in this process shares the default display.
        let version = egl
            .initialize(display)
            .map_err(failed("initializing EGL"))?;
        let extensions = egl
            .query_string(Some(display), egl::EXTENSIONS)
            .map_err(failed("reading the EGL extensions"))?
            .to_string_lossy();

        // Other systems only test this, without a window.
        let window_bit = if cfg!(target_os = "android") {
            egl::WINDOW_BIT
        } else {
            0
        };
        let choose_config = |renderable_type| {
            let attributes = [
                egl::SURFACE_TYPE,
                egl::PBUFFER_BIT | window_bit,
                egl::RENDERABLE_TYPE,
                renderable_type,
                // Without sizes, EGL can pick 16 bits per pixel.
                egl::RED_SIZE,
                8,
                egl::GREEN_SIZE,
                8,
                egl::BLUE_SIZE,
                8,
                egl::ALPHA_SIZE,
                8,
                egl::NONE,
            ];
            egl.choose_first_config(display, &attributes)
        };
        let has_es3 = || crate::InstanceError::new("this device has OpenGL ES 3.0".into());
        // Older drivers do not know the bit. MediaTek's then takes 0.1 s to log a stack trace.
        let knows_es3 = version >= (1, 5) || extensions.contains("EGL_KHR_create_context");
        if knows_es3 && matches!(choose_config(OPENGL_ES3_BIT), Ok(Some(_))) {
            return Err(has_es3());
        }
        let config = choose_config(egl::OPENGL_ES2_BIT)
            .map_err(failed("choosing an EGL config"))?
            .ok_or_else(|| crate::InstanceError::new("EGL has no config for ES 2.0".into()))?;

        egl.bind_api(egl::OPENGL_ES_API)
            .map_err(failed("selecting OpenGL ES"))?;
        let attributes = [egl::CONTEXT_CLIENT_VERSION, 2, egl::NONE];
        let raw = egl
            .create_context(display, config, None, &attributes)
            .map_err(failed("creating an ES 2.0 context"))?;

        let pbuffer = if extensions.contains("EGL_KHR_surfaceless_context") {
            None
        } else {
            let attributes = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
            let pbuffer = egl.create_pbuffer_surface(display, config, &attributes);
            Some(pbuffer.map_err(failed("creating a pbuffer"))?)
        };

        egl.make_current(display, pbuffer, pbuffer, Some(raw))
            .map_err(failed("using the ES 2.0 context"))?;
        let gl = unsafe {
            glow::Context::from_loader_function(|name| {
                egl.get_proc_address(name)
                    .map_or(ptr::null(), |function| function as *const ffi::c_void)
            })
        };
        let context = Self {
            egl,
            display,
            config,
            raw,
            pbuffer,
            gl: Mutex::new(gl),
        };
        context.release();
        // Drivers may return a newer version than the one they were asked for.
        if glow::HasContext::version(&*context.gl.lock()).major >= 3 {
            return Err(has_es3());
        }
        Ok(context)
    }

    /// Makes the context current on this thread until the result is dropped.
    pub fn lock(&self) -> Current<'_> {
        let gl = self.gl.lock();
        self.make_current(self.pbuffer)
            .expect("no other thread uses the context");
        Current { gl, context: self }
    }

    fn make_current(&self, surface: Option<egl::Surface>) -> Result<(), egl::Error> {
        self.egl
            .make_current(self.display, surface, surface, Some(self.raw))
    }

    fn release(&self) {
        if let Err(error) = self.egl.make_current(self.display, None, None, None) {
            log::error!("Releasing the GL context failed: {error}");
        }
    }

    fn destroy_surface(&self, surface: egl::Surface) {
        if let Err(error) = self.egl.destroy_surface(self.display, surface) {
            log::error!("Destroying an EGL surface failed: {error}");
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Some(pbuffer) = self.pbuffer {
            self.destroy_surface(pbuffer);
        }
        if let Err(error) = self.egl.destroy_context(self.display, self.raw) {
            log::error!("Destroying the GL context failed: {error}");
        }
    }
}

pub struct Current<'a> {
    gl: MutexGuard<'a, glow::Context>,
    context: &'a Context,
}

impl Deref for Current<'_> {
    type Target = glow::Context;

    fn deref(&self) -> &glow::Context {
        &self.gl
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        self.context.release();
    }
}

#[derive(Debug)]
pub struct Instance {
    context: Arc<Context>,
    flags: wgt::InstanceFlags,
}

impl crate::Instance for Instance {
    type A = Api;

    unsafe fn init(desc: &crate::InstanceDescriptor<'_>) -> Result<Self, crate::InstanceError> {
        Ok(Self {
            context: Arc::new(Context::new()?),
            flags: desc.flags,
        })
    }

    unsafe fn create_surface(
        &self,
        _display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
    ) -> Result<Surface, crate::InstanceError> {
        let RawWindowHandle::AndroidNdk(handle) = window_handle else {
            let message = format!("OpenGL ES 2.0 cannot present to {window_handle:?}");
            return Err(crate::InstanceError::new(message));
        };
        Ok(Surface {
            context: self.context.clone(),
            window: handle.a_native_window,
            swapchain: RwLock::new(None),
        })
    }

    unsafe fn enumerate_adapters(
        &self,
        _surface_hint: Option<&Surface>,
    ) -> Vec<crate::ExposedAdapter<Api>> {
        Vec::from_iter(adapter::expose(self.context.clone(), self.flags))
    }
}

#[derive(Debug)]
struct Swapchain {
    /// Missing if the window was gone already.
    surface: Option<egl::Surface>,
    presenter: Presenter,
    /// Whether presenting failed. The surface may never work again then.
    has_failed: atomic::AtomicBool,
}

#[derive(Debug)]
pub struct Surface {
    context: Arc<Context>,
    window: ptr::NonNull<ffi::c_void>,
    swapchain: RwLock<Option<Swapchain>>,
}

// SAFETY: EGL accepts both pointers on all threads.
unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

const NOT_CONFIGURED: crate::SurfaceError = crate::SurfaceError::Other("it is not configured");

impl Surface {
    pub(super) unsafe fn present(&self) -> Result<(), crate::SurfaceError> {
        let swapchain = self.swapchain.read();
        let swapchain = swapchain.as_ref().ok_or(NOT_CONFIGURED)?;
        let surface = swapchain.surface.ok_or(crate::SurfaceError::Lost)?;
        let gl = self.context.gl.lock();
        let mut result = self.context.make_current(Some(surface));
        if result.is_ok() {
            unsafe { swapchain.presenter.draw(&gl) };
            let egl = &self.context.egl;
            result = egl.swap_buffers(self.context.display, surface);
        }
        // Android can take the window away at any time. The context must not stay current then,
        // because the next thread that locks it would fail with EGL_BAD_ACCESS.
        self.context.release();
        result.map_err(|error| {
            log::error!("Presenting failed: {error}");
            // wgpu drops this result, so the next frame has to tell.
            swapchain.has_failed.store(true, atomic::Ordering::Relaxed);
            crate::SurfaceError::Lost
        })
    }

    fn create_window_surface(&self) -> Option<egl::Surface> {
        let context = &self.context;
        unsafe {
            context.egl.create_window_surface(
                context.display,
                context.config,
                self.window.as_ptr(),
                None,
            )
        }
        .inspect_err(|error| log::error!("Creating a surface for the window failed: {error}"))
        .ok()
    }
}

impl crate::Surface for Surface {
    type A = Api;

    unsafe fn configure(
        &self,
        device: &Device,
        config: &crate::SurfaceConfiguration,
    ) -> Result<(), crate::SurfaceError> {
        // After presenting failed, a surface may never work again. A window can only have one.
        unsafe { self.unconfigure(device) };
        let presenter = unsafe { Presenter::new(&self.context.lock(), config.extent) }?;
        *self.swapchain.write() = Some(Swapchain {
            surface: self.create_window_surface(),
            presenter,
            has_failed: atomic::AtomicBool::new(false),
        });
        Ok(())
    }

    unsafe fn unconfigure(&self, _device: &Device) {
        if let Some(swapchain) = self.swapchain.write().take() {
            unsafe { swapchain.presenter.delete(&self.context.lock()) };
            if let Some(surface) = swapchain.surface {
                self.context.destroy_surface(surface);
            }
        }
    }

    unsafe fn acquire_texture(
        &self,
        _timeout: Option<Duration>,
        _fence: &Fence,
    ) -> Result<crate::AcquiredSurfaceTexture<Api>, crate::SurfaceError> {
        let swapchain = self.swapchain.read();
        let swapchain = swapchain.as_ref().ok_or(NOT_CONFIGURED)?;
        // Android gives the app a new window later. Another error would stop all rendering.
        let _ = swapchain.surface.ok_or(crate::SurfaceError::Occluded)?;
        if swapchain.has_failed.load(atomic::Ordering::Relaxed) {
            return Err(crate::SurfaceError::Outdated);
        }
        Ok(crate::AcquiredSurfaceTexture {
            texture: swapchain.presenter.texture.clone(),
            suboptimal: false,
        })
    }

    unsafe fn discard_texture(&self, _texture: Texture) {}
}
