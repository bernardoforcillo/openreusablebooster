//! wgpu adapter and device, headless or for a window surface.

use std::fmt;
use std::sync::Arc;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window;

/// Colour format of the offscreen scene: sRGB, so the GPU converts the
/// palette's linear colours on output.
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Reverse-Z depth (cleared to 0, compared with `Greater`).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Device and queue ready to draw.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: wgpu::Backend,
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter(String),
    Device(String),
    /// The window surface could not be created.
    Surface(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no GPU adapter: {e}"),
            GpuError::Device(e) => write!(f, "device creation failed: {e}"),
            GpuError::Surface(e) => write!(f, "window surface creation failed: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Surface format: `Rgba8UnormSrgb`, then `Bgra8UnormSrgb`, then the first
/// sRGB format, then the first format; `None` for an empty list.
pub fn pick_surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    [F::Rgba8UnormSrgb, F::Bgra8UnormSrgb]
        .into_iter()
        .find(|f| formats.contains(f))
        .or_else(|| formats.iter().copied().find(|f| f.is_srgb()))
        .or_else(|| formats.first().copied())
}

/// Format of the view frames are drawn into: the sRGB variant of the
/// surface format. The scene shaders write linear colour, so on a non-sRGB
/// view (for example a `Bgra8Unorm` or `Rgb10a2Unorm` fallback) the scene
/// would come out too dark, while egui-wgpu would compensate on its own.
/// `Rgba16Float` (linear scRGB on Windows) has no sRGB variant and stays
/// unchanged, which is correct.
pub fn render_view_format(surface_format: wgpu::TextureFormat) -> wgpu::TextureFormat {
    surface_format.add_srgb_suffix()
}

/// Device and queue on `adapter`.
fn open_device(adapter: &wgpu::Adapter) -> Result<Gpu, GpuError> {
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("viewer"),
        ..Default::default()
    }))
    .map_err(|e| GpuError::Device(e.to_string()))?;
    Ok(Gpu {
        device,
        queue,
        adapter_name: info.name,
        backend: info.backend,
    })
}

impl Gpu {
    /// Windowless GPU for offscreen rendering. The backend can be forced
    /// with `WGPU_BACKEND` (for example `vulkan` or `dx12`).
    pub fn headless() -> Result<Gpu, GpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            apply_limit_buckets: false,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        open_device(&adapter)
    }

    /// GPU, surface and initial surface configuration for `window`, already
    /// configured. `Gpu` does not keep the adapter, so the configuration is
    /// built here from the surface capabilities; on resize the caller only
    /// updates `width`/`height` and reconfigures. The backend can be forced
    /// with `WGPU_BACKEND`, as for `headless`.
    pub fn for_window(
        event_loop: &ActiveEventLoop,
        window: Arc<Window>,
    ) -> Result<(Gpu, wgpu::Surface<'static>, wgpu::SurfaceConfiguration), GpuError> {
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
                event_loop.owned_display_handle(),
            ))
            .with_env(),
        );
        let size = window.inner_size();
        let surface = instance
            .create_surface(window)
            .map_err(|e| GpuError::Surface(e.to_string()))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let caps = surface.get_capabilities(&adapter);
        let format = pick_surface_format(&caps.formats).ok_or_else(|| {
            GpuError::NoAdapter(format!(
                "adapter {} cannot present to this window",
                adapter.get_info().name
            ))
        })?;
        let view_format = render_view_format(format);
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            // The backend's historical choice: sRGB, or linear scRGB for
            // `Rgba16Float`.
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: if view_format != format {
                vec![view_format]
            } else {
                Vec::new()
            },
        };
        let gpu = open_device(&adapter)?;
        surface.configure(&gpu.device, &config);
        Ok((gpu, surface, config))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormat as F;

    #[test]
    fn surface_format_prefers_srgb() {
        assert_eq!(
            pick_surface_format(&[F::Bgra8Unorm, F::Bgra8UnormSrgb]),
            Some(F::Bgra8UnormSrgb)
        );
        assert_eq!(
            pick_surface_format(&[F::Rgba8UnormSrgb, F::Bgra8UnormSrgb]),
            Some(F::Rgba8UnormSrgb)
        );
        assert_eq!(
            pick_surface_format(&[F::Bgra8UnormSrgb, F::Rgba8UnormSrgb]),
            Some(F::Rgba8UnormSrgb)
        );
        assert_eq!(pick_surface_format(&[F::Rgba16Float]), Some(F::Rgba16Float));
        assert_eq!(
            pick_surface_format(&[F::Rgb10a2Unorm, F::Bgra8Unorm]),
            Some(F::Rgb10a2Unorm)
        );
        assert_eq!(pick_surface_format(&[]), None);

        assert_eq!(render_view_format(F::Bgra8Unorm), F::Bgra8UnormSrgb);
        assert_eq!(render_view_format(F::Bgra8UnormSrgb), F::Bgra8UnormSrgb);
        assert_eq!(render_view_format(F::Rgba8Unorm), F::Rgba8UnormSrgb);
        assert_eq!(render_view_format(F::Rgba16Float), F::Rgba16Float);
    }
}
