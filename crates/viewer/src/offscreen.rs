//! Renders the scene, or a complete frame with the panels, into a texture
//! and reads the pixels back (screenshots and tests).

use crate::flight::Flight;
use crate::frame::{FrameRenderer, FrameTarget};
use crate::gpu::{COLOR_FORMAT, Gpu};
use crate::render::{SceneRenderer, SceneTarget, Viewport};
use crate::scene::SceneFrame;
use crate::state::ViewerState;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

/// 8-bit RGBA image, rows top to bottom, already in sRGB.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Image {
    /// Pixel `(x, y)`, origin at the top left.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) outside {}x{}",
            self.width,
            self.height
        );
        let i = ((y as usize) * (self.width as usize) + x as usize) * 4;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Writes an 8-bit RGBA PNG without conversion (the bytes are already sRGB).
    pub fn write_png(&self, path: &Path) -> std::io::Result<()> {
        let file = BufWriter::new(File::create(path)?);
        let mut encoder = png::Encoder::new(file, self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(std::io::Error::other)?;
        writer
            .write_image_data(&self.rgba)
            .map_err(std::io::Error::other)?;
        writer.finish().map_err(std::io::Error::other)
    }
}

/// Colour texture that can be drawn into and copied back.
fn offscreen_texture(gpu: &Gpu, width: u32, height: u32) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Copies `texture` (already rendered and submitted) back from the GPU.
fn read_back(gpu: &Gpu, texture: &wgpu::Texture) -> Image {
    let device = &gpu.device;
    let size = texture.size();
    let (width, height) = (size.width, size.height);

    // Readback buffer rows must be aligned to 256 bytes.
    let row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = row.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(padded_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("waiting for the GPU failed");
    rx.recv()
        .expect("map_async callback not called")
        .expect("buffer readback failed");

    let mut rgba = Vec::with_capacity((row * height) as usize);
    {
        let data = slice
            .get_mapped_range()
            .expect("readback buffer not mapped");
        for chunk in data.chunks(padded_row as usize) {
            rgba.extend_from_slice(&chunk[..row as usize]);
        }
    }
    readback.unmap();
    Image {
        width,
        height,
        rgba,
    }
}

/// Draws `frame` into a `width × height` image (the viewport is the whole
/// image) and reads it back from the GPU.
pub fn render_scene_image(
    gpu: &Gpu,
    renderer: &mut SceneRenderer,
    frame: &SceneFrame,
    width: u32,
    height: u32,
) -> Image {
    let texture = offscreen_texture(gpu, width, height);
    let view = texture.create_view(&Default::default());
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen"),
        });
    renderer.render(
        gpu,
        &mut encoder,
        SceneTarget {
            view: &view,
            size_px: [width, height],
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                w: width as f32,
                h: height as f32,
            },
        },
        frame,
    );
    gpu.queue.submit([encoder.finish()]);
    read_back(gpu, &texture)
}

/// Draws a complete frame (scene and, if `state.show_ui`, the panels) into
/// a `width × height` image at 1 pixel per point, and returns it with the
/// scene viewport. The frame runs twice and the second is kept, so egui's
/// layout (sizes measured in the previous pass) is stable (Decision 8).
pub fn render_frame_image(
    gpu: &Gpu,
    fr: &mut FrameRenderer,
    state: &mut ViewerState,
    flight: &Flight,
    width: u32,
    height: u32,
) -> (Image, Viewport) {
    let texture = offscreen_texture(gpu, width, height);
    let view = texture.create_view(&Default::default());
    let pixels_per_point = 1.0;
    let raw_input = || {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32, height as f32) / pixels_per_point,
            )),
            ..Default::default()
        };
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(pixels_per_point);
        input
    };
    let mut frame = |state: &mut ViewerState| {
        let target = FrameTarget {
            view: &view,
            size_px: [width, height],
            pixels_per_point,
        };
        fr.render(gpu, target, raw_input(), state, flight)
            .scene_viewport
    };
    frame(state);
    let viewport = frame(state);
    (read_back(gpu, &texture), viewport)
}
