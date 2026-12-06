//! One complete frame: the scene plus the egui panels, drawn the same way
//! into a window surface or an offscreen texture.

use crate::flight::Flight;
use crate::gpu::Gpu;
use crate::render::{SceneRenderer, SceneTarget, Viewport};
use crate::scene::{SceneFrame, build_scene};
use crate::state::ViewerState;
use crate::ui::draw_ui;
use std::time::Duration;

/// Where a frame is drawn.
pub struct FrameTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub size_px: [u32; 2],
    /// Only used by `render_frame_image` to fill `RawInput`; `render`
    /// converts points to pixels with `full_output.pixels_per_point`
    /// (Decision 12).
    pub pixels_per_point: f32,
}

/// What the caller needs after a frame.
pub struct FrameOutput {
    pub platform: egui::PlatformOutput,
    /// Rectangle the scene was drawn into, in pixels.
    pub scene_viewport: Viewport,
    /// When egui wants the next frame (`Duration::MAX`: only on input).
    pub repaint_delay: Duration,
}

/// Scene renderer and egui, sharing one target.
pub struct FrameRenderer {
    scene: SceneRenderer,
    ctx: egui::Context,
    egui: egui_wgpu::Renderer,
}

/// Central rectangle in points → viewport in pixels, limited to the target.
/// Width and height are never negative; the scene pass is skipped when
/// either is below 1 pixel (Decision 13).
fn central_viewport(rect: egui::Rect, pixels_per_point: f32, size_px: [u32; 2]) -> Viewport {
    let (w, h) = (size_px[0] as f32, size_px[1] as f32);
    let px = |v: f32, max: f32| {
        let v = (v * pixels_per_point).round();
        if v.is_finite() {
            v.clamp(0.0, max)
        } else {
            0.0
        }
    };
    let (x0, y0) = (px(rect.min.x, w), px(rect.min.y, h));
    let (x1, y1) = (px(rect.max.x, w), px(rect.max.y, h));
    Viewport {
        x: x0,
        y: y0,
        w: (x1 - x0).max(0.0),
        h: (y1 - y0).max(0.0),
    }
}

impl FrameRenderer {
    /// `format` is the format of the view frames are drawn into. The egui
    /// theme is fixed to dark, so screenshots match the window whatever the
    /// system theme (Decision 12).
    pub fn new(gpu: &Gpu, format: wgpu::TextureFormat) -> FrameRenderer {
        let ctx = egui::Context::default();
        ctx.set_theme(egui::ThemePreference::Dark);
        FrameRenderer {
            scene: SceneRenderer::new(gpu, format),
            ctx,
            egui: egui_wgpu::Renderer::new(
                &gpu.device,
                format,
                egui_wgpu::RendererOptions::default(),
            ),
        }
    }

    pub fn egui_ctx(&self) -> &egui::Context {
        &self.ctx
    }

    /// Runs the UI (if shown), draws the scene into the free central
    /// rectangle, then the panels over it, and submits the work.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        target: FrameTarget<'_>,
        raw_input: egui::RawInput,
        state: &mut ViewerState,
        flight: &Flight,
    ) -> FrameOutput {
        let size_px = target.size_px;

        // 1–2. UI, which may change the state (time, options, camera).
        let sample = flight.sample(state.playback.t);
        let (full_output, viewport) = if state.show_ui {
            let mut central = egui::Rect::NOTHING;
            let out = self.ctx.run_ui(raw_input, |ui| {
                central = draw_ui(ui, state, flight, &sample);
            });
            let vp = central_viewport(central, out.pixels_per_point, size_px);
            (out, vp)
        } else {
            let out = self.ctx.run_ui(raw_input, |_| {});
            let vp = Viewport {
                x: 0.0,
                y: 0.0,
                w: size_px[0] as f32,
                h: size_px[1] as f32,
            };
            (out, vp)
        };
        let ppp = full_output.pixels_per_point;

        // 3. Scene at the time chosen after the UI (the slider may have moved it).
        let sample = flight.sample(state.playback.t);
        let scene_frame = if viewport.w >= 1.0 && viewport.h >= 1.0 {
            let view = state.camera.view(&sample, viewport.w / viewport.h);
            build_scene(flight, &sample, view, &state.scene)
        } else {
            // Only the sky clear remains (Decision 13).
            SceneFrame {
                view: state.camera.view(&sample, 1.0),
                draws: Vec::new(),
                grid: Vec::new(),
                lines: Vec::new(),
                overlay: Vec::new(),
            }
        };

        // 4. egui textures and buffers, then scene pass and egui pass.
        let mut textures_delta = full_output.textures_delta;
        for (id, deltas) in std::mem::take(&mut textures_delta.set) {
            for delta in &deltas {
                self.egui.update_texture(&gpu.device, &gpu.queue, id, delta);
            }
        }
        let paint_jobs = self.ctx.tessellate(full_output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size_px,
            pixels_per_point: ppp,
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        let egui_cmds =
            self.egui
                .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &paint_jobs, &screen);
        self.scene.render(
            gpu,
            &mut encoder,
            SceneTarget {
                view: target.view,
                size_px,
                viewport,
            },
            &scene_frame,
        );
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui.render(&mut pass, &paint_jobs, &screen);
        }
        gpu.queue
            .submit(egui_cmds.into_iter().chain([encoder.finish()]));
        for id in &textures_delta.free {
            self.egui.free_texture(id);
        }

        let repaint_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        FrameOutput {
            platform: full_output.platform_output,
            scene_viewport: viewport,
            repaint_delay,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn central_viewport_scales_and_clamps() {
        let r = egui::Rect::from_min_max(egui::pos2(0.0, 30.0), egui::pos2(320.0, 170.0));
        assert_eq!(
            central_viewport(r, 2.0, [640, 400]),
            Viewport {
                x: 0.0,
                y: 60.0,
                w: 640.0,
                h: 280.0
            }
        );
        // Panels taller than the target: inverted rectangle, empty viewport.
        let r = egui::Rect::from_min_max(egui::pos2(0.0, 30.0), egui::pos2(16.0, 10.0));
        let vp = central_viewport(r, 1.0, [16, 16]);
        assert_eq!((vp.w, vp.h), (16.0, 0.0));
        let vp = central_viewport(egui::Rect::NOTHING, 1.0, [16, 16]);
        assert!(vp.w >= 0.0 && vp.h >= 0.0 && vp.x.is_finite(), "{vp:?}");
    }
}
