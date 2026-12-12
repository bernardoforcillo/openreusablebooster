//! Interactive window: winit event loop, wgpu surface and egui input, with
//! the same `FrameRenderer` as the offscreen screenshots.

use crate::flight::Flight;
use crate::frame::{FrameRenderer, FrameTarget};
use crate::gpu::{Gpu, GpuError, render_view_format};
use crate::input::{Action, key_action};
use crate::state::ViewerState;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{Window, WindowId};

/// How the window starts and (for tests) when it stops.
#[derive(Clone, Copy, Debug)]
pub struct WindowOptions {
    /// Initial inner size in physical pixels.
    pub size: (u32, u32),
    /// Exit after this many presented frames (smoke tests).
    pub exit_after_frames: Option<u32>,
}

/// Why the window could not run.
#[derive(Debug)]
pub enum AppError {
    EventLoop(String),
    Window(String),
    Gpu(GpuError),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::EventLoop(e) => write!(f, "event loop failed: {e}"),
            AppError::Window(e) => write!(f, "window creation failed: {e}"),
            AppError::Gpu(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AppError {}

/// Pixel deltas (touchpads) per wheel line.
const PIXELS_PER_WHEEL_LINE: f64 = 40.0;

/// Longest wall-clock step fed to the timeline in one frame. On Windows a
/// window drag or resize blocks the event loop; without the cap the
/// playback would jump forward by the whole stall.
const MAX_FRAME_DT_S: f64 = 0.25;

/// Delay before retrying a skipped frame (surface timeout, occluded window)
/// while frames are wanted continuously.
const RETRY_DELAY: Duration = Duration::from_millis(100);

/// Everything that exists only once the window is open.
struct Graphics {
    window: Arc<Window>,
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: FrameRenderer,
    egui: egui_winit::State,
}

impl Graphics {
    fn reconfigure(&self) {
        self.surface.configure(&self.gpu.device, &self.config);
    }
}

struct App {
    flight: Flight,
    state: ViewerState,
    opts: WindowOptions,
    gfx: Option<Graphics>,
    error: Option<AppError>,
    frames: u32,
    /// Time of the last frame while playing (`None` while paused, so
    /// pressing play does not jump by the time spent paused).
    last_tick: Option<Instant>,
    /// When egui wants the next frame (tooltips, animations).
    redraw_at: Option<Instant>,
    mods: ModifiersState,
    cursor: Option<PhysicalPosition<f64>>,
    dragging: bool,
}

/// Opens the window and runs until it is closed (or after
/// `opts.exit_after_frames` presented frames).
pub fn run(flight: Flight, state: ViewerState, opts: WindowOptions) -> Result<(), AppError> {
    let event_loop = EventLoop::new().map_err(|e| AppError::EventLoop(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App {
        flight,
        state,
        opts,
        gfx: None,
        error: None,
        frames: 0,
        last_tick: None,
        redraw_at: None,
        mods: ModifiersState::empty(),
        cursor: None,
        dragging: false,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| AppError::EventLoop(e.to_string()))?;
    match app.error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

impl App {
    fn create_graphics(&self, event_loop: &ActiveEventLoop) -> Result<Graphics, AppError> {
        let (w, h) = self.opts.size;
        let attrs = Window::default_attributes()
            .with_title(format!("ORB viewer — {}", self.state.file_label))
            .with_inner_size(PhysicalSize::new(w, h));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| AppError::Window(e.to_string()))?,
        );
        let (gpu, surface, config) =
            Gpu::for_window(event_loop, window.clone()).map_err(AppError::Gpu)?;
        let renderer = FrameRenderer::new(&gpu, render_view_format(config.format));
        let max_texture_side = gpu.device.limits().max_texture_dimension_2d as usize;
        let egui = egui_winit::State::new(
            renderer.egui_ctx().clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            Some(max_texture_side),
        );
        Ok(Graphics {
            window,
            gpu,
            surface,
            config,
            renderer,
            egui,
        })
    }

    fn request_redraw(&self) {
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }

    /// Frames are wanted continuously: while playing or counting frames.
    fn continuous(&self) -> bool {
        self.opts.exit_after_frames.is_some() || self.state.playback.playing
    }

    /// Keyboard and mouse for the camera and the state, unless egui wants
    /// them. Returns whether the state changed.
    fn handle_input(&mut self, event: &WindowEvent, egui_consumed: bool) -> bool {
        let Some(g) = &self.gfx else {
            return false;
        };
        let ctx = g.renderer.egui_ctx();
        match event {
            WindowEvent::ModifiersChanged(m) => {
                self.mods = m.state();
                false
            }
            WindowEvent::Focused(false) => {
                self.mods = ModifiersState::empty();
                self.dragging = false;
                false
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed
                    || egui_consumed
                    || ctx.egui_wants_keyboard_input()
                {
                    return false;
                }
                if !shortcut_allowed(self.mods) {
                    return false;
                }
                match key_action(&event.logical_key, self.mods.shift_key()) {
                    // Held keys repeat only for seeking.
                    Some(a) if !event.repeat || matches!(a, Action::Nudge(_)) => {
                        self.state.apply(a);
                        true
                    }
                    _ => false,
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                match state {
                    ElementState::Pressed => {
                        self.dragging =
                            !ctx.egui_wants_pointer_input() && !ctx.is_pointer_over_egui();
                    }
                    ElementState::Released => self.dragging = false,
                }
                false
            }
            WindowEvent::CursorMoved { position, .. } => {
                let last = self.cursor.replace(*position);
                match last {
                    Some(last) if self.dragging => {
                        let sample = self.flight.sample(self.state.playback.t);
                        self.state
                            .camera
                            .active_mut_at(&sample)
                            .rotate(position.x - last.x, position.y - last.y);
                        true
                    }
                    _ => false,
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if ctx.is_pointer_over_egui() {
                    return false;
                }
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(*y),
                    MouseScrollDelta::PixelDelta(p) => p.y / PIXELS_PER_WHEEL_LINE,
                };
                let sample = self.flight.sample(self.state.playback.t);
                self.state.camera.active_mut_at(&sample).zoom(lines);
                true
            }
            _ => false,
        }
    }

    /// Draws and presents one frame, then applies the redraw policy.
    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        // The timeline advances before every frame.
        let now = Instant::now();
        if let Some(prev) = self.last_tick {
            let dt = (now - prev).as_secs_f64().min(MAX_FRAME_DT_S);
            self.state.playback.advance(dt);
        }
        self.last_tick = self.state.playback.playing.then_some(now);
        self.redraw_at = None;

        let continuous = self.continuous();
        let Some(g) = self.gfx.as_mut() else {
            return;
        };
        let size = g.window.inner_size();
        if size.width == 0 || size.height == 0 {
            // Minimised: nothing to draw; `Resized` brings the window back.
            return;
        }
        if (size.width, size.height) != (g.config.width, g.config.height) {
            g.config.width = size.width;
            g.config.height = size.height;
            g.reconfigure();
        }
        let (texture, suboptimal) = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => (t, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => (t, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                g.reconfigure();
                g.window.request_redraw();
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                // Skip the frame; retry later if frames are wanted anyway.
                if continuous {
                    self.redraw_at = Some(Instant::now() + RETRY_DELAY);
                }
                return;
            }
        };

        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(render_view_format(g.config.format)),
            ..Default::default()
        });
        let raw_input = g.egui.take_egui_input(&g.window);
        let out = g.renderer.render(
            &g.gpu,
            FrameTarget {
                view: &view,
                size_px: [texture.texture.width(), texture.texture.height()],
                pixels_per_point: g.window.scale_factor() as f32,
            },
            raw_input,
            &mut self.state,
            &self.flight,
        );
        g.egui.handle_platform_output(&g.window, out.platform);
        g.window.pre_present_notify();
        g.gpu.queue.present(texture);
        if suboptimal {
            g.reconfigure();
        }

        self.frames = self.frames.saturating_add(1);
        if self
            .opts
            .exit_after_frames
            .is_some_and(|n| self.frames >= n)
        {
            event_loop.exit();
            return;
        }

        // Redraw policy. The UI may have started playback during the frame.
        if self.opts.exit_after_frames.is_some() || self.state.playback.playing {
            if self.last_tick.is_none() && self.state.playback.playing {
                self.last_tick = Some(Instant::now());
            }
            g.window.request_redraw();
        } else if out.repaint_delay.is_zero() {
            g.window.request_redraw();
        } else if out.repaint_delay != Duration::MAX {
            // `None` on overflow: wait for input instead.
            self.redraw_at = Instant::now().checked_add(out.repaint_delay);
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match self.create_graphics(event_loop) {
            Ok(g) => {
                g.window.request_redraw();
                self.gfx = Some(g);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn new_events(&mut self, _event_loop: &ActiveEventLoop, cause: StartCause) {
        if let StartCause::ResumeTimeReached { .. } = cause {
            self.redraw_at = None;
            self.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(g) = self.gfx.as_mut() else {
            return;
        };
        // egui sees every event first.
        let response = g.egui.on_window_event(&g.window, &event);
        if response.repaint {
            g.window.request_redraw();
        }
        match &event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    g.config.width = size.width;
                    g.config.height = size.height;
                    g.reconfigure();
                }
                g.window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.redraw(event_loop),
            _ => {
                if self.handle_input(&event, response.consumed) {
                    self.request_redraw();
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match self.redraw_at {
            Some(t) if Instant::now() >= t => {
                self.redraw_at = None;
                self.request_redraw();
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Some(t) => event_loop.set_control_flow(ControlFlow::WaitUntil(t)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Release the surface and the device before the window goes away.
        self.gfx = None;
    }
}

/// Whether a key press may trigger a viewer shortcut. Chords with Ctrl
/// (egui commands such as Ctrl +/- zoom, Ctrl+C) or Super belong to egui
/// or the OS. Ctrl+Alt stays allowed: Windows reports AltGr as Ctrl+Alt,
/// and on the Italian layout `[` and `]` are typed with AltGr.
fn shortcut_allowed(mods: ModifiersState) -> bool {
    !(mods.control_key() && !mods.alt_key()) && !mods.super_key()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_gate() {
        assert!(shortcut_allowed(ModifiersState::empty()));
        assert!(shortcut_allowed(ModifiersState::SHIFT));
        assert!(shortcut_allowed(ModifiersState::ALT));
        assert!(shortcut_allowed(
            ModifiersState::CONTROL | ModifiersState::ALT
        ));
        assert!(!shortcut_allowed(ModifiersState::CONTROL));
        assert!(!shortcut_allowed(
            ModifiersState::CONTROL | ModifiersState::SHIFT
        ));
        assert!(!shortcut_allowed(ModifiersState::SUPER));
        assert!(!shortcut_allowed(
            ModifiersState::SUPER | ModifiersState::ALT
        ));
    }
}
