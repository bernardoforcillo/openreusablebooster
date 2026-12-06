//! Offscreen render of the full frame (scene + egui panels).

mod common;

use common::{UP, gpu, is_booster, is_panel, is_sky, still};
use viewer::flight::Flight;
use viewer::frame::FrameRenderer;
use viewer::gpu::{COLOR_FORMAT, Gpu};
use viewer::offscreen::{Image, render_frame_image};
use viewer::render::Viewport;
use viewer::state::ViewerState;

const W: u32 = 640;
const H: u32 = 400;

fn shot(gpu: &Gpu, show_ui: bool) -> (Image, Viewport) {
    let flight: Flight = still([0.0, 0.0, 1000.0], UP).flight();
    let mut state = ViewerState::new(&flight, "still.parquet");
    state.show_ui = show_ui;
    let mut fr = FrameRenderer::new(gpu, COLOR_FORMAT);
    render_frame_image(gpu, &mut fr, &mut state, &flight, W, H)
}

#[track_caller]
fn assert_px(img: &Image, x: u32, y: u32, pred: fn([u8; 4]) -> bool, what: &str) {
    let p = img.pixel(x, y);
    assert!(pred(p), "({x}, {y}) = {p:?}: expected {what}");
}

#[test]
fn screenshot_with_ui_has_panels_and_centered_booster() {
    let Some(gpu) = gpu() else { return };
    let (img, vp) = shot(gpu, true);
    assert_eq!((img.width, img.height), (W, H));
    assert_px(&img, 320, 5, is_panel, "top panel");
    assert_px(&img, 320, 395, is_panel, "bottom panel");
    assert!(vp.h < H as f32 && vp.y > 0.0, "{vp:?}");
    let cx = (vp.x + vp.w / 2.0) as u32;
    let cy = (vp.y + vp.h / 2.0) as u32;
    assert_px(&img, cx, cy, is_booster, "booster at the viewport centre");
}

#[test]
fn screenshot_without_ui_is_full_scene() {
    let Some(gpu) = gpu() else { return };
    let (img, vp) = shot(gpu, false);
    assert_eq!(
        vp,
        Viewport {
            x: 0.0,
            y: 0.0,
            w: W as f32,
            h: H as f32
        }
    );
    assert_px(&img, 320, 5, is_sky, "sky");
    assert_px(&img, 320, 200, is_booster, "booster");
}

#[test]
fn ui_frame_is_deterministic() {
    let Some(gpu) = gpu() else { return };
    let flight: Flight = still([0.0, 0.0, 1000.0], UP).flight();
    let mut state = ViewerState::new(&flight, "still.parquet");
    let mut fr = FrameRenderer::new(gpu, COLOR_FORMAT);
    let (a, va) = render_frame_image(gpu, &mut fr, &mut state, &flight, W, H);
    let (b, vb) = render_frame_image(gpu, &mut fr, &mut state, &flight, W, H);
    assert_eq!(va, vb);
    assert!(a.rgba == b.rgba, "consecutive frames differ");
}

/// Full frame at `w × h` with the panels, for the still flight.
fn shot_sized(gpu: &Gpu, w: u32, h: u32) -> (Image, Viewport) {
    let flight: Flight = still([0.0, 0.0, 1000.0], UP).flight();
    let mut state = ViewerState::new(&flight, "still.parquet");
    let mut fr = FrameRenderer::new(gpu, COLOR_FORMAT);
    render_frame_image(gpu, &mut fr, &mut state, &flight, w, h)
}

#[test]
fn charts_panel_renders() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (1024, 640);
    let (img, vp) = shot_sized(gpu, w, h);
    assert!(vp.w <= (w - 340) as f32, "{vp:?}");
    let charts = w - 350;
    let n = common::count(&img, charts, 60, w, 561, |p| !is_panel(p));
    assert!(n >= 500, "only {n} non-panel pixels in the chart panel");
    assert_px(&img, 100, 5, is_panel, "top panel");
    assert_px(&img, 100, h - 5, is_panel, "bottom panel");
}

#[test]
fn charts_fit_short_window() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (800, 400);
    let (img, vp) = shot_sized(gpu, w, h);
    assert!(vp.w <= (w - 340) as f32, "{vp:?}");
    // Band of the fourth chart: its background (≈ 10) is not panel fill.
    let y0 = (vp.y + 0.8 * vp.h) as u32;
    let y1 = (vp.y + vp.h - 2.0) as u32;
    let n = common::count(&img, w - 350, y0, w, y1 + 1, |p| !is_panel(p));
    assert!(
        n >= 200,
        "only {n} non-panel pixels in y {y0}..={y1}: fourth chart cut off"
    );
}

#[test]
fn charts_hidden_when_narrow() {
    let Some(gpu) = gpu() else { return };
    let (img, vp) = shot_sized(gpu, 640, 400);
    assert_eq!(vp.w, 640.0, "{vp:?}");
    assert_px(&img, 320, 5, is_panel, "top panel");
    assert_px(&img, 320, 395, is_panel, "bottom panel");
}
