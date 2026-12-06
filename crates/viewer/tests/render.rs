//! Headless scene render: pixel checks with tolerant colour classifiers
//! (Decision 9).

mod common;

use common::{UP, count, gpu, is_booster, is_ground, is_pad, is_sky, still};
use glam::{DVec3, Mat4, Vec3};
use viewer::camera::{Camera, CameraMode, Orbit, booster_focus, camera_view};
use viewer::gpu::{COLOR_FORMAT, Gpu};
use viewer::offscreen::{Image, render_scene_image};
use viewer::render::{MAX_DRAWS, SceneRenderer};
use viewer::scene::{MeshKind, SceneFrame, SceneOptions, build_scene};
use viewer::synth::SynthFlight;

const W: u32 = 320;
const H: u32 = 240;

/// Scene at t = 0 with the default follow camera.
fn frame_of(synth: &SynthFlight) -> SceneFrame {
    let flight = synth.flight();
    let s = flight.sample(0.0);
    let focus = booster_focus(&s);
    let view = camera_view(Orbit::FOLLOW_DEFAULT.eye(focus), focus, W as f32 / H as f32);
    build_scene(&flight, &s, view, &SceneOptions::default())
}

fn draw(gpu: &Gpu, frame: &SceneFrame) -> Image {
    let mut r = SceneRenderer::new(gpu, COLOR_FORMAT);
    render_scene_image(gpu, &mut r, frame, W, H)
}

fn shot(gpu: &Gpu, synth: &SynthFlight) -> (Image, SceneFrame) {
    let frame = frame_of(synth);
    (draw(gpu, &frame), frame)
}

#[track_caller]
fn assert_px(img: &Image, x: u32, y: u32, pred: fn([u8; 4]) -> bool, what: &str) {
    let p = img.pixel(x, y);
    assert!(pred(p), "({x}, {y}) = {p:?}: expected {what}");
}

#[test]
fn booster_centered_far_from_origin() {
    let Some(gpu) = gpu() else { return };
    let (img, _) = shot(gpu, &still([1e6, 2e6, 5000.0], UP));
    assert_eq!((img.width, img.height), (W, H));
    for (x, y) in [(160, 120), (160, 80), (160, 160)] {
        assert_px(&img, x, y, is_booster, "booster");
    }
    for (x, y) in [(130, 120), (190, 120)] {
        assert_px(&img, x, y, |p| !is_booster(p), "not booster");
    }
    for (x, y) in [(2, 2), (317, 2)] {
        assert_px(&img, x, y, is_sky, "sky");
    }
}

#[test]
fn booster_follows_attitude() {
    let Some(gpu) = gpu() else { return };
    // Identity attitude: nose East, booster horizontal.
    let (img, _) = shot(gpu, &still([1e6, 2e6, 5000.0], [1.0, 0.0, 0.0, 0.0]));
    for (x, y) in [(120, 120), (200, 120)] {
        assert_px(&img, x, y, is_booster, "booster");
    }
    for (x, y) in [(160, 90), (160, 150)] {
        assert_px(&img, x, y, |p| !is_booster(p), "not booster");
    }
}

#[test]
fn camera_relative_no_jitter() {
    let Some(gpu) = gpu() else { return };
    let (far, _) = shot(gpu, &still([1e6, 2e6, 5000.0], UP));
    let (near, _) = shot(gpu, &still([0.0, 0.0, 5000.0], UP));
    let diff = far
        .rgba
        .iter()
        .zip(&near.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(diff <= 2, "max per-channel difference: {diff}");
}

#[test]
fn ground_and_pad_visible_near_pad() {
    let Some(gpu) = gpu() else { return };
    let (img, frame) = shot(gpu, &still([0.0, 0.0, 15.0], UP));
    let px = |p: DVec3| {
        let (x, y) = frame.view.to_pixel(p, W, H).expect("visible point");
        (x as u32, y as u32)
    };
    let (x, y) = px(DVec3::new(14.0, 14.0, 0.05));
    assert_px(&img, x, y, is_pad, "pad");
    let (x, y) = px(DVec3::new(25.0, 80.0, 0.0));
    assert_px(&img, x, y, is_ground, "ground");
    let flight = still([0.0, 0.0, 15.0], UP).flight();
    let (x, y) = px(booster_focus(&flight.sample(0.0)));
    assert_px(&img, x, y, is_booster, "booster");
}

#[test]
fn many_draws_use_dynamic_offsets() {
    let Some(gpu) = gpu() else { return };
    let base = frame_of(&still([0.0, 0.0, 1000.0], UP));
    let booster = *base
        .draws
        .iter()
        .find(|d| d.mesh == MeshKind::Booster)
        .expect("booster");
    let mut many = base.clone();
    let mut k = 1.0;
    while many.draws.len() < MAX_DRAWS {
        let mut d = booster;
        d.model = Mat4::from_translation(Vec3::new(8.0 * k, 0.0, 0.0)) * booster.model;
        many.draws.push(d);
        k += 1.0;
    }
    assert_eq!(many.draws.len(), MAX_DRAWS);

    let one = draw(gpu, &base);
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let img = draw(gpu, &many);
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");

    let all = |i: &Image| count(i, 0, 0, W, H, is_booster);
    assert!(
        all(&img) > all(&one),
        "booster pixels: {} with {MAX_DRAWS} draws, {} with the base scene",
        all(&img),
        all(&one)
    );
}

#[test]
fn orbit_view_shows_whole_descent() {
    let Some(gpu) = gpu() else { return };
    // At ~1.6 km the booster is ~2.7 px wide at this size.
    let (w, h) = (1280, 960);
    let flight = SynthFlight::descent(101).flight();
    let mut cam = Camera::for_flight(&flight);
    cam.mode = CameraMode::Orbit;
    let s = flight.sample(5.0);
    let view = cam.view(&s, w as f32 / h as f32);
    // No overlays: from Task 6 the thrust arrow would cover the booster.
    let opts = SceneOptions {
        trajectory: false,
        estimate: false,
        vectors: false,
    };
    let frame = build_scene(&flight, &s, view, &opts);
    let mut r = SceneRenderer::new(gpu, COLOR_FORMAT);
    let img = render_scene_image(gpu, &mut r, &frame, w, h);
    let around = |p: DVec3, half: u32, pred: fn([u8; 4]) -> bool| {
        let (x, y) = view.to_pixel(p, w, h).expect("visible point");
        let (x, y) = (x as u32, y as u32);
        count(
            &img,
            x.saturating_sub(half),
            y.saturating_sub(half),
            x + half + 1,
            y + half + 1,
            pred,
        )
    };
    let booster = around(booster_focus(&s), 2, is_booster);
    assert!(booster >= 3, "booster pixels in the 5x5 window: {booster}");
    let pad = around(DVec3::new(0.0, 0.0, 0.05), 3, is_pad);
    assert!(pad >= 1, "pad pixels in the 7x7 window: {pad}");
}
