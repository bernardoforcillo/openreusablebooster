//! Headless scene render: pixel checks with tolerant colour classifiers
//! (Decision 9).

mod common;

use common::{
    UP, count, gpu, is_booster, is_est_traj, is_grid, is_ground, is_marker, is_pad, is_plume,
    is_sky, is_thrust, is_true_traj, is_velocity, still,
};
use glam::{DVec3, Mat4, Vec3};
use viewer::camera::{Camera, CameraMode, Orbit, booster_focus, camera_view};
use viewer::gpu::{COLOR_FORMAT, Gpu};
use viewer::offscreen::{Image, render_scene_image};
use viewer::render::{MAX_DRAWS, SceneRenderer};
use viewer::scene::{GRID_HALF_M, MeshKind, SceneFrame, SceneOptions, build_scene, nozzle_world};
use viewer::synth::{Col, SynthFlight};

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
    // The ground is curved (`mesh::ground_drop_m`): 2236 km from the pad it
    // has dropped out of view, so only the booster and the sky can match.
    // Every pixel that is booster in either image must be the same in both.
    let mut booster = 0;
    let mut diff = 0;
    for y in 0..H {
        for x in 0..W {
            let (a, b) = (far.pixel(x, y), near.pixel(x, y));
            if is_booster(a) || is_booster(b) {
                booster += 1;
                diff = (0..4).map(|k| a[k].abs_diff(b[k])).fold(diff, u8::max);
            }
        }
    }
    assert!(booster >= 300, "booster pixels: {booster}");
    assert!(
        diff <= 2,
        "max per-channel difference on the booster: {diff}"
    );
    for (x, y) in [(2, 2), (317, 2), (160, 20)] {
        assert_eq!(far.pixel(x, y), near.pixel(x, y), "sky at ({x}, {y})");
    }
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
    // The grid, drawn without depth test, stays behind the booster: none
    // of it shows through the lower body, which stands in front of the
    // ground and the grid.
    let (_, y_low) = px(DVec3::new(0.0, 0.0, 2.0));
    let (_, y_cg) = px(DVec3::new(0.0, 0.0, 15.0));
    let n_grid = count(&img, x - 3, y_cg, x + 4, y_low, is_grid);
    let n_grid_beside = count(&img, 0, y_cg, W, y_low, is_grid);
    assert!(n_grid_beside > 0, "grid visible beside the booster");
    assert_eq!(n_grid, 0, "grid pixels over the booster body");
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

/// Descent at t = 5 s seen by the manual follow camera at its default
/// (120 m from the south, 10° up; 320x240). The automatic chase would look
/// straight down this vertical descent, along the plume and the arrows.
fn descent_shot(gpu: &Gpu, synth: &SynthFlight, opts: &SceneOptions) -> (Image, SceneFrame) {
    let flight = synth.flight();
    let s = flight.sample(5.0);
    let mut cam = Camera::for_flight(&flight);
    assert_eq!(cam.mode, CameraMode::Follow);
    cam.follow_auto = false;
    let view = cam.view(&s, W as f32 / H as f32);
    let frame = build_scene(&flight, &s, view, opts);
    (draw(gpu, &frame), frame)
}

fn whole(img: &Image, pred: fn([u8; 4]) -> bool) -> usize {
    count(img, 0, 0, img.width, img.height, pred)
}

#[test]
fn plume_visible_when_engine_on() {
    let Some(gpu) = gpu() else { return };
    let mut synth = SynthFlight::descent(101);
    synth.engine(true, 1.0, 6e5);
    let (img, frame) = descent_shot(gpu, &synth, &SceneOptions::default());
    let s = synth.flight().sample(5.0);
    let below = nozzle_world(&s) - DVec3::new(0.0, 0.0, 12.0);
    let (x, y) = frame.view.to_pixel(below, W, H).expect("visible point");
    let (x, y) = (x as u32, y as u32);
    let n = count(&img, x - 10, y - 10, x + 11, y + 11, is_plume);
    println!("plume pixels in the 21x21 window: {n}");
    assert!(n >= 20, "plume pixels in the 21x21 window: {n}");

    synth.engine(false, 0.0, 0.0);
    let (img, _) = descent_shot(gpu, &synth, &SceneOptions::default());
    assert_eq!(whole(&img, is_plume), 0);
}

#[test]
fn no_plume_when_thrust_zero() {
    let Some(gpu) = gpu() else { return };
    // Engine on with propellant exhausted (Review Focus 5).
    let mut synth = SynthFlight::descent(101);
    synth.engine(true, 1.0, 0.0);
    let (img, _) = descent_shot(gpu, &synth, &SceneOptions::default());
    assert_eq!(whole(&img, is_plume), 0);
    assert_eq!(whole(&img, is_thrust), 0);
}

#[test]
fn trajectories_drawn() {
    let Some(gpu) = gpu() else { return };
    let mut synth = SynthFlight::descent(101);
    let (img, _) = descent_shot(gpu, &synth, &SceneOptions::default());
    let est = whole(&img, is_est_traj);
    let truth = whole(&img, is_true_traj);
    println!("estimated trajectory pixels: {est}, true trajectory pixels: {truth}");
    assert!(est >= 100, "estimated trajectory pixels: {est}");
    assert!(truth >= 40, "true trajectory pixels: {truth}");

    synth.set("est_valid", Col::Bool(vec![false; 101]));
    let (img, _) = descent_shot(gpu, &synth, &SceneOptions::default());
    assert_eq!(whole(&img, is_est_traj), 0);
}

#[test]
fn vectors_drawn_over_booster() {
    let Some(gpu) = gpu() else { return };
    let synth = SynthFlight::descent(101);
    let (img, _) = descent_shot(gpu, &synth, &SceneOptions::default());
    let vel = whole(&img, is_velocity);
    let thrust = whole(&img, is_thrust);
    println!("velocity arrow pixels: {vel}, thrust arrow pixels: {thrust}");
    assert!(vel >= 10, "velocity arrow pixels: {vel}");
    assert!(thrust >= 20, "thrust arrow pixels: {thrust}");

    let opts = SceneOptions {
        vectors: false,
        ..SceneOptions::default()
    };
    let (img, _) = descent_shot(gpu, &synth, &opts);
    assert_eq!(whole(&img, is_velocity), 0);
    assert_eq!(whole(&img, is_thrust), 0);
}

/// Vertical descent from `top_m` to the ground in 10 s (101 rows).
fn tall_descent(top_m: f64) -> SynthFlight {
    let mut synth = SynthFlight::descent(101);
    let u: Vec<f64> = (0..101)
        .map(|i| top_m * (1.0 - f64::from(i) / 100.0))
        .collect();
    synth.set("pos_u", Col::F64(u.clone()));
    synth.set("altitude", Col::F64(u.clone()));
    synth.set("est_pos_u", Col::F64(u));
    synth
}

/// Fraction of the grid line `y = north_m` (|x| <= 950 m) drawn in the
/// grid colour, seen by the fitted orbit camera at 1280x960 with no
/// overlays. Each sample looks at the projected pixel and its vertical
/// neighbours.
fn grid_row_coverage(gpu: &Gpu, synth: &SynthFlight, north_m: f64) -> (f64, f64) {
    let (w, h) = (1280, 960);
    let flight = synth.flight();
    let mut cam = Camera::for_flight(&flight);
    cam.mode = CameraMode::Orbit;
    let s = flight.sample(5.0);
    let view = cam.view(&s, w as f32 / h as f32);
    let opts = SceneOptions {
        trajectory: false,
        estimate: false,
        vectors: false,
    };
    let frame = build_scene(&flight, &s, view, &opts);
    let mut r = SceneRenderer::new(gpu, COLOR_FORMAT);
    let img = render_scene_image(gpu, &mut r, &frame, w, h);
    let n = 400;
    let mut hit = 0;
    let mut px_seen = std::collections::BTreeSet::new();
    for k in 0..=n {
        let x_m = -950.0 + 1900.0 * f64::from(k) / f64::from(n);
        let Some((x, y)) = view.to_pixel(DVec3::new(x_m, north_m, 0.1), w, h) else {
            continue;
        };
        if !(2.0..w as f32 - 2.0).contains(&x) || !(2.0..h as f32 - 2.0).contains(&y) {
            continue;
        }
        let (x, y) = (x as u32, y as u32);
        if !px_seen.insert(x) {
            continue;
        }
        if (y.saturating_sub(1)..=y + 1).any(|yy| is_grid(img.pixel(x, yy))) {
            hit += 1;
        }
    }
    assert!(
        px_seen.len() >= 50,
        "only {} columns of the row in frame",
        px_seen.len()
    );
    (f64::from(hit) / px_seen.len() as f64, cam.orbit.distance_m)
}

#[test]
fn grid_lines_continuous_in_orbit_view() {
    let Some(gpu) = gpu() else { return };
    const _: () = assert!(GRID_HALF_M >= 950.0);
    for (synth, what) in [
        (SynthFlight::descent(101), "descent(101)"),
        (tall_descent(5000.0), "5 km descent"),
    ] {
        for north in [0.0, 300.0, 600.0] {
            let (frac, dist) = grid_row_coverage(gpu, &synth, north);
            println!("{what}: orbit at {dist:.0} m, row y = {north}: {frac:.3} of the line drawn");
            assert!(
                frac >= 0.95,
                "{what}, orbit at {dist:.0} m: grid row y = {north} only {frac:.3} continuous"
            );
        }
    }
}

#[test]
fn booster_marked_at_orbit_fit_distance() {
    let Some(gpu) = gpu() else { return };
    // 5 km descent seen by the fitted orbit camera (~7.8 km away) with all
    // the overlays on, as in the window: the booster alone is ~0.4 x 4 px,
    // the marker around it ~19 px across at 960 px of height.
    let (w, h) = (1280, 960);
    let flight = tall_descent(5000.0).flight();
    let mut cam = Camera::for_flight(&flight);
    cam.mode = CameraMode::Orbit;
    assert!(cam.orbit.distance_m > 7000.0, "{}", cam.orbit.distance_m);
    for t in [2.0, 5.0, 9.0] {
        let s = flight.sample(t);
        let view = cam.view(&s, w as f32 / h as f32);
        let frame = build_scene(&flight, &s, view, &SceneOptions::default());
        let mut r = SceneRenderer::new(gpu, COLOR_FORMAT);
        let img = render_scene_image(gpu, &mut r, &frame, w, h);
        let (x, y) = view.to_pixel(booster_focus(&s), w, h).expect("visible");
        let (x, y) = (x as u32, y as u32);
        let near = count(&img, x - 15, y - 15, x + 16, y + 16, is_marker);
        let all = whole(&img, is_marker);
        println!("t = {t}: marker pixels {near} near the booster, {all} in the image");
        assert!(
            near >= 40,
            "t = {t}: marker pixels near the booster: {near}"
        );
        assert_eq!(near, all, "t = {t}: marker pixels away from the booster");
        // Centred: as many marker pixels left and right of the booster.
        let left = count(&img, x - 15, y - 15, x, y + 16, is_marker);
        let right = count(&img, x + 1, y - 15, x + 16, y + 16, is_marker);
        assert!(
            left.abs_diff(right) <= 4,
            "t = {t}: left {left}, right {right}"
        );
        // The marker is hollow: it does not hide the booster centre.
        assert!(
            !is_marker(img.pixel(x, y)),
            "t = {t}: marker over the centre"
        );
    }
    // The follow camera (120 m) shows the booster itself: no marker.
    cam.mode = CameraMode::Follow;
    let s = flight.sample(5.0);
    let view = cam.view(&s, w as f32 / h as f32);
    let frame = build_scene(&flight, &s, view, &SceneOptions::default());
    let mut r = SceneRenderer::new(gpu, COLOR_FORMAT);
    let img = render_scene_image(gpu, &mut r, &frame, w, h);
    assert_eq!(whole(&img, is_marker), 0);
}

/// Synthetic v6 return arc: ballistic coast at 60 km, aero descent at
/// 10 km with the fins open, touchdown on the pad (rows at t = 0, 100, 200).
fn rtls_arc() -> SynthFlight {
    let mut s = SynthFlight::descent(3);
    for k in ["est_valid", "est_pos_e", "est_pos_n", "est_pos_u"] {
        s.remove(k);
    }
    let f = |v: [f64; 3]| Col::F64(v.to_vec());
    s.version(Some("6"))
        .attitude(UP)
        .engine(false, 0.0, 0.0)
        .set("t", f([0.0, 100.0, 200.0]))
        .set("pos_e", f([60_000.0, 15_000.0, 0.0]))
        .set("pos_n", f([0.0, 2_000.0, 0.0]))
        .set("pos_u", f([60_000.0, 10_000.0, 14.5]))
        .set("altitude", f([60_000.0, 10_000.0, 14.5]))
        .set("vel_e", f([-1_200.0, -150.0, 0.0]))
        .set("vel_n", f([0.0, -20.0, 0.0]))
        .set("vel_u", f([300.0, -250.0, 0.0]))
        .set("mode", Col::U32(vec![8, 10, 3]))
        .set("rcs_cmd", Col::U32(vec![0b1100_0011, 0, 0]))
        .set("fins_deploy_cmd", Col::Bool(vec![false, true, true]))
        .set("fins_deploy_pos", f([0.0, 1.0, 1.0]))
        .set("q_dyn", f([10.0, 2.5e4, 0.0]))
        .set("aoa_deg", f([170.0, 178.0, 0.0]))
        .set("heat_proxy", f([1.0e3, 8.0e4, 0.0]));
    for k in 1..=4 {
        s.set(&format!("fin_act_{k}"), f([0.0, 0.2, 0.0]));
    }
    s
}

#[test]
fn offscreen_renders_rtls_arc_without_panic() {
    let flight = rtls_arc().flight();
    assert_eq!(flight.schema_version, Some(6));
    let cam = Camera::for_flight(&flight);
    assert!(cam.follow_auto);
    let frames: Vec<(f64, SceneFrame)> = [0.0, 100.0, 200.0]
        .into_iter()
        .map(|t| {
            let s = flight.sample(t);
            let view = cam.view(&s, W as f32 / H as f32);
            (t, build_scene(&flight, &s, view, &SceneOptions::default()))
        })
        .collect();
    let kinds =
        |frame: &SceneFrame, kind: MeshKind| frame.draws.iter().filter(|d| d.mesh == kind).count();
    // 60 km: fins stowed, four RCS puffs; 10 km: fins open, no puffs.
    assert_eq!(kinds(&frames[0].1, MeshKind::GridFin), 4);
    assert_eq!(kinds(&frames[0].1, MeshKind::RcsPuff), 4);
    assert_eq!(kinds(&frames[1].1, MeshKind::GridFin), 4);
    assert_eq!(kinds(&frames[1].1, MeshKind::RcsPuff), 0);
    for (_, frame) in &frames {
        assert!(frame.draws.iter().all(|d| d.model.is_finite()));
        assert!(frame.draws.len() <= MAX_DRAWS);
    }
    // The eye: 3 * speed behind the velocity and 0.3 of that up (3711 m at
    // 60 km, 877 m at 10 km); the fixed 120 m chase once landed.
    let speed_10km = DVec3::new(150.0, 20.0, 250.0).length();
    for (i, d) in [(0, 3.0 * 1_200f64.hypot(300.0)), (1, 3.0 * speed_10km)] {
        let s = flight.sample(frames[i].0);
        let offset = frames[i].1.view.eye - booster_focus(&s);
        let v_hat = s.vel.normalize();
        let want = -v_hat * d + DVec3::Z * 0.3 * d;
        assert!((offset - want).length() < 0.2, "{i}: {offset} vs {want}");
        assert!(offset.dot(s.vel) < 0.0, "{i}: in front of the booster");
    }
    let s = flight.sample(200.0);
    let landed = frames[2].1.view.eye - booster_focus(&s);
    assert!((landed - Orbit::FOLLOW_DEFAULT.eye(DVec3::ZERO)).length() < 1e-6);

    let Some(gpu) = gpu() else { return };
    for (t, frame) in &frames {
        let img = draw(gpu, frame);
        assert_eq!((img.width, img.height), (W, H));
        let (cx, cy) = (W / 2, H / 2);
        let near_centre = count(&img, cx - 10, cy - 10, cx + 11, cy + 11, |p| {
            is_booster(p) || is_marker(p)
        });
        println!("t = {t}: booster or marker pixels near the centre: {near_centre}");
        assert!(near_centre >= 3, "t = {t}: {near_centre}");
    }
}
