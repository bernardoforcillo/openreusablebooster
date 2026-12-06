//! Helpers shared by the integration tests: a shared GPU with the skip rule,
//! stationary flights and colour classifiers derived from `palette.rs`.

#![allow(dead_code)]

use std::sync::OnceLock;
use viewer::gpu::Gpu;
use viewer::offscreen::Image;
use viewer::synth::{Col, SynthFlight};

/// Nose-up attitude (body +x axis along ENU +z).
pub const UP: [f64; 4] = [0.5, -0.5, -0.5, -0.5];

/// GPU shared by the test binary. Without an adapter it prints `SKIP: ...`
/// and returns `None` (the test then passes); with `VIEWER_REQUIRE_GPU=1` it
/// fails instead.
pub fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
    let r = GPU.get_or_init(|| match Gpu::headless() {
        Ok(g) => {
            println!("GPU: {} ({:?})", g.adapter_name, g.backend);
            Ok(g)
        }
        Err(e) => Err(e.to_string()),
    });
    match r {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("VIEWER_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                panic!("VIEWER_REQUIRE_GPU=1 but no GPU adapter: {e}");
            }
            println!("SKIP: no GPU adapter ({e})");
            None
        }
    }
}

/// Pixels in the rectangle `[x0, x1) × [y0, y1)` that satisfy `pred`.
pub fn count(img: &Image, x0: u32, y0: u32, x1: u32, y1: u32, pred: fn([u8; 4]) -> bool) -> usize {
    let mut n = 0;
    for y in y0..y1.min(img.height) {
        for x in x0..x1.min(img.width) {
            if pred(img.pixel(x, y)) {
                n += 1;
            }
        }
    }
    n
}

/// Stationary booster at `pos` with attitude `q`, engine off, no estimate.
pub fn still(pos: [f64; 3], q: [f64; 4]) -> SynthFlight {
    let mut s = SynthFlight::descent(2);
    s.place(pos).attitude(q).engine(false, 0.0, 0.0);
    for k in ["vel_e", "vel_n", "vel_u"] {
        s.set(k, Col::F64(vec![0.0; 2]));
    }
    for k in ["est_valid", "est_pos_e", "est_pos_n", "est_pos_u"] {
        s.remove(k);
    }
    s
}

fn min_max(p: [u8; 4]) -> (u8, u8) {
    let c = [p[0], p[1], p[2]];
    (*c.iter().min().unwrap(), *c.iter().max().unwrap())
}

/// Booster body (white, lit or shaded).
pub fn is_booster(p: [u8; 4]) -> bool {
    let (lo, hi) = min_max(p);
    lo >= 140 && hi - lo <= 40
}

/// Sky: sRGB ≈ (89, 137, 196).
pub fn is_sky(p: [u8; 4]) -> bool {
    let sky = [89i32, 137, 196];
    (0..3).all(|i| (i32::from(p[i]) - sky[i]).abs() <= 12)
}

/// Ground: dark, more red than blue.
pub fn is_ground(p: [u8; 4]) -> bool {
    let (_, hi) = min_max(p);
    hi <= 100 && p[2] < p[0]
}

/// Pad: mid grey.
pub fn is_pad(p: [u8; 4]) -> bool {
    let (lo, hi) = min_max(p);
    (0..3).all(|i| (105..=145).contains(&p[i])) && hi - lo <= 12
}

/// Engine plume: orange, sRGB ≈ (255, 179, 63).
pub fn is_plume(p: [u8; 4]) -> bool {
    p[0] >= 200 && (150..=210).contains(&p[1]) && p[2] <= 110
}

/// True trajectory: yellow, sRGB ≈ (255, 239, 89).
pub fn is_true_traj(p: [u8; 4]) -> bool {
    p[0] >= 220 && p[1] >= 220 && p[2] <= 130
}

/// Estimated trajectory and estimate marker: magenta, sRGB ≈ (243, 89, 243).
pub fn is_est_traj(p: [u8; 4]) -> bool {
    p[0] >= 200 && p[1] <= 130 && p[2] >= 200
}

/// Velocity arrow: cyan, sRGB ≈ (89, 243, 255).
pub fn is_velocity(p: [u8; 4]) -> bool {
    p[0] <= 130 && p[1] >= 200 && p[2] >= 220
}

/// Thrust arrow: red, sRGB ≈ (255, 108, 89).
pub fn is_thrust(p: [u8; 4]) -> bool {
    p[0] >= 220 && p[1] <= 140 && p[2] <= 120
}

/// egui dark-theme panel fill (grey ≈ 27): every channel in [20, 35] and
/// max − min ≤ 4.
pub fn is_panel(p: [u8; 4]) -> bool {
    let (lo, hi) = min_max(p);
    lo >= 20 && hi <= 35 && hi - lo <= 4
}

/// Ground grid line: unlit, sRGB ≈ (124, 135, 124), greener than red and
/// blue (the pad is a neutral grey, the ground much darker).
pub fn is_grid(p: [u8; 4]) -> bool {
    let (r, g, b) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
    (110..=150).contains(&g) && g - r >= 5 && g - b >= 5 && (r - b).abs() <= 10
}

/// Booster marker: bright green, sRGB ≈ (108, 255, 108).
pub fn is_marker(p: [u8; 4]) -> bool {
    p[1] >= 220 && p[0] <= 160 && p[2] <= 160
}
