//! Environment models: US76 atmosphere, J2 gravity and the rotating-frame
//! terms in pad ENU, CPU f64 values and GPU f32 parity (Task 4).

mod common;

use common::{f2u, max_rel, u2f};
use nalgebra::Vector3;
use orb_lab_gpu::cpu::env;
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::gpu::probe::ProbeRunner;
use sim_models::env::PointMassJ2;
use sim_models::env::earth::{OMEGA_EARTH, RE};

fn pad() -> PadFrame {
    let cfg = common::booster();
    PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg)
}

/// Offsets `{0, ±1e4, ±1e5}²` at altitudes `{0, 1e3, 1e4, 1e5}` (p_u).
fn positions() -> Vec<Vector3<f64>> {
    let offs = [0.0, 1e4, -1e4, 1e5, -1e5];
    let mut v = Vec::new();
    for &e in &offs {
        for &n in &offs {
            for &u in &[0.0, 1e3, 1e4, 1e5] {
                v.push(Vector3::new(e, n, u));
            }
        }
    }
    v
}

fn vec3_at(o: &[f32], i: usize) -> Vector3<f64> {
    Vector3::new(f64::from(o[i]), f64::from(o[i + 1]), f64::from(o[i + 2]))
}

#[test]
fn cpu_frame_accel_values() {
    let f = pad();
    assert_eq!(f.lat_rad, 28.5f64.to_radians());
    let a = env::frame_accel(&f, &Vector3::zeros(), &Vector3::zeros());
    let want = OMEGA_EARTH * OMEGA_EARTH * RE * f.lat_rad.cos();
    let rel = max_rel(a.norm(), want, 1e-30);
    assert!(
        rel <= 1e-12,
        "|centrifugal| {} want {want} rel {rel}",
        a.norm()
    );
    let dot = a.dot(&f.spin_axis_enu).abs();
    assert!(dot <= 1e-15, "centrifugal . spin axis {dot}");
    println!("centrifugal at the pad: {a:?} (rel {rel:.3e}, dot {dot:.3e})");
}

#[test]
fn coriolis_deflects_falling_body_east() {
    let f = pad();
    let z = Vector3::zeros();
    let d =
        env::frame_accel(&f, &z, &Vector3::new(0.0, 0.0, -300.0)) - env::frame_accel(&f, &z, &z);
    let want = Vector3::new(2.0 * OMEGA_EARTH * 300.0 * f.lat_rad.cos(), 0.0, 0.0);
    let err = (d - want).norm();
    assert!(err <= 1e-12, "coriolis {d:?} want {want:?} err {err}");
    // 2·Ω·300·cos(28.5°) = 0.0384506 m/s² (the plan rounds it to 0.038452).
    assert!((d.x - 0.0384506).abs() <= 1e-7, "east {}", d.x);
    println!("coriolis on a 300 m/s fall: {d:?}");
}

#[test]
fn cpu_gravity_enu_sanity() {
    let f = pad();
    let g = PointMassJ2::EARTH;
    let g0 = g.mu / (g.re * g.re);
    let lat = f.lat_rad;
    let a = env::gravity_enu(&f, &Vector3::zeros());
    assert!(a.x.abs() <= 1e-12, "g_e {}", a.x);
    let gu = -g0 * (1.0 + 1.5 * g.j2 * (1.0 - 3.0 * lat.sin().powi(2)));
    let gn = -g0 * 1.5 * g.j2 * (2.0 * lat).sin();
    assert!((a.z - gu).abs() <= 1e-9, "g_u {} want {gu}", a.z);
    assert!((a.y - gn).abs() <= 1e-9, "g_n {} want {gn}", a.y);
    assert!(a.y.abs() < 0.02, "g_n {}", a.y);
    assert!((a.z + 9.80333).abs() <= 1e-5, "g_u {}", a.z);
    assert!((a.y + 0.01334).abs() <= 1e-5, "g_n {}", a.y);
    println!("gravity at the pad: {a:?}");
}

#[test]
fn gpu_atmosphere_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let alts: Vec<f32> = (-100..=90000).step_by(250).map(|h| h as f32).collect();
    let n = alts.len() as u32;

    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let out = u2f(&p.run(&ctx, "probe_atmosphere", &f2u(&alts), n, 4).unwrap());
    let mut worst = [0.0f64; 4];
    for (h, o) in alts.iter().zip(out.chunks(4)) {
        let s = env::atmosphere(true, f64::from(*h));
        let want = [s.density, s.pressure, s.temperature, s.speed_of_sound];
        let tol = [1e-4, 1e-4, 1e-6, 1e-5];
        for k in 0..4 {
            let r = max_rel(f64::from(o[k]), want[k], 1e-30);
            worst[k] = worst[k].max(r);
            assert!(
                r <= tol[k],
                "alt {h}: output {k} got {} want {} rel {r}",
                o[k],
                want[k]
            );
        }
    }
    println!(
        "GPU atmosphere: worst rel rho {:.3e}, p {:.3e}, T {:.3e}, a {:.3e}",
        worst[0], worst[1], worst[2], worst[3]
    );

    let mut cfg = common::booster();
    cfg.atmosphere = false;
    let p = ProbeRunner::new(&ctx, &cfg).unwrap();
    let out = u2f(&p.run(&ctx, "probe_atmosphere", &f2u(&alts), n, 4).unwrap());
    for (h, o) in alts.iter().zip(out.chunks(4)) {
        assert!(o.iter().all(|&x| x == 0.0), "alt {h}: vacuum gave {o:?}");
        let s = env::atmosphere(false, f64::from(*h));
        assert_eq!(
            [s.density, s.pressure, s.temperature, s.speed_of_sound],
            [0.0; 4]
        );
    }
}

#[test]
fn gpu_gravity_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let f = pad();
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let pts = positions();
    let input: Vec<f32> = pts
        .iter()
        .flat_map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let out = u2f(&p
        .run(&ctx, "probe_gravity", &f2u(&input), pts.len() as u32, 3)
        .unwrap());
    let mut worst = 0.0f64;
    for (i, pt) in pts.iter().enumerate() {
        let got = vec3_at(&out, 3 * i);
        let want = env::gravity_enu(&f, pt);
        let d = (got - want).norm();
        worst = worst.max(d);
        assert!(d <= 1e-5, "p {pt:?}: got {got:?} want {want:?} |dg| {d}");
    }
    println!("GPU gravity: worst |dg| {worst:.3e} m/s^2");
}

#[test]
fn gpu_frame_accel_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let f = pad();
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let vels = [
        Vector3::zeros(),
        Vector3::new(100.0, -50.0, -300.0),
        Vector3::new(700.0, 0.0, 0.0),
    ];
    let mut cases = Vec::new();
    for pt in positions() {
        for v in &vels {
            cases.push((pt, *v));
        }
    }
    let input: Vec<f32> = cases
        .iter()
        .flat_map(|(p, v)| {
            [
                p.x as f32, p.y as f32, p.z as f32, v.x as f32, v.y as f32, v.z as f32,
            ]
        })
        .collect();
    let out = u2f(&p
        .run(
            &ctx,
            "probe_frame_accel",
            &f2u(&input),
            cases.len() as u32,
            3,
        )
        .unwrap());
    let mut worst = 0.0f64;
    for (i, (pt, v)) in cases.iter().enumerate() {
        let got = vec3_at(&out, 3 * i);
        let want = env::frame_accel(&f, pt, v);
        let d = (got - want).norm();
        worst = worst.max(d);
        assert!(
            d <= 1e-6,
            "p {pt:?} v {v:?}: got {got:?} want {want:?} |da| {d}"
        );
    }
    println!("GPU frame accel: worst |da| {worst:.3e} m/s^2");
}
