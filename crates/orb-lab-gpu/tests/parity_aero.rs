//! Aerodynamics parity: Mach x AoA table lookup, aero loads with per-env
//! scaling and the gear aero increment, CPU twin vs `sim-core` and WGSL vs
//! the CPU twin (Task 5).

mod common;

use common::{f2u, u2f};
use nalgebra::Vector3;
use orb_lab_gpu::cpu::aero::{AeroInput, aero_loads_scaled};
use orb_lab_gpu::gpu::probe::ProbeRunner;
use sim_core::sim::{AeroLoads, aero_loads};
use sim_models::vehicle::{Aero, GearAero, LandingGear, TableAero};
use std::f64::consts::PI;

/// Small deterministic generator (splitmix64) for test inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn u(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.u()
    }

    /// Uniform direction on the unit sphere.
    fn dir(&mut self) -> Vector3<f64> {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, 2.0 * PI);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vector3::new(z, r * phi.cos(), r * phi.sin())
    }
}

fn table() -> TableAero {
    common::booster().vehicle.aero().expect("aero table")
}

fn gear() -> LandingGear {
    LandingGear::new(common::booster().vehicle.landing_gear.clone())
}

fn ref_area() -> f64 {
    common::booster().vehicle.geometry.ref_area
}

fn bits3(v: &Vector3<f64>) -> [u64; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

#[test]
fn scaled_aero_is_identity_at_unit_scale() {
    let (t, lg, s) = (table(), gear(), ref_area());
    let mut rng = Rng(0x5EED_0001);
    for g in [GearAero::NONE, lg.aero(0.7)] {
        for _ in 0..500 {
            let v = rng.dir() * 10f64.powf(rng.range(-4.0, 2.85));
            let inp = AeroInput {
                v_rel_b: v,
                density: rng.range(0.01, 1.3),
                speed_of_sound: rng.range(290.0, 340.0),
                cg_x: rng.range(13.0, 16.0),
                ca_scale: 1.0,
                cn_scale: 1.0,
            };
            let got = aero_loads_scaled(&t, s, &g, &inp);
            let want = aero_loads(&t, &g, &v, inp.density, inp.speed_of_sound, s, inp.cg_x);
            assert_eq!(bits3(&got.force_b), bits3(&want.force_b), "v {v:?}");
            assert_eq!(bits3(&got.torque_b), bits3(&want.torque_b), "v {v:?}");
            assert_eq!(got.mach.to_bits(), want.mach.to_bits());
            assert_eq!(got.aoa.to_bits(), want.aoa.to_bits());
        }
    }
}

#[test]
fn aero_zero_in_vacuum() {
    let (t, lg, s) = (table(), gear(), ref_area());
    for g in [GearAero::NONE, lg.aero(1.0)] {
        let inp = AeroInput {
            v_rel_b: Vector3::new(-300.0, 20.0, -10.0),
            density: 0.0,
            speed_of_sound: 300.0,
            cg_x: 15.0,
            ca_scale: 1.1,
            cn_scale: 0.9,
        };
        let l = aero_loads_scaled(&t, s, &g, &inp);
        assert_eq!(l.force_b, Vector3::zeros());
        assert_eq!(l.torque_b, Vector3::zeros());
    }
}

#[test]
fn gear_aero_increment_values() {
    let (t, lg, s) = (table(), gear(), ref_area());
    let at = |pos: f64| -> AeroLoads {
        let inp = AeroInput {
            v_rel_b: Vector3::new(-100.0, 0.0, 0.0),
            density: 1.2,
            speed_of_sound: 340.0,
            cg_x: 15.0,
            ca_scale: 1.0,
            cn_scale: 1.0,
        };
        aero_loads_scaled(&t, s, &lg.aero(pos), &inp)
    };
    let (l0, l1, lh) = (at(0.0), at(1.0), at(0.5));
    assert!((l0.aoa - PI).abs() < 1e-12, "aoa {}", l0.aoa);
    let q = 0.5 * 1.2 * 100.0 * 100.0;
    assert_eq!(q, 6000.0);
    let want = 6.0 * q;
    let df = l1.force_b - l0.force_b;
    println!("gear aero: dF {df:?} (want ({want}, 0, 0))");
    assert!(common::max_rel(df.x, want, 1.0) <= 1e-6, "dF {df:?}");
    assert_eq!((df.y, df.z), (0.0, 0.0));
    assert_eq!(l1.torque_b - l0.torque_b, Vector3::zeros());
    let dh = lh.force_b - l0.force_b;
    assert!(
        common::max_rel(dh.x, 0.5 * want, 1.0) <= 1e-6,
        "dF half {dh:?}"
    );
    assert_eq!((dh.y, dh.z), (0.0, 0.0));
}

#[test]
fn gpu_aero_coeffs_match_table() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let p = ProbeRunner::new(&ctx, &cfg).unwrap();
    let t = table();

    let mut machs: Vec<f64> = (0..=120).map(|k| f64::from(k) * 0.05).collect();
    machs.extend(cfg.vehicle.aero.mach.iter().copied());
    let mut aoas: Vec<f64> = (0..=180).map(|k| f64::from(k) * PI / 180.0).collect();
    aoas.extend(cfg.vehicle.aero.aoa_deg.iter().map(|d| d.to_radians()));

    // (mach, aoa) as f32, as the GPU sees them.
    let mut items: Vec<(f32, f32)> = Vec::new();
    for &m in &machs {
        for &a in &aoas {
            items.push((m as f32, a as f32));
        }
        items.push((m as f32, -0.1));
    }
    for &a in &aoas {
        items.push((f32::NAN, a as f32));
    }
    items.push((f32::NAN, -0.1));

    let input: Vec<f32> = items.iter().flat_map(|&(m, a)| [m, a]).collect();
    let out = u2f(&p
        .run(
            &ctx,
            "probe_aero_coeffs",
            &f2u(&input),
            items.len() as u32,
            3,
        )
        .unwrap());
    let (mut w_ca, mut w_cn, mut w_xcp) = (0.0f64, 0.0f64, 0.0f64);
    for (&(m, a), o) in items.iter().zip(out.chunks(3)) {
        let c = t.coeffs(f64::from(m), f64::from(a));
        let dca = (f64::from(o[0]) - c.ca).abs();
        let dcn = (f64::from(o[1]) - c.cn).abs();
        let dxcp = (f64::from(o[2]) - c.xcp).abs();
        assert!(
            dca <= 1e-5 && dcn <= 1e-5 && dxcp <= 1e-4,
            "mach {m} aoa {a}: GPU {o:?} CPU {c:?}"
        );
        w_ca = w_ca.max(dca);
        w_cn = w_cn.max(dcn);
        w_xcp = w_xcp.max(dxcp);
    }
    println!(
        "GPU aero coeffs ({} points): worst |dca| {w_ca:.3e}, |dcn| {w_cn:.3e}, |dxcp| {w_xcp:.3e} m",
        items.len()
    );
}

/// One `probe_aero_loads` case, in the f32 values the GPU sees.
struct LoadCase {
    v: [f32; 3],
    rho: f32,
    a: f32,
    cg_x: f32,
    ca_s: f32,
    cn_s: f32,
    gear_pos: f32,
}

#[test]
fn gpu_aero_loads_match_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let p = ProbeRunner::new(&ctx, &cfg).unwrap();
    let (t, lg, s) = (table(), gear(), ref_area());
    let mut rng = Rng(0x5EED_0005);
    let gears = [0.0f32, 0.37, 1.0];

    let mut cases = Vec::new();
    for i in 0..4200 {
        let speed = 10f64.powf(rng.range(-4.0, 700f64.log10()));
        let dir = if i < 4000 {
            rng.dir()
        } else {
            // Within 1e-4 rad of aoa = pi (engine-first), one exactly at pi.
            let d = if i == 4000 { 0.0 } else { rng.range(0.0, 1e-4) };
            let az = rng.range(0.0, 2.0 * PI);
            Vector3::new(-d.cos(), d.sin() * az.cos(), d.sin() * az.sin())
        };
        let v = dir * speed;
        let rho = if i % 50 == 7 {
            0.0
        } else {
            rng.range(0.0, 1.3)
        };
        cases.push(LoadCase {
            v: [v.x as f32, v.y as f32, v.z as f32],
            rho: rho as f32,
            a: rng.range(290.0, 340.0) as f32,
            cg_x: rng.range(13.0, 16.0) as f32,
            ca_s: rng.range(0.8, 1.2) as f32,
            cn_s: rng.range(0.8, 1.2) as f32,
            gear_pos: gears[i % 3],
        });
    }

    let input: Vec<f32> = cases
        .iter()
        .flat_map(|c| {
            [
                c.v[0], c.v[1], c.v[2], c.rho, c.a, c.cg_x, c.ca_s, c.cn_s, c.gear_pos,
            ]
        })
        .collect();
    let out = u2f(&p
        .run(
            &ctx,
            "probe_aero_loads",
            &f2u(&input),
            cases.len() as u32,
            7,
        )
        .unwrap());

    let (mut w_f, mut w_t, mut w_mach) = (0.0f64, 0.0f64, 0.0f64);
    for (c, o) in cases.iter().zip(out.chunks(7)) {
        let w = |x: f32| f64::from(x);
        let v = Vector3::new(w(c.v[0]), w(c.v[1]), w(c.v[2]));
        let inp = AeroInput {
            v_rel_b: v,
            density: w(c.rho),
            speed_of_sound: w(c.a),
            cg_x: w(c.cg_x),
            ca_scale: w(c.ca_s),
            cn_scale: w(c.cn_s),
        };
        let want = aero_loads_scaled(&t, s, &lg.aero(w(c.gear_pos)), &inp);
        let f = Vector3::new(w(o[0]), w(o[1]), w(o[2]));
        let tq = Vector3::new(w(o[3]), w(o[4]), w(o[5]));
        let qs = 0.5 * inp.density * v.norm_squared() * s;
        let df = (f - want.force_b).norm();
        let dt = (tq - want.torque_b).norm();
        let f_tol = 2e-4 * qs + 1e-3;
        let t_tol = 2e-4 * qs * 41.2 + 1e-2;
        assert!(
            df <= f_tol && dt <= t_tol,
            "v {v:?} rho {} gear {}: GPU F {f:?} T {tq:?}, CPU F {:?} T {:?}",
            c.rho,
            c.gear_pos,
            want.force_b,
            want.torque_b
        );
        w_f = w_f.max(df / f_tol);
        w_t = w_t.max(dt / t_tol);
        w_mach = w_mach.max((w(o[6]) - want.mach).abs());
    }
    println!(
        "GPU aero loads ({} cases): worst |dF|/tol {w_f:.3e}, |dT|/tol {w_t:.3e}, |dmach| {w_mach:.3e}",
        cases.len()
    );
    assert!(w_mach <= 1e-5, "mach {w_mach}");
}
