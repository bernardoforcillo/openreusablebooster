//! GPU foundation: tables, pad frame, device selection, WGSL Philox and
//! compensated accumulation (Task 3).

mod common;

use common::{f2u, u2f};
use nalgebra::{Rotation3, UnitQuaternion, Vector3};
use orb_lab_gpu::BatchError;
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::gpu::context::{ContextRequest, GpuContext};
use orb_lab_gpu::gpu::probe::ProbeRunner;
use orb_lab_gpu::rng;
use orb_lab_gpu::tables::*;
use orb_lab_gpu::{InitialCondition, layout};
use sim_core::Simulation;
use sim_core::contact::{CONTACT_SUBSTEP_GATE_M, contact_substeps, friction_roll_lambda_max};
use sim_models::env::earth::{OMEGA_EARTH, RE};
use sim_models::vehicle::structural_probes;

#[test]
fn pack_tables_header_and_atmosphere() {
    let cfg = common::booster();
    let (tab, t) = pack_tables(&cfg).unwrap();
    assert_eq!(tab.len(), t.len as usize);
    assert_eq!(tab[TAB_REF_AREA], 10.52f32);
    assert_eq!(tab[TAB_DRY_INERTIA + 1], 3.0e6f32);
    assert_eq!(tab[TAB_GIMBAL_MAX_ANGLE], 5f64.to_radians() as f32);

    // US76 layer 1 (11 km geopotential).
    let l1 = TAB_ATMO + 4;
    assert_eq!(tab[l1], 11000.0);
    assert!(
        (tab[l1 + 1] - 216.65).abs() <= 1e-3,
        "T_base {}",
        tab[l1 + 1]
    );
    assert_eq!(tab[l1 + 2], 0.0);
    assert!(
        (tab[l1 + 3] - 22632.06).abs() <= 0.5,
        "p_base {}",
        tab[l1 + 3]
    );

    assert_eq!(t.n_mach, 12);
    assert_eq!(t.n_aoa, 13);
    assert_eq!(t.mach_off as usize, TAB_AERO);
    assert!((tab[t.aoa_off as usize + 12] - std::f32::consts::PI).abs() <= 1e-6);

    // Gear.
    assert_eq!(tab[TAB_GEAR_LEG_MAX], 3.4e5f32);
    assert_eq!(tab[TAB_GEAR_HINGE_X], 3.0);
    assert_eq!(tab[TAB_GEAR_FOOT_X], -0.5);
    assert_eq!(tab[TAB_GEAR_LEG_LEN], 3.5f64.hypot(7.17) as f32);
    assert_eq!(tab[TAB_GEAR_CONTACT_MAX_TICKS], 100.0);
    assert_eq!(tab[TAB_CONTACT_NSUB], 18.0);
    assert_eq!(tab[TAB_CONTACT_GATE_M], 1.0);
    let g = &cfg.vehicle.landing_gear;
    let n_sub = contact_substeps(
        cfg.dt(),
        friction_roll_lambda_max(g, cfg.vehicle.mass.dry_inertia[0]),
    );
    assert_eq!(tab[TAB_CONTACT_NSUB], n_sub as f32);
    assert_eq!(tab[TAB_CONTACT_GATE_M], CONTACT_SUBSTEP_GATE_M as f32);
    assert_eq!(tab[TAB_OPAQUE_ZERO].to_bits(), 0);

    // Earth rate in pad ENU.
    let lat = cfg.pad_lat_deg.to_radians();
    assert_eq!(tab[TAB_OMEGA_ENU], 0.0);
    assert_eq!(tab[TAB_OMEGA_ENU + 1], (OMEGA_EARTH * lat.cos()) as f32);
    assert_eq!(tab[TAB_OMEGA_ENU + 2], (OMEGA_EARTH * lat.sin()) as f32);

    // Structural probes.
    let probes = structural_probes(&cfg.vehicle.geometry, g.probe_spacing_m);
    assert_eq!(t.n_probes, 41);
    assert_eq!(probes.len(), 41);
    for (i, p) in probes.iter().enumerate() {
        let o = t.probe_off as usize + 3 * i;
        assert_eq!(
            [tab[o], tab[o + 1], tab[o + 2]],
            [p.x as f32, p.y as f32, p.z as f32],
            "probe {i}"
        );
    }
    assert_eq!(t.probe_off + 3 * t.n_probes, t.len);

    let consts = t.wgsl_consts();
    for needle in [
        "const TAB_REF_AREA: u32 = 7u;",
        "const TAB_AERO: u32 = 92u;",
        "const AERO_N_MACH: u32 = 12u;",
        "const AERO_N_AOA: u32 = 13u;",
        "const N_PROBES: u32 = 41u;",
    ] {
        assert!(consts.contains(needle), "missing {needle}");
    }
}

fn frame_grid() -> Vec<Vector3<f64>> {
    let h = [0.0, 1e3, -1e3, 1e5, -1e5];
    let mut v = Vec::new();
    for &e in &h {
        for &n in &h {
            for &u in &[-10.0, 0.0, 1e3, 1e5] {
                v.push(Vector3::new(e, n, u));
            }
        }
    }
    v
}

#[test]
fn alt_sphere_matches_naive_f64() {
    let f = PadFrame::new(28.5, -80.6);
    let mut worst = 0.0f64;
    for p in frame_grid() {
        let naive = (p + Vector3::new(0.0, 0.0, RE)).norm() - RE;
        let d = (f.alt_sphere(&p) - naive).abs();
        worst = worst.max(d);
        assert!(d <= 1e-6, "p {p:?}: {d}");
    }
    println!("alt_sphere f64 vs naive: worst {worst:.3e} m");
}

#[test]
fn initial_state_matches_sim_core() {
    let cfg = common::booster();
    let mut scen = common::scenario_10s();
    scen.initial.offset_en_m = [300.0, -200.0];
    scen.initial.omega_b = [0.01, 0.0, 0.0];
    let sim = Simulation::new(cfg.vehicle.clone(), scen.clone()).unwrap();
    let s = sim.initial_state();

    let f = PadFrame::new(scen.pad_lat_deg, scen.pad_lon_deg);
    let k = f.initial_state(&InitialCondition::from_scenario(&scen));

    let ct = f.c_ecef_enu.transpose();
    let pos = ct * (s.pos_i - f.origin_ecef);
    let earth = Vector3::new(0.0, 0.0, OMEGA_EARTH);
    let vel = ct * (s.vel_i - earth.cross(&s.pos_i));
    let q_enu_ecef = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(ct));
    let q = q_enu_ecef * s.att_ib;

    let dp = (k.pos - pos).norm();
    let dv = (k.vel - vel).norm();
    let dq = q.inverse() * k.q_eb;
    let ang = 2.0 * dq.imag().norm().atan2(dq.scalar().abs());
    println!("initial state: |dpos| {dp:.3e} m, |dvel| {dv:.3e} m/s, angle {ang:.3e} rad");
    assert!(dp <= 1e-6, "pos {:?} vs {:?}", k.pos, pos);
    assert!(dv <= 1e-9, "vel {:?} vs {:?}", k.vel, vel);
    assert!(ang <= 1e-12, "attitude angle {ang}");
    assert_eq!(k.omega_b, Vector3::new(0.01, 0.0, 0.0));
    assert_eq!(k.prop_mass, 5830.0);
    assert_eq!(k.gear_pos, 0.0);
}

#[test]
fn no_adapter_is_reported() {
    let r = GpuContext::with_backends(wgpu::Backends::empty());
    match r {
        Err(BatchError::NoAdapter(msg)) => println!("no adapter: {msg}"),
        Err(e) => panic!("expected NoAdapter, got {e}"),
        Ok(c) => panic!("expected NoAdapter, got adapter {}", c.adapter_info.name),
    }
}

#[cfg(windows)]
#[test]
fn software_adapter_is_rejected() {
    let req = ContextRequest {
        backends: wgpu::Backends::DX12,
        force_fallback_adapter: true,
        allow_software: false,
    };
    match GpuContext::request(&req) {
        Err(BatchError::NoAdapter(msg)) => println!("software adapter rejected: {msg}"),
        Err(e) => panic!("expected NoAdapter, got {e}"),
        Ok(c) => panic!("software adapter accepted: {}", c.adapter_info.name),
    }
    let req = ContextRequest {
        allow_software: true,
        ..req
    };
    match GpuContext::request(&req) {
        Ok(c) => {
            println!("software adapter allowed: {}", c.adapter_info.name);
            assert_eq!(c.adapter_info.device_type, wgpu::DeviceType::Cpu);
        }
        Err(BatchError::NoAdapter(msg)) => println!("no software adapter on this image: {msg}"),
        Err(e) => panic!("unexpected error {e}"),
    }
}

/// Runs `probe_philox` on `(ctr, key)` items; returns (words, normals).
fn gpu_philox(
    p: &ProbeRunner,
    ctx: &GpuContext,
    items: &[([u32; 4], [u32; 2])],
) -> Vec<([u32; 4], [f32; 4])> {
    let mut input = Vec::with_capacity(items.len() * 6);
    for (c, k) in items {
        input.extend_from_slice(c);
        input.extend_from_slice(k);
    }
    let out = p
        .run(ctx, "probe_philox", &input, items.len() as u32, 8)
        .unwrap();
    out.chunks(8)
        .map(|o| {
            let z = u2f(&o[4..8]);
            ([o[0], o[1], o[2], o[3]], [z[0], z[1], z[2], z[3]])
        })
        .collect()
}

#[test]
fn gpu_philox_matches_kat() {
    let Some(ctx) = common::gpu() else { return };
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let kat = [
        (
            [0u32; 4],
            [0u32; 2],
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        ),
        (
            [0xffffffff; 4],
            [0xffffffff; 2],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0],
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ];
    let items: Vec<_> = kat.iter().map(|(c, k, _)| (*c, *k)).collect();
    let got = gpu_philox(&p, &ctx, &items);
    for ((_, _, want), (w, _)) in kat.iter().zip(&got) {
        assert_eq!(w, want);
    }
}

#[test]
fn gpu_philox_matches_cpu_random() {
    let Some(ctx) = common::gpu() else { return };
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let items: Vec<([u32; 4], [u32; 2])> = (0..10_000u32)
        .map(|i| {
            let c = rng::philox4x32_10(rng::counter(i, 0, 0, 0, 0), [1, 2]);
            let k = rng::philox4x32_10(rng::counter(i, 0, 0, 0, 1), [1, 2]);
            (c, [k[0], k[1]])
        })
        .collect();
    let got = gpu_philox(&p, &ctx, &items);
    let mut worst = 0.0f64;
    for ((c, k), (w, z)) in items.iter().zip(&got) {
        assert_eq!(*w, rng::philox4x32_10(*c, *k), "ctr {c:?} key {k:?}");
        let want = rng::normals4(*k, *c);
        for j in 0..4 {
            let d = (f64::from(z[j]) - want[j]).abs();
            worst = worst.max(d);
            assert!(
                d <= 3e-3,
                "ctr {c:?} key {k:?} normal {j}: {} vs {}",
                z[j],
                want[j]
            );
        }
    }
    println!("GPU normals vs CPU: worst |dz| {worst:.3e}");
}

#[test]
fn gpu_box_muller_edge_cases_are_finite() {
    let Some(ctx) = common::gpu() else { return };
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let a_set = [0u32, 0x100, 0x1FF, 0x200, u32::MAX];
    let b_set = [0u32, 0x8000_0000, u32::MAX];
    let mut items = Vec::new();
    let mut input = Vec::new();
    for &a in &a_set {
        for &b in &b_set {
            items.push((a, b));
            input.extend_from_slice(&[a, b]);
        }
    }
    let out = p
        .run(&ctx, "probe_box_muller", &input, items.len() as u32, 2)
        .unwrap();
    for ((a, b), o) in items.iter().zip(out.chunks(2)) {
        for &bits in o {
            assert_ne!(
                bits & 0x7f80_0000,
                0x7f80_0000,
                "a {a:#x} b {b:#x}: non-finite"
            );
        }
        let z = u2f(o);
        let norm = f64::from(z[0]).hypot(f64::from(z[1]));
        println!("box_muller({a:#x}, {b:#x}) = {z:?}, norm {norm:.6}");
        assert!(norm <= 5.78, "a {a:#x} b {b:#x}: norm {norm}");
        if [0x100, 0x1FF, 0x200].contains(a) {
            assert!(norm <= 1e-2, "a {a:#x} b {b:#x}: norm {norm}");
        }
    }
}

/// `n` compensated additions of `d` to `(hi, lo)` on the GPU.
fn gpu_add_comp(p: &ProbeRunner, ctx: &GpuContext, hi: f32, d: f32, n: u32) -> (f32, f32) {
    let mut input = f2u(&[hi, 0.0, d]);
    input.push(n);
    let out = p.run(ctx, "probe_add_comp", &input, 1, 2).unwrap();
    (f32::from_bits(out[0]), f32::from_bits(out[1]))
}

fn plain_f32_sum(hi: f32, d: f32, n: u32) -> f32 {
    let mut s = hi;
    for _ in 0..n {
        s += d;
    }
    s
}

#[test]
fn gpu_compensated_sum_matches_f64() {
    let Some(ctx) = common::gpu() else { return };
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();

    // Propellant-like: 9 s of a constant mdot at 1 kHz.
    let d = -0.2537f32;
    let want = 5830.0 + 9000.0 * f64::from(d);
    let (hi, lo) = gpu_add_comp(&p, &ctx, 5830.0, d, 9000);
    let err = (f64::from(hi) + f64::from(lo) - want).abs();
    let plain = (f64::from(plain_f32_sum(5830.0, d, 9000)) - want).abs();
    println!("TwoSum prop: GPU error {err:.3e} kg, plain f32 error {plain:.3e} kg");
    assert!(err <= 1e-3, "compensated error {err}");
    assert!(
        plain > 0.05,
        "plain f32 error {plain} too small to be a sensitive test"
    );

    // Position-like: increments below half an ulp of the state.
    let d = 3.3e-7f32;
    let want = 15.0 + 18000.0 * f64::from(d);
    let (hi, lo) = gpu_add_comp(&p, &ctx, 15.0, d, 18000);
    let err = (f64::from(hi) + f64::from(lo) - want).abs();
    println!("TwoSum pos: GPU error {err:.3e} m (hi {hi}, lo {lo:e})");
    assert!(err <= 1e-7, "compensated error {err}");
    assert_eq!(plain_f32_sum(15.0, d, 18000), 15.0);
}

#[test]
fn gpu_alt_sphere_matches_f64() {
    let Some(ctx) = common::gpu() else { return };
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    let f = PadFrame::new(28.5, -80.6);
    let mut pts = frame_grid();
    pts.push(Vector3::new(1e5, 1e5, 0.0));
    pts.push(Vector3::new(-5e4, 2e4, 3e4));
    let input: Vec<f32> = pts
        .iter()
        .flat_map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let out = u2f(&p
        .run(&ctx, "probe_frame", &f2u(&input), pts.len() as u32, 4)
        .unwrap());
    let (mut worst_alt, mut worst_up) = (0.0f64, 0.0f64);
    for (pt, o) in pts.iter().zip(out.chunks(4)) {
        let da = (f64::from(o[0]) - f.alt_sphere(pt)).abs();
        let up = Vector3::new(f64::from(o[1]), f64::from(o[2]), f64::from(o[3]));
        let du = (up - f.local_up(pt)).norm();
        worst_alt = worst_alt.max(da);
        worst_up = worst_up.max(du);
        assert!(da <= 0.05, "p {pt:?}: |dalt| {da}");
        assert!(du <= 1e-6, "p {pt:?}: |dup| {du}");
    }
    println!("GPU frame: worst |dalt| {worst_alt:.3e} m, worst |dup| {worst_up:.3e}");
    // The layout prelude is part of the module (compile check above).
    assert_eq!(layout::WORKGROUP_SIZE, 64);
}
