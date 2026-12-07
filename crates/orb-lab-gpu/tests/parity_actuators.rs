//! Actuators, engine, thrust loads, mass properties and command sanitizing
//! (Task 6): the f64 CPU twin against `sim-models`/`sim-core`, and the WGSL
//! functions against the CPU twin.

mod common;

use common::{f2u, max_rel, u2f};
use msgs::CommandFrame;
use orb_lab_gpu::EnvParams;
use orb_lab_gpu::cpu::actuators::{
    Command, EngineInput, delay_ticks, engine_tick, ignition_ticks, loss_onset_tick, mass_props,
    sanitize_action,
};
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::gpu::probe::ProbeRunner;
use orb_lab_gpu::layout::ACT_DIM;
use orb_lab_gpu::rng::splitmix64;
use sim_core::sim::{sanitize_command, thrust_loads};
use sim_models::vehicle::{GimbalActuator, ThrottleActuator};

const N_ACT: usize = ACT_DIM as usize;
const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;
const HZ: u32 = 1000;
const DT: f64 = 1e-3;

fn max_gimbal() -> f64 {
    5f64.to_radians()
}

/// Deterministic uniforms in `[0, 1)`.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 += 1;
        (splitmix64(self.0) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f32 {
        (lo + (hi - lo) * self.next()) as f32
    }
}

/// Raw actions and the previous gear command of every sanitizing case.
fn sanitize_cases() -> Vec<([f32; N_ACT], bool)> {
    let a = [NAN, INF, -INF, 2.0, -1.0, 0.5];
    let b = [0.2, -0.2, NAN, 0.01];
    let mut v = Vec::new();
    for &thr in &a {
        for &pitch in &b {
            for &yaw in a.iter().chain(&b) {
                v.push(([1.0, thr, pitch, yaw, 1.0], false));
                v.push(([0.0, thr, pitch, yaw, 0.0], true));
            }
        }
    }
    v.push(([NAN, 0.5, 0.0, 0.0, 0.0], false));
    v.push(([1.0, 0.5, 0.0, 0.0, NAN], true));
    v.push(([1.0, 0.5, 0.0, 0.0, NAN], false));
    v.push(([INF, 0.5, 0.0, 0.0, -INF], true));
    v.push(([NAN; N_ACT], true));
    v.push(([NAN; N_ACT], false));
    v
}

#[test]
fn sanitize_matches_sim_core() {
    let cases = sanitize_cases();
    for (raw, prev) in &cases {
        let (c, n) = sanitize_action(raw, max_gimbal(), *prev);
        let eng_ok = raw[0].is_finite();
        let frame = CommandFrame {
            engine_on: eng_ok && raw[0] > 0.5,
            throttle: f64::from(raw[1]),
            gimbal_pitch_rad: f64::from(raw[2]),
            gimbal_yaw_rad: f64::from(raw[3]),
            ..CommandFrame::SAFE
        };
        let (want, want_n) = sanitize_command(&frame, max_gimbal());
        let gear_ok = raw[4].is_finite();
        let want_gear = if gear_ok { raw[4] > 0.5 } else { *prev };
        let want_n = want_n + u32::from(!eng_ok) + u32::from(!gear_ok);
        assert_eq!(c.engine_on, want.engine_on, "{raw:?}");
        assert_eq!(c.throttle.to_bits(), want.throttle.to_bits(), "{raw:?}");
        assert_eq!(
            c.gimbal.map(f64::to_bits),
            [want.gimbal_pitch_rad, want.gimbal_yaw_rad].map(f64::to_bits),
            "{raw:?}"
        );
        assert_eq!(c.gear_deploy, want_gear, "{raw:?}");
        assert_eq!(n, want_n, "{raw:?}");
    }

    // A non-finite engine_on means off, +1.
    let (c, n) = sanitize_action(&[NAN, 0.5, 0.0, 0.0, 0.0], max_gimbal(), false);
    assert!(!c.engine_on);
    assert_eq!(c.throttle, 0.5);
    assert_eq!(n, 1);
    // A non-finite gear keeps the previous gear command, +1.
    let (c, n) = sanitize_action(&[1.0, 0.5, 0.0, 0.0, NAN], max_gimbal(), true);
    assert!(c.engine_on);
    assert!(c.gear_deploy);
    assert_eq!(n, 1);
    // Every slot non-finite: 5 invalid slots, SAFE apart from the held gear.
    let (c, n) = sanitize_action(&[NAN; N_ACT], max_gimbal(), false);
    assert_eq!(c, Command::SAFE);
    assert_eq!(n, 5);
    assert_eq!(
        Command::SAFE,
        Command {
            engine_on: false,
            throttle: 0.0,
            gimbal: [0.0, 0.0],
            gear_deploy: false
        }
    );
}

fn runner(ctx: &GpuContext) -> ProbeRunner {
    ProbeRunner::new(ctx, &common::booster()).expect("probe runner")
}

#[test]
fn gpu_sanitize_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let r = runner(&ctx);
    let cases = sanitize_cases();
    let mut input = Vec::new();
    for (raw, prev) in &cases {
        input.extend(f2u(raw));
        input.push(u32::from(*prev));
    }
    let out = r
        .run(&ctx, "probe_sanitize", &input, cases.len() as u32, 6)
        .expect("probe_sanitize");
    let mut worst = 0.0f64;
    for (i, (raw, prev)) in cases.iter().enumerate() {
        let o = &out[6 * i..6 * i + 6];
        let (c, n) = sanitize_action(raw, max_gimbal(), *prev);
        assert_eq!(o[0] != 0, c.engine_on, "{raw:?}");
        assert_eq!(o[4] != 0, c.gear_deploy, "{raw:?}");
        assert_eq!(o[5], n, "{raw:?}");
        let g = u2f(&o[1..4]);
        for (got, want) in g.iter().zip([c.throttle, c.gimbal[0], c.gimbal[1]]) {
            let d = (f64::from(*got) - want).abs();
            worst = worst.max(d);
            assert!(d <= 1e-7, "{raw:?}: {got} vs {want}");
        }
    }
    println!("gpu sanitize: {} cases, worst |d| = {worst:e}", cases.len());
}

#[test]
fn ignition_ticks_match_throttle_actuator() {
    for d in [0.0, 0.001, 0.0015, 0.2, 0.2005, 0.25] {
        let mut a = ThrottleActuator::new(0.1, d, 0.4);
        let first = (1..=1000u32)
            .find(|_| a.update(true, 0.8, DT) > 0.0)
            .expect("lights");
        // The integer-tick actuator increments `on_ticks` before it compares
        // with `ignition_ticks`, so it lights on update `max(ign, 1)`.
        assert_eq!(ignition_ticks(d, HZ).max(1), first, "delay {d}");
    }
    assert_eq!(ignition_ticks(0.0, HZ), 0);
    assert_eq!(ignition_ticks(0.2, HZ), 200);
    assert_eq!(ignition_ticks(0.2005, HZ), 201);
    assert_eq!(delay_ticks(0.0, HZ), 0);
    assert_eq!(delay_ticks(0.0204, HZ), 20);
    assert_eq!(delay_ticks(0.0206, HZ), 21);
}

#[test]
fn gpu_gimbal_sequence_matches_actuator() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    assert_eq!(cfg.vehicle.gimbal.max_angle_deg, 5.0);
    assert_eq!(cfg.vehicle.gimbal.max_rate_deg_s, 20.0);
    let r = runner(&ctx);
    let (tau, deg) = (0.05f64, 1f64.to_radians());
    let profiles: [fn(f64) -> f64; 3] = [
        |_| 10f64.to_radians(),
        |_| -3f64.to_radians(),
        |t| 5f64.to_radians() * (std::f64::consts::TAU * 2.0 * t).sin(),
    ];
    let mut cpu: Vec<GimbalActuator> = profiles
        .iter()
        .map(|_| GimbalActuator::new(5.0 * deg, 20.0 * deg, tau))
        .collect();
    let mut gpu = vec![[0.0f32; 2]; profiles.len()];
    let mut worst = 0.0f64;
    for k in 0..1000 {
        let t = k as f64 * DT;
        let cmds: Vec<[f32; 2]> = profiles
            .iter()
            .map(|f| [f(t) as f32, (-0.5 * f(t)) as f32])
            .collect();
        let mut input = Vec::new();
        for (a, c) in gpu.iter().zip(&cmds) {
            input.extend(f2u(&[a[0], a[1], c[0], c[1], tau as f32, DT as f32]));
            input.push(1);
        }
        let out = u2f(&r
            .run(&ctx, "probe_gimbal", &input, profiles.len() as u32, 2)
            .expect("probe_gimbal"));
        for (j, (act, c)) in cpu.iter_mut().zip(&cmds).enumerate() {
            let want = act.update([f64::from(c[0]), f64::from(c[1])], DT);
            gpu[j] = [out[2 * j], out[2 * j + 1]];
            for ax in 0..2 {
                let d = (f64::from(gpu[j][ax]) - want[ax]).abs();
                worst = worst.max(d);
                assert!(
                    d <= 1e-6,
                    "profile {j} tick {k} axis {ax}: {} vs {}",
                    gpu[j][ax],
                    want[ax]
                );
            }
        }
    }
    println!("gpu gimbal: worst |d| = {worst:e} rad");
}

/// One throttle profile: the ignition delay and the raw `[engine_on,
/// throttle]` action of tick `k`.
struct ThrottleProfile {
    delay: f64,
    action: fn(u32) -> [f32; 2],
}

#[test]
fn gpu_throttle_sequence_matches_actuator() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let e = &cfg.vehicle.engine;
    let (tau, nominal, min_thr) = (e.throttle_tau, e.ignition_delay, e.min_throttle);
    let r = runner(&ctx);
    let profiles = [
        ThrottleProfile {
            delay: nominal,
            action: |_| [1.0, 0.8],
        },
        ThrottleProfile {
            delay: 0.2005,
            action: |_| [1.0, 0.8],
        },
        ThrottleProfile {
            delay: nominal,
            action: |k| match k {
                0..300 => [1.0, 0.8],
                300..350 => [0.0, 0.8],
                _ => [1.0, 0.6],
            },
        },
        ThrottleProfile {
            delay: nominal,
            action: |k| match k {
                400..500 => [1.0, NAN],
                _ => [1.0, 0.8],
            },
        },
    ];
    let n = profiles.len();
    let mut cpu: Vec<ThrottleActuator> = profiles
        .iter()
        .map(|p| ThrottleActuator::new(tau, p.delay, min_thr))
        .collect();
    let ign: Vec<u32> = profiles
        .iter()
        .map(|p| ignition_ticks(p.delay, HZ))
        .collect();
    // (level, on_ticks, lit, lo) per profile.
    let mut gpu = vec![(0.0f32, 0u32, 0u32, 0.0f32); n];
    let mut lit_ticks: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut worst = 0.0f64;
    // 3 s: past the point (about 1.2 s after ignition) where a plain f32 lag
    // stops moving, about 3e-6 below the command (Piano 5b Task 1).
    for k in 0..3000u32 {
        let mut cmds = Vec::new();
        let mut input = Vec::new();
        for (j, p) in profiles.iter().enumerate() {
            let a = (p.action)(k);
            let (c, _) = sanitize_action(&[a[0], a[1], 0.0, 0.0, 0.0], max_gimbal(), false);
            let s = gpu[j];
            input.extend([
                s.0.to_bits(),
                s.1,
                s.2,
                u32::from(c.engine_on),
                (c.throttle as f32).to_bits(),
                (tau as f32).to_bits(),
                ign[j],
                (DT as f32).to_bits(),
                1,
                s.3.to_bits(),
            ]);
            cmds.push(c);
        }
        let out = r
            .run(&ctx, "probe_throttle", &input, n as u32, 4)
            .expect("probe_throttle");
        for j in 0..n {
            let was_lit = gpu[j].2 != 0;
            gpu[j] = (
                f32::from_bits(out[4 * j]),
                out[4 * j + 1],
                out[4 * j + 2],
                f32::from_bits(out[4 * j + 3]),
            );
            let want = cpu[j].update(cmds[j].engine_on, cmds[j].throttle, DT);
            let lit = gpu[j].2 != 0;
            assert_eq!(lit, want > 0.0, "profile {j} tick {k}: lit");
            if lit && !was_lit {
                lit_ticks[j].push(k);
            }
            let level = f64::from(gpu[j].0) + f64::from(gpu[j].3);
            let d = (level - want).abs();
            worst = worst.max(d);
            assert!(d <= 1e-6, "profile {j} tick {k}: {level} vs {want}");
        }
    }
    println!("gpu throttle: lit ticks {lit_ticks:?}, worst |d level| = {worst:e}");
    assert_eq!(lit_ticks[0], vec![199]);
    assert_eq!(lit_ticks[1], vec![200]);
    assert_eq!(lit_ticks[2], vec![199, 549]);
    assert_eq!(lit_ticks[3], vec![199, 699]);
}

fn engine_input(level: f64, p_amb: f64, prop: f64, tick: u32, onset: u32, dt: f64) -> EngineInput {
    EngineInput {
        level,
        p_amb,
        prop_mass: prop,
        tick,
        loss_onset_tick: onset,
        dt,
    }
}

const NEVER: u32 = u32::MAX;

#[test]
fn engine_tick_values() {
    let cfg = common::booster();
    let v = &cfg.vehicle;
    let mut p = EnvParams::nominal(v);
    let thrust0 = 914e3 - 101325.0 * 0.68;
    let mdot0 = 914e3 / (311.0 * 9.80665);

    let o = engine_tick(v, &p, &engine_input(1.0, 101325.0, 5000.0, 0, NEVER, 1e-3));
    assert!(max_rel(o.thrust, thrust0, 0.0) <= 1e-12, "{}", o.thrust);
    assert!(max_rel(o.mdot, mdot0, 0.0) <= 1e-12, "{}", o.mdot);
    assert!(!o.exhausts);

    let o = engine_tick(v, &p, &engine_input(1.0, 101325.0, 0.1, 0, NEVER, 1e-3));
    let k = 0.1 / (mdot0 * 1e-3);
    assert!(o.exhausts);
    assert!(max_rel(o.thrust, thrust0 * k, 0.0) <= 1e-12, "{}", o.thrust);
    assert!(max_rel(o.mdot, mdot0 * k, 0.0) <= 1e-12, "{}", o.mdot);

    p.thrust_loss_factor = 0.5;
    let onset = loss_onset_tick(1.0, HZ);
    assert_eq!(onset, 1000);
    let before = engine_tick(
        v,
        &p,
        &engine_input(1.0, 101325.0, 5000.0, 999, onset, 1e-3),
    );
    assert!(max_rel(before.thrust, thrust0, 0.0) <= 1e-12);
    assert!(max_rel(before.mdot, mdot0, 0.0) <= 1e-12);
    let after = engine_tick(
        v,
        &p,
        &engine_input(1.0, 101325.0, 5000.0, 1000, onset, 1e-3),
    );
    assert!(max_rel(after.thrust, 0.5 * thrust0, 0.0) <= 1e-12);
    assert!(max_rel(after.mdot, 0.5 * mdot0, 0.0) <= 1e-12);

    // Off below zero throttle or without propellant.
    for (level, prop) in [(0.0, 5000.0), (-0.1, 5000.0), (1.0, 0.0), (1.0, -1.0)] {
        let o = engine_tick(v, &p, &engine_input(level, 101325.0, prop, 0, NEVER, 1e-3));
        assert_eq!((o.thrust, o.mdot, o.exhausts), (0.0, 0.0, false));
    }
}

/// The probe words `[level, p_amb, prop, thrust_vac, isp_vac, tick,
/// loss_factor, loss_onset_tick, dt]`: f32 bits, except `tick` and
/// `loss_onset_tick` (u32).
type EngineCase = [u32; 9];

/// Word `k` of `c` as an f32 widened to f64.
fn ef(c: &EngineCase, k: usize) -> f64 {
    f64::from(f32::from_bits(c[k]))
}

fn engine_cpu(c: &EngineCase) -> orb_lab_gpu::cpu::actuators::EngineTick {
    let cfg = common::booster();
    let mut p = EnvParams::nominal(&cfg.vehicle);
    p.thrust_vac_n = ef(c, 3);
    p.isp_vac_s = ef(c, 4);
    p.thrust_loss_factor = ef(c, 6);
    engine_tick(
        &cfg.vehicle,
        &p,
        &engine_input(ef(c, 0), ef(c, 1), ef(c, 2), c[5], c[7], ef(c, 8)),
    )
}

#[test]
fn gpu_engine_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let r = runner(&ctx);
    let mut u = Uniform(0xE61E);
    let mut cases: Vec<EngineCase> = Vec::new();
    while cases.len() < 2000 {
        let sel = u.next();
        let level = if sel < 0.1 {
            0.0
        } else if sel < 0.15 {
            -0.1
        } else {
            u.range(0.0, 1.1)
        };
        let p_amb = u.range(0.0, 101325.0);
        let thrust_vac = u.range(0.8 * 914e3, 1.2 * 914e3);
        let isp = u.range(0.9 * 311.0, 1.1 * 311.0);
        let dt = if u.next() < 0.7 {
            1e-3
        } else {
            u.range(1e-4, 2e-2)
        };
        let mdot_est = f64::from(thrust_vac) / (f64::from(isp) * 9.80665);
        let sel = u.next();
        let prop = if sel < 0.5 {
            u.range(0.0, 6000.0)
        } else if sel < 0.85 {
            u.range(0.0, 2.0 * mdot_est * f64::from(dt))
        } else if sel < 0.93 {
            0.0
        } else {
            -1.0
        };
        let tick = (u.next() * 10_000.0) as u32;
        let sel = u.next();
        let onset = if sel < 0.3 {
            NEVER
        } else if sel < 0.4 {
            tick
        } else if sel < 0.45 {
            tick + 1
        } else {
            (u.next() * 10_000.0) as u32
        };
        let factor = u.range(0.5, 1.0);
        let b = |x: f32| x.to_bits();
        let c = [
            b(level),
            b(p_amb),
            b(prop),
            b(thrust_vac),
            b(isp),
            tick,
            b(factor),
            onset,
            b(dt),
        ];
        // Skip the cases within 1e-4 of the exhaustion boundary, where f32
        // and f64 may legitimately disagree on `mdot * dt >= prop`.
        let burn = engine_cpu(&[c[0], c[1], b(1.0e6), c[3], c[4], c[5], c[6], c[7], c[8]]).mdot
            * f64::from(dt);
        if burn > 0.0 && (burn - f64::from(prop)).abs() <= 1e-4 * burn {
            continue;
        }
        cases.push(c);
    }
    let input: Vec<u32> = cases.iter().flatten().copied().collect();
    let out = r
        .run(&ctx, "probe_engine", &input, cases.len() as u32, 3)
        .expect("probe_engine");
    let (mut worst_t, mut worst_m) = (0.0f64, 0.0f64);
    let (mut n_ex, mut n_loss) = (0, 0);
    for (i, c) in cases.iter().enumerate() {
        let want = engine_cpu(c);
        let thrust = f64::from(f32::from_bits(out[3 * i]));
        let mdot = f64::from(f32::from_bits(out[3 * i + 1]));
        let ex = out[3 * i + 2] != 0;
        n_ex += usize::from(want.exhausts);
        n_loss += usize::from(c[5] >= c[7] && want.thrust > 0.0);
        let (et, em) = (
            max_rel(thrust, want.thrust, 1.0),
            max_rel(mdot, want.mdot, 1e-3),
        );
        worst_t = worst_t.max(et);
        worst_m = worst_m.max(em);
        assert_eq!(ex, want.exhausts, "case {c:?}");
        assert!(et <= 1e-6, "case {c:?}: thrust {thrust} vs {}", want.thrust);
        assert!(em <= 1e-6, "case {c:?}: mdot {mdot} vs {}", want.mdot);
    }
    println!(
        "gpu engine: {} cases ({n_ex} exhaust, {n_loss} with loss), worst rel thrust {worst_t:e}, mdot {worst_m:e}",
        cases.len()
    );
    assert!(n_ex >= 100, "only {n_ex} exhaustion cases");
    assert!(n_loss >= 100, "only {n_loss} loss cases");
}

#[test]
fn gpu_thrust_loads_match_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let r = runner(&ctx);
    let gmax = 5f64.to_radians();
    let mut u = Uniform(0x7A11);
    let mut cases: Vec<[f32; 4]> = Vec::new();
    for t in [0.0, 1e6] {
        for gp in [-gmax, 0.0, gmax] {
            for gy in [-gmax, 0.0, gmax] {
                for cg in [13.0, 16.0] {
                    cases.push([t as f32, gp as f32, gy as f32, cg as f32]);
                }
            }
        }
    }
    while cases.len() < 2000 {
        cases.push([
            u.range(0.0, 1e6),
            u.range(-gmax, gmax),
            u.range(-gmax, gmax),
            u.range(13.0, 16.0),
        ]);
    }
    let input: Vec<u32> = cases.iter().flat_map(|c| f2u(c)).collect();
    let out = u2f(&r
        .run(&ctx, "probe_thrust_loads", &input, cases.len() as u32, 6)
        .expect("probe_thrust_loads"));
    let mut worst = 0.0f64;
    for (i, c) in cases.iter().enumerate() {
        let w = c.map(f64::from);
        let (f, tq) = thrust_loads(w[0], [w[1], w[2]], w[3]);
        let want = [f.x, f.y, f.z, tq.x, tq.y, tq.z];
        let tol = 1e-6 * w[0] + 1e-3;
        for (k, want) in want.iter().enumerate() {
            let d = (f64::from(out[6 * i + k]) - want).abs();
            worst = worst.max(d / tol);
            assert!(
                d <= tol,
                "case {c:?} component {k}: {} vs {want}",
                out[6 * i + k]
            );
        }
    }
    println!("gpu thrust loads: worst |d| / tol = {worst:e}");
}

#[test]
fn mass_props_nominal_is_mass_model() {
    let cfg = common::booster();
    let v = &cfg.vehicle;
    let p = EnvParams::nominal(v);
    let model = v.mass_model();
    for prop in (0..=6000).step_by(50) {
        let prop = f64::from(prop);
        let got = mass_props(v, &p, prop);
        let want = model.properties(prop);
        assert_eq!(got.mass.to_bits(), want.mass.to_bits(), "prop {prop}");
        assert_eq!(got.cg_x.to_bits(), want.cg_x.to_bits(), "prop {prop}");
        for (g, w) in got.inertia_b.iter().zip(want.inertia_b.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "prop {prop}");
        }
    }
}

#[test]
fn gpu_mass_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let r = runner(&ctx);
    let cfg = common::booster();
    let v = &cfg.vehicle;
    let mut cases: Vec<[f32; 4]> = Vec::new();
    for prop in (0..=6000).step_by(50) {
        for dm in [0.9, 1.1] {
            for is in [0.8f32, 1.2] {
                cases.push([
                    prop as f32,
                    (dm * v.mass.dry_mass) as f32,
                    v.mass.dry_cg_x as f32,
                    is,
                ]);
            }
        }
    }
    let input: Vec<u32> = cases.iter().flat_map(|c| f2u(c)).collect();
    let out = u2f(&r
        .run(&ctx, "probe_mass", &input, cases.len() as u32, 5)
        .expect("probe_mass"));
    let (mut wm, mut wc, mut wi) = (0.0f64, 0.0f64, 0.0f64);
    for (i, c) in cases.iter().enumerate() {
        let w = c.map(f64::from);
        let mut p = EnvParams::nominal(v);
        p.dry_mass_kg = w[1];
        p.dry_cg_x_m = w[2];
        p.inertia_scale = w[3];
        let want = mass_props(v, &p, w[0]);
        let o = &out[5 * i..5 * i + 5];
        let em = max_rel(f64::from(o[0]), want.mass, 0.0);
        let ec = (f64::from(o[1]) - want.cg_x).abs();
        wm = wm.max(em);
        wc = wc.max(ec);
        assert!(em <= 1e-6, "case {c:?}: mass {} vs {}", o[0], want.mass);
        assert!(ec <= 1e-5, "case {c:?}: cg_x {} vs {}", o[1], want.cg_x);
        for k in 0..3 {
            let ei = max_rel(f64::from(o[2 + k]), want.inertia_b[(k, k)], 0.0);
            wi = wi.max(ei);
            assert!(
                ei <= 1e-5,
                "case {c:?}: inertia {k} {} vs {}",
                o[2 + k],
                want.inertia_b[(k, k)]
            );
        }
    }
    println!("gpu mass: worst rel mass {wm:e}, |d cg_x| {wc:e} m, rel inertia {wi:e}");
}
