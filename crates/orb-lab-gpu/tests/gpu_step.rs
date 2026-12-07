//! GPU backend (Task 10): the step kernel against its f64 CPU twin
//! (`cpu::dynamics`), compensated accumulation, contact sub-stepping, action
//! hold, masked resets, determinism, chunking and device limits.

mod common;

use common::{gear_down_action, open_loop_action};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::{delay_ticks, loss_onset_tick, mass_props};
use orb_lab_gpu::cpu::contact::lowest_intact_foot_alt;
use orb_lab_gpu::cpu::dynamics::{CpuEnv, CpuModel, apply_actions, body_state, substep};
use orb_lab_gpu::cpu::env::{earth_rate_body, frame_accel, gravity_enu};
use orb_lab_gpu::gpu::backend::{GpuBackend, device_max_envs, validate_env_count};
use orb_lab_gpu::layout::{ACT_DIM, FLAG_NONFINITE, MAX_ENVS};
use orb_lab_gpu::{
    Backend, BatchConfig, BatchError, BatchSim, EnvInit, EnvParams, EnvState, InitialCondition,
};
use orb_lab_gpu::{NoiseSigmas, frame::PadFrame};
use rayon::prelude::*;

const AD: usize = ACT_DIM as usize;

// ---- setup helpers ----

fn landing_ic() -> InitialCondition {
    InitialCondition::from_scenario(&common::scenario_10s())
}

fn quiet_params(cfg: &BatchConfig) -> EnvParams {
    EnvParams {
        noise: NoiseSigmas::ZERO,
        ..cfg.nominal.clone()
    }
}

fn init(ic: InitialCondition, params: EnvParams, seed: u64) -> EnvInit {
    EnvInit { ic, params, seed }
}

/// `n` landing inits with offsets on a 16 x 16 grid of +-400 m and tilts of
/// `i % 8` degrees.
fn grid_inits(cfg: &BatchConfig, n: usize) -> Vec<EnvInit> {
    (0..n)
        .map(|i| {
            let (ix, iy) = ((i % 16) as f64, ((i / 16) % 16) as f64);
            let ic = InitialCondition {
                offset_en_m: [-400.0 + 800.0 * ix / 15.0, -400.0 + 800.0 * iy / 15.0],
                tilt_deg: (i % 8) as f64,
                ..landing_ic()
            };
            init(ic, quiet_params(cfg), 100 + i as u64)
        })
        .collect()
}

/// A backend with `inits` loaded through `reset_explicit` (episode 2).
fn backend(
    ctx: orb_lab_gpu::gpu::context::GpuContext,
    cfg: &BatchConfig,
    inits: &[EnvInit],
) -> GpuBackend {
    let n = inits.len() as u32;
    let mut b = GpuBackend::with_context(ctx, cfg, n).expect("backend");
    b.reset_explicit(&vec![1; inits.len()], inits)
        .expect("reset_explicit");
    b
}

fn twins(m: &CpuModel, inits: &[EnvInit]) -> Vec<CpuEnv> {
    inits.iter().map(|i| CpuEnv::from_init(m, i, 2)).collect()
}

fn row(actions: &[f32], i: usize) -> [f32; AD] {
    actions[AD * i..AD * (i + 1)]
        .try_into()
        .expect("action row")
}

fn cpu_apply(m: &CpuModel, envs: &mut [CpuEnv], actions: &[f32]) {
    envs.par_iter_mut()
        .enumerate()
        .for_each(|(i, e)| apply_actions(m, e, &row(actions, i)));
}

fn cpu_run(m: &CpuModel, envs: &mut [CpuEnv], ticks: u32) {
    envs.par_iter_mut().for_each(|e| {
        for _ in 0..ticks {
            substep(m, e);
        }
    });
}

fn tile(a: [f32; AD], n: usize) -> Vec<f32> {
    (0..n).flat_map(|_| a).collect()
}

/// Mirrors the GPU `write_params_kernel` on a CPU twin.
fn cpu_write_params(m: &CpuModel, e: &mut CpuEnv, p: &EnvParams) {
    e.params = p.clone();
    e.delay_ticks = delay_ticks(p.cmd_delay_s, m.cfg.physics_hz);
    e.loss_onset_tick = loss_onset_tick(p.thrust_loss_onset_s, m.cfg.physics_hz);
    e.throttle.tau = p.throttle_tau_s;
    e.throttle.ignition_delay = p.ignition_delay_s;
    e.gimbal.tau = p.gimbal_tau_s;
}

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

/// Ground-relative body rate of a widened GPU state, as `rel_roll_rate`.
fn gpu_rel_rate(pad: &PadFrame, s: &EnvState) -> Vector3<f64> {
    v3(s.omega_b) - earth_rate_body(pad, &quat(s.q_eb))
}

/// Worst GPU-vs-CPU errors.
#[derive(Debug, Default)]
struct Worst {
    pos: f64,
    vel: f64,
    att: f64,
    omega: f64,
    prop: f64,
    thr: f64,
    gimbal: f64,
    leg: f64,
}

impl Worst {
    fn add(&mut self, g: &EnvState, c: &CpuEnv) {
        let cs = c.to_state();
        self.pos = self.pos.max((v3(g.pos_enu) - v3(cs.pos_enu)).norm());
        self.vel = self.vel.max((v3(g.vel_enu) - v3(cs.vel_enu)).norm());
        self.att = self.att.max(quat(g.q_eb).angle_to(&c.kin.q_eb));
        self.omega = self.omega.max((v3(g.omega_b) - v3(cs.omega_b)).norm());
        self.prop = self.prop.max((g.prop_mass - cs.prop_mass).abs());
        self.thr = self.thr.max((g.throttle_level - cs.throttle_level).abs());
        for k in 0..2 {
            self.gimbal = self.gimbal.max((g.gimbal[k] - cs.gimbal[k]).abs());
        }
        for k in 0..4 {
            self.leg = self.leg.max((g.leg_load_n[k] - cs.leg_load_n[k]).abs());
        }
    }
}

// ---- contact setups (Task 8) ----

fn weight(m: &CpuModel, params: &EnvParams, prop: f64, p: &Vector3<f64>) -> f64 {
    let mass = mass_props(&m.cfg.vehicle, params, prop).mass;
    mass * (gravity_enu(&m.pad, p) + frame_accel(&m.pad, p, &Vector3::zeros())).norm()
}

fn cg_to_feet(m: &CpuModel, params: &EnvParams, prop: f64) -> f64 {
    let cg_x = mass_props(&m.cfg.vehicle, params, prop).cg_x;
    cg_x - m.contact.gear.foot_body(0, 1.0).x
}

fn upright(alt_m: f64, prop: f64) -> InitialCondition {
    InitialCondition {
        alt_m,
        offset_en_m: [0.0, 0.0],
        vel_enu_mps: [0.0, 0.0, 0.0],
        tilt_deg: 0.0,
        tilt_azimuth_deg: 0.0,
        omega_b: [0.0, 0.0, 0.0],
        prop_mass_kg: prop,
        gear_pos: 1.0,
    }
}

fn on_legs(m: &CpuModel, params: &EnvParams, prop: f64, feet_alt: f64) -> InitialCondition {
    upright(cg_to_feet(m, params, prop) + feet_alt, prop)
}

fn static_deflection(m: &CpuModel, params: &EnvParams, prop: f64) -> f64 {
    let alt = cg_to_feet(m, params, prop);
    let w = weight(m, params, prop, &Vector3::new(0.0, 0.0, alt));
    w / (4.0 * m.cfg.vehicle.landing_gear.stiffness_n_per_m)
}

/// `ic` shifted vertically so its lowest foot is `feet_alt` above the ground.
fn lowest_foot_at(
    m: &CpuModel,
    params: &EnvParams,
    ic: InitialCondition,
    feet_alt: f64,
) -> InitialCondition {
    let env = CpuEnv::from_init(m, &init(ic.clone(), params.clone(), 0), 1);
    let low = lowest_intact_foot_alt(&m.contact, &body_state(m, &env), 1.0, 0);
    InitialCondition {
        alt_m: ic.alt_m - low + feet_alt,
        ..ic
    }
}

// ---- rollout parity ----

#[test]
fn gpu_flight_rollout_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let inits = grid_inits(&cfg, 256);
    let n = inits.len();
    let mut g = backend(ctx, &cfg, &inits);
    let mut c = twins(&m, &inits);
    let mut w = Worst::default();
    let mut flags_ok = true;
    for k in 0..1000u32 {
        let a = tile(open_loop_action(f64::from(k) * 0.01), n);
        g.set_actions(&a).expect("set_actions");
        g.step(10).expect("step");
        cpu_apply(&m, &mut c, &a);
        cpu_run(&m, &mut c, 10);
        if (k + 1) % 100 == 0 {
            let s = g.read_state().expect("read_state");
            for (gs, ce) in s.envs.iter().zip(&c) {
                w.add(gs, ce);
                flags_ok &= gs.flags == ce.ev.flags;
                assert_eq!(gs.tick, ce.tick);
            }
        }
    }
    println!("flight rollout worst over {n} envs, 10 s: {w:?}");
    assert!(flags_ok, "flags differ");
    assert!(w.pos <= 1.0, "pos {}", w.pos);
    assert!(w.vel <= 0.05, "vel {}", w.vel);
    assert!(w.att <= 8.7e-4, "att {}", w.att);
    assert!(w.omega <= 1e-3, "omega {}", w.omega);
    assert!(w.prop <= 1.0, "prop {}", w.prop);
    assert!(w.thr <= 1e-4, "throttle {}", w.thr);
    assert!(w.gimbal <= 1e-5, "gimbal {}", w.gimbal);
}

#[test]
fn gpu_long_burn_drift_is_compensated() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let thr = [0.6f32, 0.7, 1.0];
    let inits: Vec<EnvInit> = (0..3)
        .map(|i| init(landing_ic(), quiet_params(&cfg), i))
        .collect();
    let mut g = backend(ctx, &cfg, &inits);
    let mut c = twins(&m, &inits);
    let a: Vec<f32> = thr.iter().flat_map(|&t| [1.0, t, 0.0, 0.0, 0.0]).collect();
    g.set_actions(&a).expect("set_actions");
    cpu_apply(&m, &mut c, &a);
    for _ in 0..1000 {
        g.step(10).expect("step");
    }
    cpu_run(&m, &mut c, 10_000);
    let s = g.read_state().expect("read_state");
    for (i, t) in thr.iter().enumerate() {
        let (gs, cs) = (&s.envs[i], c[i].to_state());
        let dp = (gs.prop_mass - cs.prop_mass).abs();
        let dv = (v3(gs.vel_enu) - v3(cs.vel_enu)).norm();
        println!(
            "long burn throttle {t}: burned {:.1} kg, |dprop| {dp:.3e} kg, |dvel| {dv:.3e} m/s",
            inits[i].ic.prop_mass_kg - cs.prop_mass
        );
        assert!(inits[i].ic.prop_mass_kg - cs.prop_mass > 1000.0);
        assert!(dp <= 0.05, "throttle {t}: prop {dp}");
        assert!(dv <= 5e-3, "throttle {t}: vel {dv}");
    }
}

#[test]
fn gpu_drop_rollout_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = quiet_params(&cfg);
    let inits: Vec<EnvInit> = (0..64)
        .map(|i| {
            let ic = InitialCondition {
                tilt_deg: (i % 4) as f64,
                tilt_azimuth_deg: 45.0 * (i / 4 % 8) as f64,
                vel_enu_mps: [
                    0.1 * ((i % 3) as f64 - 1.0),
                    0.1 * ((i / 3 % 3) as f64 - 1.0),
                    0.0,
                ],
                ..upright(0.0, 500.0)
            };
            let ic = lowest_foot_at(&m, &params, ic, 0.2);
            init(ic, params.clone(), i as u64)
        })
        .collect();
    let n = inits.len();
    let mut g = backend(ctx, &cfg, &inits);
    let mut c = twins(&m, &inits);
    let pos0 = c[0].kin.pos;
    let quarter_w = weight(&m, &params, 500.0, &pos0) / 4.0;
    let a = tile(gear_down_action(0.0), n);
    let mut w = Worst::default();
    let mut samples = 0;
    for k in 0..500u32 {
        g.set_actions(&a).expect("set_actions");
        g.step(10).expect("step");
        cpu_apply(&m, &mut c, &a);
        cpu_run(&m, &mut c, 10);
        if (k + 1) % 10 == 0 {
            let s = g.read_state().expect("read_state");
            for (i, (gs, ce)) in s.envs.iter().zip(&c).enumerate() {
                w.add(gs, ce);
                assert_eq!(gs.flags, ce.ev.flags, "env {i} flags at tick {}", gs.tick);
                assert_eq!(
                    gs.contact_count, ce.contact_count,
                    "env {i} contact count at tick {}",
                    gs.tick
                );
            }
            samples += 1;
        }
    }
    let s = g.read_state().expect("read_state");
    let pad = &m.pad;
    let roll = s
        .envs
        .iter()
        .map(|e| gpu_rel_rate(pad, e).x.abs())
        .fold(0.0, f64::max);
    println!(
        "drop rollout worst over {n} envs, {samples} samples: {w:?}; GPU |roll| at 5 s {roll:.3e} rad/s (W/4 = {quarter_w:.1} N)"
    );
    assert!(s.envs.iter().all(|e| e.contact_count == 4));
    assert!(w.pos <= 2e-3, "pos {}", w.pos);
    assert!(w.vel <= 1e-2, "vel {}", w.vel);
    assert!(w.omega <= 1e-4, "omega {}", w.omega);
    assert!(w.leg <= 1e-2 * quarter_w, "leg {}", w.leg);
    assert!(roll < 1e-4, "roll {roll}");
}

#[test]
fn gpu_standing_vehicle_has_no_spurious_roll_spin() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = quiet_params(&cfg);
    let d = static_deflection(&m, &params, 500.0);
    let inits: Vec<EnvInit> = (0..16)
        .map(|i| {
            let omega = if i % 2 == 0 {
                [0.0, 0.0, 0.0]
            } else {
                [0.01, 0.0, 0.0]
            };
            let ic = InitialCondition {
                omega_b: omega,
                ..on_legs(&m, &params, 500.0, -d)
            };
            init(ic, params.clone(), i)
        })
        .collect();
    let mut g = backend(ctx, &cfg, &inits);
    g.set_actions(&tile(gear_down_action(0.0), inits.len()))
        .expect("set_actions");
    for _ in 0..500 {
        g.step(10).expect("step");
    }
    let s = g.read_state().expect("read_state");
    let mut worst = [0.0f64; 2];
    for (i, e) in s.envs.iter().enumerate() {
        let r = gpu_rel_rate(&m.pad, e).x.abs();
        worst[i % 2] = worst[i % 2].max(r);
        assert_eq!(e.contact_count, 4, "env {i}");
    }
    println!(
        "standing 5 s: worst |roll| omega_b 0: {:.3e} rad/s, omega_b (0.01, 0, 0): {:.3e} rad/s",
        worst[0], worst[1]
    );
    assert!(worst[0] < 1e-5 && worst[1] < 1e-5, "roll {worst:?}");
}

// ---- determinism, batch size, limits, chunking ----

#[test]
fn gpu_is_deterministic() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let inits = grid_inits(&cfg, 512);
    let n = inits.len();
    let mut a = backend(ctx, &cfg, &inits);
    let mut b = backend(ctx2, &cfg, &inits);
    for k in 0..200u32 {
        let act = tile(open_loop_action(0.8 + f64::from(k) * 0.01), n);
        for g in [&mut a, &mut b] {
            g.set_actions(&act).expect("set_actions");
            g.step(10).expect("step");
        }
    }
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    assert!(sa.envs.iter().any(|e| e.throttle_level > 0.0));
    assert!(sa == sb, "two runs differ");
}

#[test]
fn gpu_env_result_independent_of_batch_size() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let big = grid_inits(&cfg, 1000);
    let act = [1.0f32, 0.8, 0.01, -0.01, 0.0];
    let mut one = backend(ctx, &cfg, &big[..1]);
    let mut many = backend(ctx2, &cfg, &big);
    one.set_actions(&tile(act, 1)).expect("set_actions");
    many.set_actions(&tile(act, 1000)).expect("set_actions");
    for _ in 0..100 {
        one.step(10).expect("step");
        many.step(10).expect("step");
    }
    let (s1, s2) = (
        one.read_state().expect("one"),
        many.read_state().expect("many"),
    );
    assert_eq!(s2.envs.len(), 1000);
    assert!(s1.envs[0].throttle_level > 0.0);
    assert_eq!(s1.envs[0], s2.envs[0]);
}

#[test]
fn gpu_env_count_respects_device_limits() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let max = device_max_envs(&ctx);
    println!("device_max_envs: {max} (MAX_ENVS {MAX_ENVS})");
    assert!(max <= MAX_ENVS);
    assert!(max >= 65536, "max {max}");
    let n = if max < MAX_ENVS {
        max + 1
    } else {
        MAX_ENVS + 1
    };
    assert_eq!(
        validate_env_count(&ctx, n),
        Err(BatchError::EnvCount { n, max })
    );
    assert_eq!(
        validate_env_count(&ctx, 0),
        Err(BatchError::EnvCount { n: 0, max })
    );
    assert_eq!(validate_env_count(&ctx, max), Ok(()));
    assert_eq!(ctx.take_error(), None);
    match GpuBackend::with_context(ctx, &cfg, n) {
        Err(e) => assert_eq!(e, BatchError::EnvCount { n, max }),
        Ok(_) => panic!("{n} envs accepted"),
    }
}

#[test]
fn long_step_is_chunked() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let inits = grid_inits(&cfg, 4096);
    let act = tile(open_loop_action(1.5), inits.len());
    let mut a = backend(ctx, &cfg, &inits);
    let mut b = backend(ctx2, &cfg, &inits);
    a.set_actions(&act).expect("set_actions");
    a.step(500).expect("step 500");
    b.set_actions(&act).expect("set_actions");
    for _ in 0..10 {
        b.step(50).expect("step 50");
    }
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    assert_eq!(a.context().take_error(), None);
    assert_eq!(b.context().take_error(), None);
    assert!(sa.envs.iter().all(|e| e.tick == 500));
    assert!(sa == sb, "step(500) differs from 10 x step(50)");
}

// ---- resets and actions ----

#[test]
fn gpu_reset_mask_isolation() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
    let mut a = GpuBackend::with_context(ctx, &cfg, 4).expect("a");
    let mut b = GpuBackend::with_context(ctx2, &cfg, 4).expect("b");
    let act = tile([1.0, 0.8, 0.0, 0.0, 0.0], 4);
    for g in [&mut a, &mut b] {
        g.set_actions(&act).expect("set_actions");
        for _ in 0..50 {
            g.step(10).expect("step");
        }
    }
    let ic2 = InitialCondition {
        alt_m: 3000.0,
        tilt_deg: 2.0,
        ..landing_ic()
    };
    let inits: Vec<EnvInit> = (0..4)
        .map(|i| init(ic2.clone(), cfg.nominal.clone(), i))
        .collect();
    b.reset_explicit(&[0, 1, 0, 1], &inits).expect("reset");
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    let k = pad.initial_state(&ic2);
    let widen = |x: f64| f64::from(x as f32);
    for i in [0, 2] {
        assert_eq!(sa.envs[i], sb.envs[i], "env {i}");
        assert_eq!(sb.envs[i].episode_id, 1);
        assert_eq!(sb.envs[i].tick, 500);
    }
    for i in [1, 3] {
        let e = &sb.envs[i];
        assert_eq!((e.tick, e.episode_id), (0, 2), "env {i}");
        assert_eq!((e.flags, e.invalid_cmd_count, e.contact_count), (0, 0, 0));
        assert_eq!(e.throttle_level, 0.0);
        assert_eq!(e.gimbal, [0.0, 0.0]);
        assert_eq!(e.pos_enu, [widen(k.pos.x), widen(k.pos.y), widen(k.pos.z)]);
        assert_eq!(e.vel_enu, [widen(k.vel.x), widen(k.vel.y), widen(k.vel.z)]);
        let q = k.q_eb.into_inner();
        assert_eq!(e.q_eb, [widen(q.w), widen(q.i), widen(q.j), widen(q.k)]);
        assert_eq!(e.prop_mass, widen(k.prop_mass));
        assert_ne!(e.pos_enu, sa.envs[i].pos_enu);
    }
    // Without a new `set_actions` the reset envs fly SAFE; the others are
    // untouched.
    for g in [&mut a, &mut b] {
        for _ in 0..30 {
            g.step(10).expect("step");
        }
    }
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    for i in [0, 2] {
        assert_eq!(sa.envs[i], sb.envs[i], "env {i} after reset");
    }
    for i in [1, 3] {
        assert_eq!(sb.envs[i].throttle_level, 0.0, "env {i} not SAFE");
        assert!(sa.envs[i].throttle_level > 0.0);
    }
}

#[test]
fn gpu_nan_actions_sanitized() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let mut g = GpuBackend::with_context(ctx, &cfg, 64).expect("backend");
    g.set_actions(&vec![f32::NAN; 64 * AD])
        .expect("set_actions");
    g.step(10).expect("step");
    let s = g.read_state().expect("read_state");
    for (i, e) in s.envs.iter().enumerate() {
        assert_eq!(e.invalid_cmd_count, 5, "env {i}");
        assert_eq!(e.throttle_level, 0.0, "env {i}");
        assert_eq!(e.flags & FLAG_NONFINITE, 0, "env {i}");
    }
}

#[test]
fn gpu_actions_apply_once_per_set_actions() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let delayed = EnvParams {
        cmd_delay_s: 0.015,
        ..quiet_params(&cfg)
    };

    // NaN actions, set once, stepped twice: counted once.
    let mut g = GpuBackend::with_context(ctx, &cfg, 4).expect("backend");
    g.write_params(&[1; 4], &vec![delayed.clone(); 4])
        .expect("write_params");
    g.set_actions(&[f32::NAN; 4 * AD]).expect("set_actions");
    g.step(10).expect("step");
    g.step(10).expect("step");
    let s = g.read_state().expect("read_state");
    assert!(s.envs.iter().all(|e| e.invalid_cmd_count == 5), "{s:?}");

    // Valid actions with ignition delay 0: the lit tick and the level follow
    // the CPU twin tick by tick (the delay is not restarted by later steps).
    let instant = EnvParams {
        ignition_delay_s: 0.0,
        ..delayed
    };
    let inits: Vec<EnvInit> = (0..4)
        .map(|i| init(landing_ic(), quiet_params(&cfg), i))
        .collect();
    let mut g = backend(ctx2, &cfg, &inits);
    let mut c = twins(&m, &inits);
    g.write_params(&[1; 4], &vec![instant.clone(); 4])
        .expect("write_params");
    for e in &mut c {
        cpu_write_params(&m, e, &instant);
    }
    let a = tile([1.0, 0.8, 0.0, 0.0, 0.0], 4);
    g.set_actions(&a).expect("set_actions");
    cpu_apply(&m, &mut c, &a);
    let (mut lit_gpu, mut lit_cpu) = (None, None);
    for tick in 1..=20u32 {
        g.step(1).expect("step");
        cpu_run(&m, &mut c, 1);
        let s = g.read_state().expect("read_state");
        for (gs, ce) in s.envs.iter().zip(&c) {
            let cl = ce.throttle.level();
            assert!(
                (gs.throttle_level - cl).abs() <= 1e-6,
                "tick {tick}: {} vs {cl}",
                gs.throttle_level
            );
        }
        if lit_gpu.is_none() && s.envs[0].throttle_level > 0.0 {
            lit_gpu = Some(tick);
        }
        if lit_cpu.is_none() && c[0].throttle.level() > 0.0 {
            lit_cpu = Some(tick);
        }
    }
    println!("lit tick: GPU {lit_gpu:?}, CPU {lit_cpu:?}");
    assert_eq!(lit_gpu, Some(16));
    assert_eq!(lit_gpu, lit_cpu);
    let s = g.read_state().expect("read_state");
    assert!(s.envs.iter().all(|e| e.invalid_cmd_count == 0));
}

#[test]
fn gpu_nonfinite_env_isolated() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = common::booster();
    let good = grid_inits(&cfg, 8);
    let mut bad = good.clone();
    bad[3].ic.omega_b = [1e300, 1e300, 0.0];
    let act = tile([1.0, 0.8, 0.02, -0.01, 0.0], 8);
    let mut a = backend(ctx, &cfg, &bad);
    let mut b = backend(ctx2, &cfg, &good);
    let mut flagged = None;
    for tick in 1..=3u32 {
        for g in [&mut a, &mut b] {
            if tick == 1 {
                g.set_actions(&act).expect("set_actions");
            }
            g.step(1).expect("step");
        }
        let s = a.read_state().expect("read_state");
        if flagged.is_none() && s.envs[3].flags & FLAG_NONFINITE != 0 {
            flagged = Some(tick);
        }
    }
    println!("non-finite env flagged at tick {flagged:?}");
    assert!(flagged.is_some());
    for g in [&mut a, &mut b] {
        g.step(1997).expect("step");
    }
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    assert_eq!(sa.envs[3].tick, 2000);
    assert!(sa.envs[3].flags & FLAG_NONFINITE != 0);
    for i in (0..8).filter(|&i| i != 3) {
        assert_eq!(sa.envs[i], sb.envs[i], "env {i}");
        assert_eq!(sa.envs[i].flags & FLAG_NONFINITE, 0);
    }
}

// ---- Piano 5b Task 1: propellant offset and thrust-loss onset ----

/// The ticks at which the constant-burn comparison samples the state.
fn burn_sample_ticks() -> Vec<u32> {
    let mut t = vec![1, 2, 3, 10, 100];
    t.extend((1..=6).map(|k| 1000 * k));
    t
}

#[test]
fn gpu_prop_matches_cpu_over_a_constant_burn() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let thr = [0.6f32, 0.7, 0.8, 1.0];
    let inits: Vec<EnvInit> = (0..thr.len())
        .map(|i| init(landing_ic(), quiet_params(&cfg), i as u64))
        .collect();
    assert_eq!(inits[0].ic.prop_mass_kg, 5830.0);
    let mut g = backend(ctx, &cfg, &inits);
    let mut c = twins(&m, &inits);
    let a: Vec<f32> = thr.iter().flat_map(|&t| [1.0, t, 0.0, 0.0, 0.0]).collect();
    g.set_actions(&a).expect("set_actions");
    cpu_apply(&m, &mut c, &a);
    let mut tick = 0u32;
    let mut worst = 0.0f64;
    for target in burn_sample_ticks() {
        let n = target - tick;
        g.step(n).expect("step");
        cpu_run(&m, &mut c, n);
        tick = target;
        let s = g.read_state().expect("read_state");
        for (i, t) in thr.iter().enumerate() {
            let (gs, cs) = (&s.envs[i], c[i].to_state());
            assert_eq!(gs.tick, tick);
            let dprop = gs.prop_mass - cs.prop_mass;
            let dthr = gs.throttle_level - cs.throttle_level;
            println!(
                "throttle {t} tick {tick:5}: cpu prop {:.6} kg, dprop {dprop:+.3e} kg, dlevel {dthr:+.3e}",
                cs.prop_mass
            );
            worst = worst.max(dprop.abs());
            assert!(
                dprop.abs() <= 1.0e-3,
                "throttle {t} tick {tick}: dprop {dprop:e} kg"
            );
        }
    }
    println!("constant burn: worst |dprop| {worst:.3e} kg");
}

/// The per-tick propellant decrements of ticks `0..ticks` on `backend`, for
/// one env flying a full-throttle burn with `ignition_delay_s = 0`,
/// `throttle_tau_s = 0`, `thrust_loss_factor = 0.5` and the given onset
/// (written with `write_params`).
fn prop_decrements(backend: Backend, onset_s: f64, ticks: u32) -> Option<Vec<f64>> {
    let cfg = common::booster();
    let mut b = match BatchSim::new(&cfg, 1, backend) {
        Ok(b) => b,
        Err(BatchError::NoAdapter(reason)) => {
            if std::env::var("ORB_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("ORB_REQUIRE_GPU=1 but no usable GPU adapter: {reason}");
            }
            println!("SKIP: no GPU adapter ({reason})");
            return None;
        }
        Err(e) => panic!("BatchSim: {e}"),
    };
    let p = quiet_params(&cfg);
    b.reset_explicit(&[1], &[init(landing_ic(), p.clone(), 7)])
        .expect("reset_explicit");
    let p = EnvParams {
        ignition_delay_s: 0.0,
        throttle_tau_s: 0.0,
        thrust_loss_factor: 0.5,
        thrust_loss_onset_s: onset_s,
        ..p
    };
    b.write_params(&[1], &[p]).expect("write_params");
    b.set_actions(&[1.0, 1.0, 0.0, 0.0, 0.0])
        .expect("set_actions");
    let mut prop = b.read_state().expect("read_state").envs[0].prop_mass;
    let mut out = Vec::new();
    for k in 0..ticks {
        b.step(1).expect("step");
        let s = b.read_state().expect("read_state").envs[0].clone();
        assert_eq!(s.tick, k + 1);
        out.push(prop - s.prop_mass);
        prop = s.prop_mass;
    }
    Some(out)
}

#[test]
fn thrust_loss_onset_is_an_integer_tick() {
    assert_eq!(loss_onset_tick(0.0025, 1000), 3);
    assert_eq!(loss_onset_tick(0.003, 1000), 3);
    assert_eq!(loss_onset_tick(0.003 + 1e-10, 1000), 3);
    assert_eq!(loss_onset_tick(0.0, 1000), 0);
    assert_eq!(loss_onset_tick(1.0e9, 1000), u32::MAX);

    // (onset, first halved tick); `None` = never halved.
    let cases = [
        (0.0025, Some(3usize)),
        (0.003, Some(3)),
        (0.003 + 1e-10, Some(3)),
        (1.0e9, None),
    ];
    for backend in [Backend::Cpu, Backend::Gpu] {
        for (onset, first) in cases {
            let Some(d) = prop_decrements(backend, onset, 7) else {
                return;
            };
            println!("{backend:?} onset {onset}: decrements {d:?}");
            // Tick 0 lights at the minimum throttle; ticks 1.. run at full
            // throttle, halved from the onset tick on.
            let full = d[1];
            assert!(full > 0.1, "{backend:?}: no burn ({full})");
            for (k, &dk) in d.iter().enumerate().skip(1) {
                let want = if first.is_some_and(|f| k >= f) {
                    0.5 * full
                } else {
                    full
                };
                assert!(
                    (dk - want).abs() <= 1e-3 * full,
                    "{backend:?} onset {onset} tick {k}: decrement {dk} want {want}"
                );
            }
        }
    }
}
