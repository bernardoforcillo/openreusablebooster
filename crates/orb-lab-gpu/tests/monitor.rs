//! Episode monitor (Task 3b): the integer-tick port of Piano 4's
//! `ContactMonitor`, the truth signal row, freeze on end and the gear lock
//! failure, on both backends.

mod common;

use common::gear_down_action;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::cpu::contact::lowest_point_alt;
use orb_lab_gpu::cpu::dynamics::{CpuEnv, CpuModel, apply_actions, body_state, substep};
use orb_lab_gpu::cpu::monitor::{MonitorInput, MonitorState, MonitorTicks, monitor_update};
use orb_lab_gpu::cpu::obs::signals;
use orb_lab_gpu::layout::{
    ACT_DIM, FLAG_CONTACT, FLAG_GROUND, FLAG_LEG_FAILED_0, FLAG_STRUCTURAL, FLAG_UNLOCKED_TOUCH,
    OBS_DIM, SIG_DIM, SIG_END_REASON, SIG_END_T, SIG_FIRST_CONTACT_T, SIG_FOOT_OFFSET, SIG_POS,
    SIG_PROP, SIG_T, SIG_TILT, SIG_VEL, TICK_NONE,
};
use orb_lab_gpu::{Backend, BatchConfig, BatchSim, EnvInit, EnvParams, EnvState, InitialCondition};

const HZ: u32 = 1000;
const AD: usize = ACT_DIM as usize;
const SD: usize = SIG_DIM as usize;
const OD: usize = OBS_DIM as usize;
const GROUND: u32 = FLAG_GROUND | FLAG_CONTACT;

// ---- CPU monitor ----

fn ticks() -> MonitorTicks {
    MonitorTicks::new(HZ)
}

/// A still, upright, engine-off input at `tick_next`.
fn still(tick_next: u32, flags: u32) -> MonitorInput {
    MonitorInput {
        tick_next,
        flags,
        tilt_rad: 0.01,
        speed_mps: 0.0,
        rate_rad_s: 0.0,
        engine_off: true,
    }
}

/// Feeds `input(t)` for `t = 1..=last` and returns the state and the first
/// tick at which an end reason latched.
fn run(last: u32, input: impl Fn(u32) -> MonitorInput) -> (MonitorState, Option<u32>) {
    let t = ticks();
    let mut s = MonitorState::NEW;
    let mut ended = None;
    for k in 1..=last {
        monitor_update(&mut s, &input(k), &t);
        if ended.is_none() && s.end_reason != 0 {
            ended = Some(k);
        }
    }
    (s, ended)
}

/// Ground from tick 10 on.
fn ground_from_10(k: u32) -> u32 {
    if k >= 10 { GROUND } else { 0 }
}

#[test]
fn monitor_ticks_round_the_sim_core_times() {
    let t = MonitorTicks::new(1000);
    assert_eq!((t.hold, t.timeout), (1000, 15000));
    let t = MonitorTicks::new(400);
    assert_eq!((t.hold, t.timeout), (400, 6000));
    let s = MonitorState::NEW;
    assert_eq!(
        (
            s.first_contact_tick,
            s.still_since_tick,
            s.end_reason,
            s.end_tick
        ),
        (TICK_NONE, TICK_NONE, 0, TICK_NONE)
    );
}

#[test]
fn no_end_before_first_contact() {
    let (s, ended) = run(5000, |k| still(k, 0));
    assert_eq!(ended, None);
    assert_eq!(s.end_reason, 0);
    assert_eq!(s.first_contact_tick, TICK_NONE);
    assert_eq!(s.still_since_tick, TICK_NONE);
}

#[test]
fn settles_only_after_one_second_still() {
    let (s, ended) = run(3000, |k| still(k, ground_from_10(k)));
    assert_eq!(s.first_contact_tick, 10);
    assert_eq!(ended, Some(1010));
    assert_eq!((s.end_reason, s.end_tick), (2, 1010));
}

#[test]
fn motion_restarts_the_settle_clock() {
    let (s, ended) = run(3000, |k| {
        let mut i = still(k, ground_from_10(k));
        if k == 500 {
            i.speed_mps = 0.06;
        }
        i
    });
    assert_eq!(ended, Some(1501));
    assert_eq!((s.end_reason, s.end_tick), (2, 1501));
    // A rate at the threshold is not still either.
    let (s, _) = run(3000, |k| {
        let mut i = still(k, ground_from_10(k));
        if k == 700 {
            i.rate_rad_s = 0.5f64.to_radians();
        }
        i
    });
    assert_eq!((s.end_reason, s.end_tick), (2, 1701));
}

#[test]
fn engine_on_never_settles() {
    let (s, ended) = run(20_000, |k| {
        let mut i = still(k, ground_from_10(k));
        i.engine_off = false;
        i
    });
    assert_eq!(ended, Some(10 + 15_000));
    assert_eq!((s.end_reason, s.end_tick), (6, 15_010));
}

#[test]
fn priorities() {
    // Moving until 14 010, still for the last 1000 ticks: at tick 15 010 the
    // settle hold and the settle timeout are both due.
    let last = 10 + 15_000;
    let case = |flags: u32, tilt: f64| {
        let (s, ended) = run(last, |k| {
            let mut i = still(k, ground_from_10(k));
            if k < last - 1000 {
                i.speed_mps = 1.0;
            }
            if k == last {
                i.flags |= flags;
                i.tilt_rad = tilt;
            }
            i
        });
        assert_eq!(ended, Some(last));
        assert_eq!(s.end_tick, last);
        s.end_reason
    };
    let over = 31f64.to_radians();
    let all = FLAG_LEG_FAILED_0 | FLAG_STRUCTURAL;
    assert_eq!(case(all, over), 4);
    assert_eq!(case(FLAG_STRUCTURAL, over), 5);
    assert_eq!(case(0, over), 3);
    assert_eq!(case(0, 0.01), 2);
    // Without the hold, only the timeout is left.
    let (s, _) = run(last, |k| {
        let mut i = still(k, ground_from_10(k));
        i.speed_mps = 1.0;
        i
    });
    assert_eq!((s.end_reason, s.end_tick), (6, last));
}

#[test]
fn nan_tilt_is_tipped_over() {
    for tilt in [f64::NAN, f64::INFINITY] {
        let (s, ended) = run(100, |k| {
            let mut i = still(k, ground_from_10(k));
            if k == 50 {
                i.tilt_rad = tilt;
            }
            i
        });
        assert_eq!(ended, Some(50), "tilt {tilt}");
        assert_eq!((s.end_reason, s.end_tick), (3, 50));
    }
}

#[test]
fn end_reason_latches() {
    let (s, ended) = run(3000, |k| {
        let mut i = still(k, ground_from_10(k));
        if k > 1500 {
            i.flags |= FLAG_LEG_FAILED_0 | FLAG_STRUCTURAL;
            i.tilt_rad = f64::NAN;
        }
        i
    });
    assert_eq!(ended, Some(1010));
    assert_eq!((s.end_reason, s.end_tick), (2, 1010));
    assert_eq!(s.first_contact_tick, 10);
}

// ---- Backends ----

fn backends() -> Vec<Backend> {
    let mut b = vec![Backend::Cpu];
    if common::gpu().is_some() {
        b.push(Backend::Gpu);
    }
    b
}

fn tile(a: [f32; AD], n: usize) -> Vec<f32> {
    (0..n).flat_map(|_| a).collect()
}

/// The outputs of every env: `(obs, sig)`.
fn outputs(b: &mut BatchSim) -> (Vec<f32>, Vec<f32>) {
    let n = b.n_envs() as usize;
    let mut obs = vec![0.0; n * OD];
    let mut sig = vec![0.0; n * SD];
    b.read_outputs(&mut obs, &mut sig).expect("read_outputs");
    (obs, sig)
}

/// The nominal params with a fault-free, noise-free vehicle.
fn params(cfg: &BatchConfig) -> EnvParams {
    cfg.nominal.clone()
}

const DROP_PROP_KG: f64 = 1500.0;

/// A vertical drop: the foot plane `clearance` m above the ground (with
/// `alt = cg_x + foot_below_nozzle + clearance`), sinking at `vz`, tilted by
/// `tilt_deg` towards the East.
fn drop_init(cfg: &BatchConfig, clearance: f64, vz: f64, tilt_deg: f64, gear_pos: f64) -> EnvInit {
    let p = params(cfg);
    let cg_x = mass_props(&cfg.vehicle, &p, DROP_PROP_KG).cg_x;
    let below = cfg.vehicle.landing_gear.foot_below_nozzle_m;
    EnvInit {
        ic: InitialCondition {
            alt_m: cg_x + below + clearance,
            offset_en_m: [0.0, 0.0],
            vel_enu_mps: [0.0, 0.0, vz],
            tilt_deg,
            tilt_azimuth_deg: 90.0,
            omega_b: [0.0; 3],
            prop_mass_kg: DROP_PROP_KG,
            gear_pos,
        },
        params: p,
        seed: 7,
    }
}

/// A batch of `inits.len()` envs reset to `inits` (episode 2).
fn batch(cfg: &BatchConfig, backend: Backend, inits: &[EnvInit]) -> BatchSim {
    let n = inits.len();
    let mut b = BatchSim::new(cfg, n as u32, backend).expect("batch");
    b.reset_explicit(&vec![1; n], inits)
        .expect("reset_explicit");
    b
}

/// The CPU single-tick reference of `init` (episode 2) with `action`
/// applied once.
fn reference(m: &CpuModel, init: &EnvInit, action: [f32; AD]) -> CpuEnv {
    let mut env = CpuEnv::from_init(m, init, 2);
    apply_actions(m, &mut env, &action);
    env
}

fn signal_row(m: &CpuModel, env: &CpuEnv) -> Vec<f32> {
    let mut row = vec![0.0; SD];
    signals(m, env, &mut row);
    row
}

#[test]
fn gpu_monitor_matches_cpu() {
    if common::gpu().is_none() {
        return;
    }
    let cfg = common::booster();
    let n = 256usize;
    let inits: Vec<EnvInit> = (0..n)
        .map(|i| {
            let clearance = 0.5 + 2.5 * i as f64 / 255.0;
            let vz = -1.0 - 2.0 * (i % 7) as f64 / 6.0;
            let tilt = 3.0 * (i % 5) as f64 / 4.0;
            drop_init(&cfg, clearance, vz, tilt, 1.0)
        })
        .collect();
    let mut g = batch(&cfg, Backend::Gpu, &inits);
    let mut c = batch(&cfg, Backend::Cpu, &inits);
    let a = tile(gear_down_action(0.0), n);
    g.set_actions(&a).expect("gpu actions");
    c.set_actions(&a).expect("cpu actions");
    for _ in 0..150 {
        g.step(20).expect("gpu step");
        c.step(20).expect("cpu step");
    }
    let (_, sg) = outputs(&mut g);
    let (_, sc) = outputs(&mut c);
    let mut counts = [0usize; 7];
    let (mut d_end, mut d_first) = (0.0f64, 0.0f64);
    for i in 0..n {
        let r = |s: &[f32], k: u32| f64::from(s[i * SD + k as usize]);
        let (rg, rc) = (r(&sg, SIG_END_REASON), r(&sc, SIG_END_REASON));
        assert_eq!(rg, rc, "env {i}: end reason gpu {rg} cpu {rc}");
        counts[rc as usize] += 1;
        let de = (r(&sg, SIG_END_T) - r(&sc, SIG_END_T)).abs();
        let df = (r(&sg, SIG_FIRST_CONTACT_T) - r(&sc, SIG_FIRST_CONTACT_T)).abs();
        assert!(de <= 0.02, "env {i}: |d end_t| {de}");
        // One tick, plus the f32 rounding of the two times.
        assert!(df <= 1.0e-3 + 1e-6, "env {i}: |d first_contact_t| {df}");
        assert!(r(&sc, SIG_FIRST_CONTACT_T) > 0.0, "env {i}: no contact");
        d_end = d_end.max(de);
        d_first = d_first.max(df);
    }
    println!(
        "gpu vs cpu monitor over {n} drops: end reasons (index = code) {counts:?}, worst |d end_t| {d_end:.4} s, |d first_contact_t| {d_first:.4} s"
    );
}

#[test]
fn end_reason_latches_inside_a_policy_step() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let init = drop_init(&cfg, 0.31, -1.3, 0.0, 1.0);
    let action = gear_down_action(0.0);
    let mut env = reference(&m, &init, action);
    while env.ev.flags & FLAG_GROUND == 0 {
        substep(&m, &mut env);
        assert!(env.tick < 5000, "no contact");
    }
    let first = env.tick;
    let want = (f64::from(first) / 1000.0) as f32;
    println!(
        "first-contact tick {first} (inside step(20) number {})",
        first.div_ceil(20)
    );
    assert_ne!(first % 20, 0, "the first contact must fall inside a step");
    for backend in backends() {
        let mut b = batch(&cfg, backend, std::slice::from_ref(&init));
        b.set_actions(&action).expect("actions");
        let mut got = -1.0f32;
        for _ in 0..first.div_ceil(20) {
            b.step(20).expect("step");
            got = outputs(&mut b).1[SIG_FIRST_CONTACT_T as usize];
        }
        println!("{backend:?}: SIG_FIRST_CONTACT_T {got} want {want}");
        match backend {
            Backend::Cpu => assert_eq!(got, want),
            _ => assert!((got - want).abs() <= 1.0e-3 + 1e-6, "gpu {got} want {want}"),
        }
        let t = b.read_state().expect("state").envs[0].first_contact_tick;
        assert!(
            (f64::from(t) / 1000.0 - f64::from(got)).abs() <= 1e-6,
            "tick {t} vs {got}"
        );
    }
}

/// A stowed-gear drop at 20 m/s whose lowest point starts 0.05 m above the
/// ground: the structural impact is on tick 3.
fn crash_init(cfg: &BatchConfig, m: &CpuModel) -> EnvInit {
    let mut init = drop_init(cfg, 10.0, -20.0, 0.0, 0.0);
    let env = CpuEnv::from_init(m, &init, 2);
    let low = lowest_point_alt(&m.contact, &body_state(m, &env), 0.0);
    init.ic.alt_m += 0.05 - low;
    init
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

/// The 5a f32 state bounds of a GPU state against its CPU twin.
fn assert_state_close(g: &EnvState, c: &EnvState) {
    let pos = (v3(g.pos_enu) - v3(c.pos_enu)).norm();
    let vel = (v3(g.vel_enu) - v3(c.vel_enu)).norm();
    let att = quat(g.q_eb).angle_to(&quat(c.q_eb));
    let omega = (v3(g.omega_b) - v3(c.omega_b)).norm();
    let prop = (g.prop_mass - c.prop_mass).abs();
    println!(
        "gpu vs cpu frozen state: pos {pos:.3e} vel {vel:.3e} att {att:.3e} omega {omega:.3e} prop {prop:.3e}"
    );
    assert!(pos <= 1.0 && vel <= 0.05 && att <= 8.7e-4 && omega <= 1e-3 && prop <= 1.0);
    assert_eq!(
        (g.flags, g.end_reason, g.end_tick, g.first_contact_tick),
        (c.flags, c.end_reason, c.end_tick, c.first_contact_tick)
    );
}

#[test]
fn freeze_on_end_holds_the_end_tick_state() {
    let mut cfg = common::booster();
    cfg.freeze_on_end = true;
    let m = CpuModel::new(&cfg).expect("model");
    let init = crash_init(&cfg, &m);
    let action = [0.0f32; AD];
    let mut env = reference(&m, &init, action);
    for _ in 0..3 {
        substep(&m, &mut env);
    }
    assert_eq!((env.mon.end_reason, env.mon.end_tick), (5, 3), "reference");
    let want_sig = signal_row(&m, &env);
    let mut want_state = env.to_state();
    want_state.tick = 20;
    for backend in backends() {
        let mut b = batch(&cfg, backend, std::slice::from_ref(&init));
        b.set_actions(&action).expect("actions");
        b.step(20).expect("step");
        let (_, sig) = outputs(&mut b);
        let s = b.read_state().expect("state").envs[0].clone();
        println!(
            "{backend:?}: end reason {} at {} s, t {}",
            sig[SIG_END_REASON as usize], sig[SIG_END_T as usize], sig[SIG_T as usize]
        );
        assert_eq!(sig[SIG_END_REASON as usize], 5.0);
        assert_eq!(sig[SIG_END_T as usize], 0.003f32);
        assert_eq!(sig[SIG_T as usize], 0.020f32);
        assert_eq!(s.tick, 20);
        let cols = |r: &[f32]| {
            let mut v = r[SIG_VEL as usize..SIG_VEL as usize + 3].to_vec();
            v.extend([
                r[SIG_TILT as usize],
                r[SIG_FOOT_OFFSET as usize],
                r[SIG_PROP as usize],
            ]);
            v
        };
        match backend {
            Backend::Cpu => {
                assert_eq!(cols(&sig), cols(&want_sig));
                assert_eq!(s, want_state);
            }
            _ => {
                let (g, c) = (cols(&sig), cols(&want_sig));
                let tol = [0.05, 0.05, 0.05, 8.7e-4, 1.0, 1.0];
                for k in 0..6 {
                    let d = (f64::from(g[k]) - f64::from(c[k])).abs();
                    assert!(
                        d <= tol[k],
                        "signal {k}: gpu {} cpu {} (|d| {d})",
                        g[k],
                        c[k]
                    );
                }
                assert_state_close(&s, &want_state);
            }
        }
        // Without the freeze the physics goes on after the impact.
        let mut free = cfg.clone();
        free.freeze_on_end = false;
        let mut b = batch(&free, backend, std::slice::from_ref(&init));
        b.set_actions(&action).expect("actions");
        b.step(20).expect("step");
        let (_, sig2) = outputs(&mut b);
        assert_eq!(sig2[SIG_END_REASON as usize], 5.0);
        assert_eq!(sig2[SIG_END_T as usize], 0.003f32);
        assert_ne!(
            sig2[SIG_VEL as usize..SIG_VEL as usize + 3],
            sig[SIG_VEL as usize..SIG_VEL as usize + 3],
            "{backend:?}: the unfrozen velocity must move on"
        );
    }
}

#[test]
fn gear_lock_failure_reaches_down_but_never_locks() {
    let cfg = common::booster();
    let mut init = drop_init(&cfg, 22.0, 0.0, 0.0, 0.0);
    init.params.gear_lock_fails = true;
    let action = gear_down_action(0.0);
    for backend in backends() {
        let mut b = batch(&cfg, backend, std::slice::from_ref(&init));
        b.set_actions(&action).expect("actions");
        b.step(2001).expect("step");
        let s = b.read_state().expect("state").envs[0].clone();
        assert_eq!(s.gear_pos, 1.0, "{backend:?}: gear down");
        assert!(s.gear_lock_fails, "{backend:?}: fault read back");
        assert_eq!(s.flags & FLAG_GROUND, 0, "{backend:?}: still in the air");
        let mut steps = 0;
        let sig = loop {
            b.step(20).expect("step");
            let s = b.read_state().expect("state").envs[0].clone();
            assert_eq!(
                s.leg_load_n, [0.0; 4],
                "{backend:?}: an unlocked leg pushed"
            );
            assert_eq!(s.contact_count, 0);
            let (_, sig) = outputs(&mut b);
            if sig[SIG_END_REASON as usize] != 0.0 {
                break sig;
            }
            steps += 1;
            assert!(steps < 200, "{backend:?}: no end");
        };
        let s = b.read_state().expect("state").envs[0].clone();
        println!(
            "{backend:?}: ended {} at {} s, flags {:#x}",
            sig[SIG_END_REASON as usize], sig[SIG_END_T as usize], s.flags
        );
        let want = FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL;
        assert_eq!(s.flags & want, want, "{backend:?}: flags {:#x}", s.flags);
        assert_eq!(sig[SIG_END_REASON as usize], 5.0);
        assert_eq!(s.end_reason, 5);
        assert!(s.gear_lock_fails);
    }
}

#[test]
fn signals_are_noise_free_truth() {
    let cfg = common::booster();
    assert!(cfg.nominal.noise.pos_m > 0.0 && cfg.nominal.noise.vel_mps > 0.0);
    let n = 64usize;
    for backend in backends() {
        let mut b = BatchSim::new(&cfg, n as u32, backend).expect("batch");
        b.set_actions(&tile(common::open_loop_action(1.5), n))
            .expect("actions");
        b.step(100).expect("step");
        let (obs, sig) = outputs(&mut b);
        let s = b.read_state().expect("state");
        let mut worst = 0.0f64;
        let mut noisy = 0usize;
        for (i, e) in s.envs.iter().enumerate() {
            let truth = [e.pos_enu, e.vel_enu].concat();
            for (k, &x) in truth.iter().enumerate() {
                let got = f64::from(sig[i * SD + SIG_POS as usize + k]);
                let rel = (got - x).abs() / x.abs().max(1.0);
                worst = worst.max(rel);
                assert!(rel <= 1e-6, "{backend:?} env {i} col {k}: {got} vs {x}");
                if obs[i * OD + k] != sig[i * SD + SIG_POS as usize + k] {
                    noisy += 1;
                }
            }
            // Times are `tick / hz` rounded once to f32 on both backends.
            let t = sig[i * SD + SIG_T as usize];
            assert_eq!(
                t,
                (f64::from(e.tick) / 1000.0) as f32,
                "{backend:?} env {i}"
            );
        }
        println!("{backend:?}: worst relative truth error {worst:.3e}, {noisy} noisy obs elements");
        assert!(noisy > n * 5, "{backend:?}: the obs must stay noisy");
    }
}
