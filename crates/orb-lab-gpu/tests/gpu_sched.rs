//! Piano 5b-perf Task 3: split scheduling. A classify kernel lists the envs
//! that may need contact sub-steps at the front of one ordered step dispatch
//! (Decisions 2-4). The list only chooses which thread runs which env, so
//! every per-env result must be bit-identical with the split on or off.

mod common;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::cpu::contact::{BodyState, ContactModel, lowest_intact_foot_alt};
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::gpu::backend::{
    GpuBackend, device_max_envs, split_dispatch_groups, step_layout_bindings,
};
use orb_lab_gpu::layout::{ACT_DIM, FLAG_NONFINITE, OBS_DIM, SIG_DIM};
use orb_lab_gpu::{BatchConfig, BatchState, EnvInit, EnvState, InitialCondition};

/// One action row: engine on, throttle, gimbal pitch and yaw, gear deploy.
type Act = [f32; 5];

/// Engine off, gear deployed (Task 1's `contact` case).
const CONTACT_ACT: Act = [0.0, 0.0, 0.0, 0.0, 1.0];
/// A 0.6 throttle burn with the gear commanded down (Task 1's `approach`).
const FLIGHT_ACT: Act = [1.0, 0.6, 0.0, 0.0, 1.0];
/// A 0.6 throttle burn with the gear commanded up.
const STOWED_ACT: Act = [1.0, 0.6, 0.0, 0.0, 0.0];

/// An init with the lowest foot (of a deployed gear, upright) `feet_m`
/// above the ground, as Task 1's `stage_gate.rs` builds it.
fn init(cfg: &BatchConfig, i: u32, feet_m: f64, descent: f64, gear_pos: f64) -> EnvInit {
    let prop = 4500.0;
    let params = cfg.nominal.clone();
    let cg_x = mass_props(&cfg.vehicle, &params, prop).cg_x;
    let below = cfg.vehicle.landing_gear.foot_below_nozzle_m;
    EnvInit {
        ic: InitialCondition {
            alt_m: cg_x + below + feet_m,
            offset_en_m: [0.0, 0.0],
            vel_enu_mps: [0.0, 0.0, -descent],
            tilt_deg: 2.0 * f64::from(i % 5) / 4.0,
            tilt_azimuth_deg: 90.0,
            omega_b: [0.0; 3],
            prop_mass_kg: prop,
            gear_pos,
        },
        params,
        seed: cfg.seed.wrapping_add(u64::from(i)),
    }
}

/// Task 1's contact init: feet at 0.3 m, 1 m/s descent, gear locked.
fn contact(cfg: &BatchConfig, i: u32) -> (EnvInit, Act) {
    (init(cfg, i, 0.3, 1.0, 1.0), CONTACT_ACT)
}

/// Flight at 3000 m, 0-30 m/s descent, the gear stowed at the start and
/// commanded down (`gear_on`) or up.
fn flight(cfg: &BatchConfig, i: u32, n: u32, gear_on: bool) -> (EnvInit, Act) {
    let t = f64::from(i) / f64::from(n.max(2) - 1);
    let act = if gear_on { FLIGHT_ACT } else { STOWED_ACT };
    (init(cfg, i, 3000.0, 30.0 * t, 0.0), act)
}

#[derive(Clone, Copy)]
enum Mix {
    /// Even ids contact, odd ids flight with the gear commanded down.
    Mixed,
    AllContact,
    AllStowed,
}

struct Case {
    name: &'static str,
    n: u32,
    mix: Mix,
    decimation: u32,
    /// `cfg.freeze_on_end`: on for `mixed_decimation_120`, whose contact
    /// envs settle and freeze mid-run, so the listed set changes between
    /// chunks (a stale listed flag would then skip a frozen env's tick).
    freeze_on_end: bool,
}

const CASES: [Case; 5] = [
    Case {
        name: "mixed",
        n: 4096,
        mix: Mix::Mixed,
        decimation: 20,
        freeze_on_end: false,
    },
    Case {
        name: "mixed_decimation_120",
        n: 4096,
        mix: Mix::Mixed,
        decimation: 120,
        freeze_on_end: true,
    },
    Case {
        name: "all_contact",
        n: 4096,
        mix: Mix::AllContact,
        decimation: 20,
        freeze_on_end: false,
    },
    Case {
        name: "all_stowed",
        n: 4096,
        mix: Mix::AllStowed,
        decimation: 20,
        freeze_on_end: false,
    },
    Case {
        name: "n_1000",
        n: 1000,
        mix: Mix::Mixed,
        decimation: 20,
        freeze_on_end: false,
    },
];

fn case_rows(cfg: &BatchConfig, c: &Case) -> (Vec<EnvInit>, Vec<f32>) {
    let rows: Vec<(EnvInit, Act)> = (0..c.n)
        .map(|i| match c.mix {
            Mix::Mixed if i % 2 == 0 => contact(cfg, i),
            Mix::Mixed => flight(cfg, i, c.n, true),
            Mix::AllContact => contact(cfg, i),
            Mix::AllStowed => flight(cfg, i, c.n, false),
        })
        .collect();
    let acts = rows.iter().flat_map(|r| r.1).collect();
    (rows.into_iter().map(|r| r.0).collect(), acts)
}

fn env_bits(e: &EnvState) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    let mut f = |x: &[f64]| v.extend(x.iter().map(|y| y.to_bits()));
    f(&e.pos_enu);
    f(&e.vel_enu);
    f(&e.q_eb);
    f(&e.omega_b);
    f(&[e.prop_mass, e.throttle_level]);
    f(&e.gimbal);
    f(&[e.gear_pos]);
    f(&e.spec_force_b);
    f(&e.leg_load_n);
    f(&e.touchdown);
    f(&[e.mdot_last]);
    v.extend(
        [
            e.tick,
            e.episode_id,
            e.flags,
            e.contact_count,
            e.invalid_cmd_count,
            e.first_contact_tick,
            e.still_since_tick,
            e.end_reason,
            e.end_tick,
            e.loss_onset_tick,
            u32::from(e.gear_lock_fails),
        ]
        .map(u64::from),
    );
    v
}

const POLICY_STEPS: usize = 30;

struct Trace {
    states: Vec<BatchState>,
    outs: Vec<(Vec<f32>, Vec<f32>)>,
    split_active: bool,
    /// Listed envs of the last classify of each policy step (split only).
    listed: Vec<u32>,
}

fn run_case(c: &Case, split: bool) -> Trace {
    let mut cfg = common::booster();
    cfg.kernel.split_schedule = split;
    cfg.freeze_on_end = c.freeze_on_end;
    let mut b = GpuBackend::new(&cfg, c.n).expect("GpuBackend::new");
    let (inits, acts) = case_rows(&cfg, c);
    assert_eq!(acts.len(), (c.n * ACT_DIM) as usize);
    b.reset_explicit(&vec![1; c.n as usize], &inits)
        .expect("reset_explicit");
    let mut tr = Trace {
        states: Vec::new(),
        outs: Vec::new(),
        split_active: b.split_active(),
        listed: Vec::new(),
    };
    for _ in 0..POLICY_STEPS {
        b.set_actions(&acts).expect("set_actions");
        b.step(c.decimation).expect("step");
        tr.states.push(b.read_state().expect("read_state"));
        let mut obs = vec![0.0f32; (c.n * OBS_DIM) as usize];
        let mut sig = vec![0.0f32; (c.n * SIG_DIM) as usize];
        b.read_outputs(&mut obs, &mut sig).expect("read_outputs");
        tr.outs.push((obs, sig));
        if tr.split_active {
            tr.listed.push(b.debug_sched().expect("debug_sched").0);
        }
    }
    assert!(b.context().take_error().is_none(), "device error");
    tr
}

fn assert_bit_identical(case: &str, a: &Trace, b: &Trace, what: (&str, &str)) {
    for (k, (sa, sb)) in a.states.iter().zip(&b.states).enumerate() {
        for (e, (x, y)) in sa.envs.iter().zip(&sb.envs).enumerate() {
            let (bx, by) = (env_bits(x), env_bits(y));
            if let Some(w) = (0..bx.len()).find(|&w| bx[w] != by[w]) {
                panic!(
                    "{case}: policy step {k}, env {e}: state word {w} differs \
                     ({} {:#x}, {} {:#x})",
                    what.0, bx[w], what.1, by[w]
                );
            }
        }
        let ((oa, ga), (ob, gb)) = (&a.outs[k], &b.outs[k]);
        for (name, x, y) in [("obs", oa, ob), ("sig", ga, gb)] {
            if let Some(i) = (0..x.len()).find(|&i| x[i].to_bits() != y[i].to_bits()) {
                panic!(
                    "{case}: policy step {k}: {name}[{i}] differs ({} {:e}, {} {:e})",
                    what.0, x[i], what.1, y[i]
                );
            }
        }
    }
    assert_eq!(a.states.len(), POLICY_STEPS);
    assert_eq!(b.states.len(), POLICY_STEPS);
}

#[test]
fn split_schedule_is_bit_identical() {
    if common::gpu().is_none() {
        return;
    }
    for c in &CASES {
        let on = run_case(c, true);
        let off = run_case(c, false);
        assert!(on.split_active, "{}: split not active", c.name);
        assert!(!off.split_active, "{}: split active while off", c.name);
        assert_bit_identical(c.name, &on, &off, ("split on", "split off"));
        let last = &on.states.last().expect("states").envs;
        let touched = last
            .iter()
            .filter(|e| e.first_contact_tick != orb_lab_gpu::layout::TICK_NONE)
            .count();
        let ended = last.iter().filter(|e| e.end_reason != 0).count();
        println!(
            "{}: n {} x {} ticks, bit-identical over {POLICY_STEPS} policy steps; \
             listed per step min {:?} max {:?}; {touched} envs touched the ground, \
             {ended} ended (freeze_on_end {})",
            c.name,
            c.n,
            c.decimation,
            on.listed.iter().min(),
            on.listed.iter().max(),
            c.freeze_on_end
        );
        match c.mix {
            Mix::AllStowed => assert!(on.listed.iter().all(|&l| l == 0), "{:?}", on.listed),
            _ => assert!(
                on.listed.iter().any(|&l| l > 0),
                "{}: nothing listed",
                c.name
            ),
        }
        if c.freeze_on_end {
            // The listed set must change mid-run for this case to guard the
            // unconditional flag store.
            let (lo, hi) = (on.listed.iter().min(), on.listed.iter().max());
            assert!(lo < hi, "{}: the listed count never changed", c.name);
        }
    }
}

#[test]
fn split_schedule_is_deterministic() {
    if common::gpu().is_none() {
        return;
    }
    let c = &CASES[0];
    let a = run_case(c, true);
    let b = run_case(c, true);
    assert_bit_identical(c.name, &a, &b, ("run 1", "run 2"));
    assert_eq!(a.listed, b.listed);
}

/// The host's lowest intact foot of `e` (its own gear position and failed
/// legs), from the widened state.
fn foot_alt(m: &ContactModel, cfg: &BatchConfig, pad: &PadFrame, e: &EnvState) -> f64 {
    let q = e.q_eb;
    let s = BodyState {
        pad,
        pos: Vector3::from(e.pos_enu),
        vel: Vector3::from(e.vel_enu),
        q_eb: UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3])),
        omega_rel_b: Vector3::zeros(),
        cg_x: mass_props(&cfg.vehicle, &cfg.nominal, e.prop_mass).cg_x,
    };
    lowest_intact_foot_alt(m, &s, e.gear_pos, e.flags)
}

#[test]
fn classify_lists_every_env_that_ends_near() {
    if common::gpu().is_none() {
        return;
    }
    const N: u32 = 4096;
    let mut cfg = common::booster();
    cfg.freeze_on_end = true;
    cfg.kernel.split_schedule = true;
    let mut b = GpuBackend::new(&cfg, N).expect("GpuBackend::new");
    assert!(b.split_active());
    // A 64 x 64 grid: feet 0.5-60 m by descent 0-60 m/s, gear locked.
    let inits: Vec<EnvInit> = (0..N)
        .map(|i| {
            let feet = 0.5 + 59.5 * f64::from(i % 64) / 63.0;
            let descent = 60.0 * f64::from(i / 64) / 63.0;
            init(&cfg, i, feet, descent, 1.0)
        })
        .collect();
    b.reset_explicit(&vec![1; N as usize], &inits)
        .expect("reset_explicit");
    let acts: Vec<f32> = (0..N).flat_map(|_| FLIGHT_ACT).collect();
    let m = ContactModel::new(&cfg);
    let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
    let mut near = 0usize;
    let mut listed_total = 0u64;
    for k in 0..40 {
        let before = b.read_state().expect("read_state");
        // The command bit is not part of `EnvState`; every env starts with
        // the gear locked and keeps it commanded down, so `gear_pos > 0` is
        // the whole gear clause here.
        let eligible: Vec<bool> = before
            .envs
            .iter()
            .map(|e| e.end_reason == 0 && e.flags & FLAG_NONFINITE == 0 && e.gear_pos > 0.0)
            .collect();
        b.set_actions(&acts).expect("set_actions");
        b.step(20).expect("step");
        let after = b.read_state().expect("read_state");
        let (count, listed) = b.debug_sched().expect("debug_sched");
        assert_eq!(listed.len(), N as usize);
        assert!(listed.iter().all(|&f| f <= 1), "step {k}: flag above 1");
        let ones = listed.iter().filter(|&&f| f == 1).count();
        assert_eq!(ones, count as usize, "step {k}: flags vs count");
        listed_total += u64::from(count);
        for (e, s) in after.envs.iter().enumerate() {
            if !eligible[e] {
                continue;
            }
            let low = foot_alt(&m, &cfg, &pad, s);
            if low < 1.0 {
                near += 1;
                assert_eq!(
                    listed[e], 1,
                    "step {k}: env {e} ended with its lowest foot at {low} m but was not listed"
                );
            }
        }
    }
    println!("eligible env-steps that ended near: {near}; listed env-steps: {listed_total}");
    assert!(near >= 100, "only {near} eligible env-steps ended near");
    assert!(b.context().take_error().is_none(), "device error");
}

#[test]
fn step_layout_fits_the_storage_floor() {
    let l = step_layout_bindings();
    let storage = l.iter().filter(|b| b.1).count();
    println!("step layout {l:?}: {storage} storage buffers");
    assert!(storage <= 8, "{storage} storage buffers");
    let has = |b: u32| l.iter().any(|x| x.0 == b);
    assert!(has(13), "no sched binding");
    assert!(!has(7) && !has(8), "reset inputs bound");
}

#[test]
fn split_dispatch_groups_values() {
    let lim = 65535;
    assert_eq!(split_dispatch_groups(1000, lim), Some(32));
    assert_eq!(split_dispatch_groups(64, lim), Some(2));
    assert_eq!(split_dispatch_groups(65, lim), Some(4));
    assert_eq!(split_dispatch_groups(65536, lim), Some(2048));
    assert_eq!(split_dispatch_groups(2_097_088, lim), Some(65534));
    assert_eq!(split_dispatch_groups(2_097_089, lim), None);
    assert_eq!(split_dispatch_groups(4_194_240, lim), None);
}

#[test]
fn split_turns_off_above_the_dispatch_limit() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = common::booster();
    assert!(cfg.kernel.split_schedule);
    let small = GpuBackend::new(&cfg, 1000).expect("n = 1000");
    assert!(small.split_active());
    drop(small);
    const BIG: u32 = 2_097_089;
    let max = device_max_envs(&ctx);
    if max < BIG {
        println!("SKIP: device_max_envs {max}");
        return;
    }
    let mut b = GpuBackend::with_context(ctx, &cfg, BIG).expect("n = 2,097,089");
    assert!(!b.split_active());
    let acts: Vec<f32> = (0..BIG).flat_map(|_| FLIGHT_ACT).collect();
    b.set_actions(&acts).expect("set_actions");
    b.step(20).expect("step");
    b.sync().expect("sync");
    assert!(b.context().take_error().is_none(), "device error");
    println!("n {BIG}: split off, one policy step of 20 ticks ran");
}
