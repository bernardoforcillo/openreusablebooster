//! Piano 5b-perf Task 1: the stage contact gate. Foot contact in the four
//! RK4 stages is skipped when a speed and spin bound proves it exactly zero
//! (Decision 5). These tests check the bound's pieces, its premise (contact
//! is exactly +0.0 above the ground) and that the gate changes no bit of the
//! state or of the outputs on either backend.

mod common;

use nalgebra::{Matrix3, Rotation3, Unit, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::cpu::contact::{
    BodyState, ContactModel, foot_lever_max_m, gear_contact_locked, lowest_intact_foot_alt,
};
use orb_lab_gpu::cpu::dynamics::{STAGE_GATE_SLACK_M, stage_gate_margin_m};
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::layout::{OBS_DIM, SIG_DIM};
use orb_lab_gpu::rng::{key_from_seed, philox4x32_10, u01};
use orb_lab_gpu::{
    Backend, BatchConfig, BatchSim, BatchState, EnvInit, EnvState, InitialCondition, KernelOpts,
};
use sim_models::vehicle::LEGS;

#[test]
fn stage_gate_margin_values() {
    assert_eq!(STAGE_GATE_SLACK_M, 0.01);
    assert_eq!(stage_gate_margin_m(0.0, 0.0, 20.0, 1e-3), 0.01);
    let m = stage_gate_margin_m(300.0, 2.0, 20.0, 1e-3);
    let want = 2e-3 * (300.0 + 40.0) + 0.01;
    assert!((m - want).abs() <= 1e-12, "margin {m} != {want}");
}

#[test]
fn kernel_opts_default_on() {
    let k = KernelOpts::default();
    assert!(k.stage_contact_gate);
    assert!(k.split_schedule);
    assert_eq!(common::booster().kernel, k);
}

#[test]
fn foot_lever_covers_every_foot() {
    let cfg = common::booster();
    let m = ContactModel::new(&cfg);
    let lever = foot_lever_max_m(&m);
    println!("foot_lever_max_m = {lever:.4} m");
    assert!(lever < 60.0, "lever {lever} >= 60");
    for prop in [0.0, 5830.0] {
        let cg_x = mass_props(&cfg.vehicle, &cfg.nominal, prop).cg_x;
        let cg = Vector3::new(cg_x, 0.0, 0.0);
        for gear_pos in [0.0, 0.5, 1.0] {
            for k in 0..LEGS {
                let d = (m.gear.foot_body(k, gear_pos) - cg).norm();
                assert!(
                    lever >= d,
                    "lever {lever} < {d} (prop {prop}, gear {gear_pos}, leg {k})"
                );
            }
        }
    }
}

/// Body x = Up, y = East, z = North.
fn q_upright() -> UnitQuaternion<f64> {
    let (e, n, u) = (Vector3::x(), Vector3::y(), Vector3::z());
    UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::from_columns(
        &[u, e, n],
    )))
}

/// The premise of Decision 5: above the ground, a locked gear's contact is
/// exactly positive zero, so a skipped evaluation adds the same bits.
#[test]
fn gear_contact_is_zero_above_the_ground() {
    let cfg = common::booster();
    let m = ContactModel::new(&cfg);
    let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
    let key = key_from_seed(11);
    let z = 0.0f64.to_bits();
    let mut lowest = f64::INFINITY;
    for i in 0..10_000u32 {
        let w0 = philox4x32_10([i, 0, 0, 0], key).map(|x| f64::from(u01(x)));
        let w1 = philox4x32_10([i, 1, 0, 0], key).map(|x| f64::from(u01(x)));
        let w2 = philox4x32_10([i, 2, 0, 0], key).map(|x| f64::from(u01(x)));
        let tau = std::f64::consts::TAU;
        // Target lowest-foot altitude in (1e-6, 5].
        let target = 1e-6 + (5.0 - 1e-6) * (1.0 - w0[0]);
        let tilt = 30f64.to_radians() * w0[1];
        let az = tau * w0[2];
        let axis = Unit::new_normalize(Vector3::new(az.cos(), az.sin(), 0.0));
        let q = UnitQuaternion::from_axis_angle(&axis, tilt) * q_upright();
        let dir = |a: f64, b: f64| {
            let cz = 2.0 * a - 1.0;
            let s = (1.0 - cz * cz).max(0.0).sqrt();
            Vector3::new(s * (tau * b).cos(), s * (tau * b).sin(), cz)
        };
        let vel = dir(w0[3], w1[0]) * (350.0 * w1[1]);
        let omega = dir(w1[2], w1[3]) * (2.0 * w2[0]);
        let prop = 5830.0 * w2[1];
        let cg_x = mass_props(&cfg.vehicle, &cfg.nominal, prop).cg_x;
        let mut s = BodyState {
            pad: &pad,
            pos: Vector3::new(0.0, 0.0, 30.0),
            vel,
            q_eb: q,
            omega_rel_b: omega,
            cg_x,
        };
        // Shift the CG up so the lowest foot sits at the target altitude.
        for _ in 0..3 {
            let low = lowest_intact_foot_alt(&m, &s, 1.0, 0);
            s.pos.z += target - low;
        }
        let low = lowest_intact_foot_alt(&m, &s, 1.0, 0);
        assert!(
            low > 0.0,
            "state {i}: lowest foot {low} not above the ground"
        );
        lowest = lowest.min(low);
        let c = gear_contact_locked(&m, &s, true, 0);
        assert_eq!(c.n_contact, 0, "state {i}");
        for x in c
            .f_enu
            .iter()
            .chain(c.t_b.iter())
            .chain(c.leg_load_n.iter())
        {
            assert_eq!(x.to_bits(), z, "state {i}: contact {x:e} is not +0.0");
        }
    }
    println!("lowest foot over 10000 states: {lowest:e} m");
}

/// One action row: engine on, throttle, gimbal pitch and yaw, gear deploy.
type Act = [f32; 5];

struct Case {
    name: &'static str,
    inits: Vec<EnvInit>,
    action: Act,
}

const N: u32 = 64;

fn init(cfg: &BatchConfig, i: u32, feet_m: f64, vel: [f64; 3], omega: [f64; 3]) -> EnvInit {
    let prop = 4500.0;
    let params = cfg.nominal.clone();
    let cg_x = mass_props(&cfg.vehicle, &params, prop).cg_x;
    let below = cfg.vehicle.landing_gear.foot_below_nozzle_m;
    EnvInit {
        ic: InitialCondition {
            alt_m: cg_x + below + feet_m,
            offset_en_m: [0.0, 0.0],
            vel_enu_mps: vel,
            tilt_deg: 2.0 * f64::from(i % 5) / 4.0,
            tilt_azimuth_deg: 90.0,
            omega_b: omega,
            prop_mass_kg: prop,
            gear_pos: 1.0,
        },
        params,
        seed: cfg.seed.wrapping_add(u64::from(i)),
    }
}

fn cases(cfg: &BatchConfig) -> Vec<Case> {
    let t = |i: u32| f64::from(i) / f64::from(N - 1);
    vec![
        Case {
            name: "approach",
            inits: (0..N)
                .map(|i| {
                    init(
                        cfg,
                        i,
                        0.3 + 39.7 * t(i),
                        [0.0, 0.0, -30.0 * t(i)],
                        [0.0; 3],
                    )
                })
                .collect(),
            action: [1.0, 0.6, 0.0, 0.0, 1.0],
        },
        Case {
            name: "contact",
            inits: (0..N)
                .map(|i| init(cfg, i, 0.3, [0.0, 0.0, -1.0], [0.0; 3]))
                .collect(),
            action: [0.0, 0.0, 0.0, 0.0, 1.0],
        },
        Case {
            name: "fast_near_gate",
            inits: (0..N)
                .map(|i| {
                    // |ω| = 2 rad/s about a horizontal body axis (body x is
                    // the long axis).
                    let a = std::f64::consts::TAU * t(i);
                    let w = [0.0, 2.0 * a.cos(), 2.0 * a.sin()];
                    init(cfg, i, 1.0 + 0.5 * t(i), [0.0, 0.0, -300.0], w)
                })
                .collect(),
            action: [0.0, 0.0, 0.0, 0.0, 1.0],
        },
        // As `fast_near_gate`, but from feet at 1.0-4.0 m: at 300 m/s and
        // 2 rad/s the gate's threshold is about 1.8 m, so most envs start
        // gated and cross the threshold within a few ticks.
        Case {
            name: "fast_across_gate",
            inits: (0..N)
                .map(|i| {
                    let a = std::f64::consts::TAU * t(i);
                    let w = [0.0, 2.0 * a.cos(), 2.0 * a.sin()];
                    init(cfg, i, 1.0 + 3.0 * t(i), [0.0, 0.0, -300.0], w)
                })
                .collect(),
            action: [0.0, 0.0, 0.0, 0.0, 1.0],
        },
    ]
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

const FIELDS: [&str; 22] = [
    "pos_enu",
    "vel_enu",
    "q_eb",
    "omega_b",
    "prop_mass/throttle_level",
    "gimbal",
    "gear_pos",
    "spec_force_b",
    "leg_load_n",
    "touchdown",
    "mdot_last",
    "tick",
    "episode_id",
    "flags",
    "contact_count",
    "invalid_cmd_count",
    "first_contact_tick",
    "still_since_tick",
    "end_reason",
    "end_tick",
    "loss_onset_tick",
    "gear_lock_fails",
];

/// Field name of word `w` of `env_bits`.
fn field_of(w: usize) -> &'static str {
    let lens = [
        3, 3, 4, 3, 2, 2, 1, 3, 4, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ];
    let mut acc = 0;
    for (k, l) in lens.iter().enumerate() {
        acc += l;
        if w < acc {
            return FIELDS[k];
        }
    }
    "?"
}

struct Trace {
    states: Vec<BatchState>,
    outs: Vec<(Vec<f32>, Vec<f32>)>,
}

const POLICY_STEPS: usize = 50;
const TICKS: u32 = 20;

fn run_case(cfg: &BatchConfig, backend: Backend, case: &Case) -> Trace {
    let mut sim = BatchSim::new(cfg, N, backend).expect("BatchSim::new");
    sim.reset_explicit(&vec![1; N as usize], &case.inits)
        .expect("reset_explicit");
    let acts: Vec<f32> = (0..N).flat_map(|_| case.action).collect();
    let mut tr = Trace {
        states: Vec::new(),
        outs: Vec::new(),
    };
    for _ in 0..POLICY_STEPS {
        sim.set_actions(&acts).expect("set_actions");
        sim.step(TICKS).expect("step");
        tr.states.push(sim.read_state().expect("read_state"));
        let mut obs = vec![0.0f32; (N * OBS_DIM) as usize];
        let mut sig = vec![0.0f32; (N * SIG_DIM) as usize];
        sim.read_outputs(&mut obs, &mut sig).expect("read_outputs");
        tr.outs.push((obs, sig));
    }
    tr
}

fn assert_bit_identical(case: &str, on: &Trace, off: &Trace) {
    for (k, (a, b)) in on.states.iter().zip(&off.states).enumerate() {
        for (e, (x, y)) in a.envs.iter().zip(&b.envs).enumerate() {
            let (bx, by) = (env_bits(x), env_bits(y));
            if let Some(w) = (0..bx.len()).find(|&w| bx[w] != by[w]) {
                panic!(
                    "{case}: policy step {k}, env {e}: state field {} differs \
                     (gate on {:#x}, off {:#x})",
                    field_of(w),
                    bx[w],
                    by[w]
                );
            }
        }
        let ((oa, sa), (ob, sb)) = (&on.outs[k], &off.outs[k]);
        for (what, x, y) in [("obs", oa, ob), ("sig", sa, sb)] {
            if let Some(i) = (0..x.len()).find(|&i| x[i].to_bits() != y[i].to_bits()) {
                panic!(
                    "{case}: policy step {k}: {what}[{i}] differs (gate on {:e}, off {:e})",
                    x[i], y[i]
                );
            }
        }
    }
}

/// Envs that touched the ground, the max contact count and the lowest
/// first-contact tick, so the log shows the cases reach contact.
fn census(tr: &Trace) -> (usize, u32) {
    let last = tr.states.last().expect("states");
    let touched = last
        .envs
        .iter()
        .filter(|e| e.first_contact_tick != orb_lab_gpu::layout::TICK_NONE)
        .count();
    let max_c = tr
        .states
        .iter()
        .flat_map(|s| s.envs.iter().map(|e| e.contact_count))
        .max()
        .unwrap_or(0);
    (touched, max_c)
}

fn gate_bit_identity(backend: Backend) {
    let base = common::booster();
    for case in cases(&base) {
        let mut on = base.clone();
        on.kernel.stage_contact_gate = true;
        let mut off = base.clone();
        off.kernel.stage_contact_gate = false;
        let a = run_case(&on, backend, &case);
        let b = run_case(&off, backend, &case);
        assert_bit_identical(case.name, &a, &b);
        let (touched, max_c) = census(&a);
        println!(
            "{:?} {}: bit-identical over {POLICY_STEPS} x {TICKS} ticks; \
             {touched}/{N} envs touched the ground, max contact count {max_c}",
            backend, case.name
        );
        assert!(touched > 0, "{}: no env reached the ground", case.name);
    }
}

#[test]
fn stage_gate_is_bit_identical_cpu() {
    gate_bit_identity(Backend::Cpu);
}

#[test]
fn stage_gate_is_bit_identical_gpu() {
    if common::gpu().is_none() {
        return;
    }
    gate_bit_identity(Backend::Gpu);
}
