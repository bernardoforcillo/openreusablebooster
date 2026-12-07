//! Randomized cross-validation against `sim-core`, the reference (spec
//! decision 1): the f64 CPU twin and the f32 GPU simulator fly the same
//! sampled initial conditions and wind as `sim_core::Simulation` with the
//! same open-loop schedule. Compared: the state at the end of the burn
//! (t = 6 s) and Piano 4's first-contact state (`TouchdownState`).

mod common;

use common::{ReplayFsw, xval_action};
use nalgebra::{UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::cpu::contact::{BodyState, lowest_point_alt};
use orb_lab_gpu::cpu::dynamics::{CpuEnv, CpuModel, apply_actions, substep};
use orb_lab_gpu::cpu::env::earth_rate_body;
use orb_lab_gpu::cpu::reset::sample_init;
use orb_lab_gpu::gpu::backend::GpuBackend;
use orb_lab_gpu::layout::FLAG_GROUND;
use orb_lab_gpu::rng::key_from_seed;
use orb_lab_gpu::{BatchConfig, EnvInit, EnvParams, EnvState, Randomization};
use rayon::prelude::*;
use sim_core::{EndReason, Simulation, TouchdownState};

/// End of the burn of `xval_action`, ticks at 1 kHz.
const HORIZON_TICK: u32 = 6000;
/// Upper bound of a run, ticks (the reference runs for 60 s).
const MAX_TICKS: u32 = 60_000;
/// Below this lowest-point altitude the GPU advances one tick per call.
const NEAR_GROUND_M: f64 = 20.0;
/// Farther than this from the CG no probe or foot exists (vehicle length
/// 41.2 m, foot radius 9 m), so a CG altitude above `NEAR_GROUND_M` plus
/// this margin is far from the ground without evaluating every point.
const POINT_REACH_M: f64 = 60.0;

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]))
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

/// The cross-validation config: offsets up to 1 km, horizontal speed up to
/// 20 m/s and wind up to 10 m/s; the vehicle stays nominal so that
/// `sim-core` flies the same vehicle.
fn xval_config() -> BatchConfig {
    let mut cfg = common::booster();
    cfg.envelope.offset_radius_m = 1000.0;
    cfg.envelope.horiz_speed_max_mps = 20.0;
    cfg.randomization = Randomization {
        wind_max_mps: 10.0,
        ..Randomization::default()
    };
    cfg
}

/// The contact-model view of a widened state with the given params.
fn body<'a>(m: &'a CpuModel, s: &EnvState, p: &EnvParams) -> BodyState<'a> {
    let q = quat(s.q_eb);
    BodyState {
        pad: &m.pad,
        pos: v3(s.pos_enu),
        vel: v3(s.vel_enu),
        q_eb: q,
        omega_rel_b: v3(s.omega_b) - earth_rate_body(&m.pad, &q),
        cg_x: mass_props(&m.cfg.vehicle, p, s.prop_mass).cg_x,
    }
}

/// Lowest altitude over the feet and the structural probes.
fn low_alt(m: &CpuModel, s: &EnvState, p: &EnvParams) -> f64 {
    lowest_point_alt(&m.contact, &body(m, s, p), s.gear_pos)
}

/// First-contact metrics in `TouchdownState` terms.
#[derive(Debug, Clone, Copy)]
struct Touch {
    t: f64,
    vel: Vector3<f64>,
    tilt_deg: f64,
    offset_m: f64,
    prop: f64,
}

/// Piano 4's first contact: the states before and at the first
/// `FLAG_GROUND` tick, interpolated with `f = a0 / (a0 − a1)` on the
/// lowest-point altitude.
fn touch(m: &CpuModel, p: &EnvParams, before: &EnvState, at: &EnvState) -> Touch {
    assert_eq!(at.tick, before.tick + 1, "first contact pair");
    let (a0, a1) = (low_alt(m, before, p), low_alt(m, at, p));
    let f = if a0 > 0.0 && a1 <= 0.0 {
        a0 / (a0 - a1)
    } else {
        1.0
    };
    let lerp = |a: f64, b: f64| a + (b - a) * f;
    let lerp3 = |a: [f64; 3], b: [f64; 3]| v3(a) + (v3(b) - v3(a)) * f;
    let pos = lerp3(before.pos_enu, at.pos_enu);
    let vel = lerp3(before.vel_enu, at.vel_enu);
    let q = quat(before.q_eb).nlerp(&quat(at.q_eb), f);
    let prop = lerp(before.prop_mass, at.prop_mass);
    let up = m.pad.local_up(&pos);
    let nose = q * Vector3::x();
    let cg_x = mass_props(&m.cfg.vehicle, p, prop).cg_x;
    let fp = pos + q * (m.contact.gear.foot_plane_body() - Vector3::new(cg_x, 0.0, 0.0));
    Touch {
        t: (f64::from(before.tick) + f) * m.dt,
        vel,
        tilt_deg: nose.dot(&up).clamp(-1.0, 1.0).acos().to_degrees(),
        offset_m: fp.x.hypot(fp.y),
        prop,
    }
}

/// The reference state at t = 6 s.
#[derive(Debug, Clone)]
struct RefHorizon {
    pos: Vector3<f64>,
    vel: Vector3<f64>,
    q: UnitQuaternion<f64>,
    omega: Vector3<f64>,
    prop: f64,
}

struct Run {
    params: EnvParams,
    init: EnvInit,
    horizon: RefHorizon,
    touchdown: TouchdownState,
}

/// Worst errors of one side.
#[derive(Debug, Default)]
struct Worst {
    pos: f64,
    vel: f64,
    att: f64,
    omega: f64,
    prop: f64,
    td_t: f64,
    td_vel: f64,
    td_tilt_deg: f64,
    td_offset: f64,
    td_prop: f64,
}

impl Worst {
    fn horizon(&mut self, r: &RefHorizon, s: &EnvState) {
        self.pos = self.pos.max((v3(s.pos_enu) - r.pos).norm());
        self.vel = self.vel.max((v3(s.vel_enu) - r.vel).norm());
        self.att = self.att.max(quat(s.q_eb).angle_to(&r.q));
        self.omega = self.omega.max((v3(s.omega_b) - r.omega).norm());
        self.prop = self.prop.max((s.prop_mass - r.prop).abs());
    }

    fn touchdown(&mut self, r: &TouchdownState, t: &Touch) {
        self.td_t = self.td_t.max((t.t - r.t).abs());
        self.td_vel = self.td_vel.max((t.vel - r.vel_enu).norm());
        self.td_tilt_deg = self.td_tilt_deg.max((t.tilt_deg - r.tilt_deg).abs());
        self.td_offset = self.td_offset.max((t.offset_m - r.horiz_offset_m).abs());
        self.td_prop = self.td_prop.max((t.prop - r.prop_mass).abs());
    }

    fn check(&self, side: &str, h: [f64; 5], td: [f64; 5]) {
        println!("{side} worst: {self:?}");
        let got = [self.pos, self.vel, self.att, self.omega, self.prop];
        let names = ["pos", "vel", "att", "omega", "prop"];
        for ((n, g), t) in names.iter().zip(got).zip(h) {
            assert!(g <= t, "{side} horizon {n}: {g} > {t}");
        }
        let got = [
            self.td_t,
            self.td_vel,
            self.td_tilt_deg,
            self.td_offset,
            self.td_prop,
        ];
        let names = ["t", "vel", "tilt_deg", "offset", "prop"];
        for ((n, g), t) in names.iter().zip(got).zip(td) {
            assert!(g <= t, "{side} touchdown {n}: {g} > {t}");
        }
    }
}

/// The `sim-core` reference of run `i`.
fn reference(cfg: &BatchConfig, i: u32) -> Run {
    let (ic, params) = sample_init(cfg, key_from_seed(2026 + u64::from(i)), i, 1);
    let mut base = common::scenario_10s();
    base.duration_s = 60.0;
    let sc = ic.to_scenario(&base, params.wind_enu_mps);
    let res = Simulation::new(cfg.vehicle.clone(), sc)
        .expect("simulation")
        .run(&mut ReplayFsw(xval_action));
    assert_eq!(res.end, EndReason::StructuralImpact, "run {i}");
    let touchdown = res
        .touchdown
        .unwrap_or_else(|| panic!("run {i}: no touchdown"));
    let row = res
        .telemetry
        .rows
        .iter()
        .find(|r| (r.t - f64::from(HORIZON_TICK) * 1e-3).abs() < 1e-9)
        .unwrap_or_else(|| panic!("run {i}: no row at the horizon"));
    let horizon = RefHorizon {
        pos: Vector3::new(row.pos_e, row.pos_n, row.pos_u),
        vel: Vector3::new(row.vel_e, row.vel_n, row.vel_u),
        q: quat([row.q_w, row.q_x, row.q_y, row.q_z]),
        omega: Vector3::new(row.omega_x, row.omega_y, row.omega_z),
        prop: row.prop_mass,
    };
    Run {
        init: EnvInit {
            ic,
            params: params.clone(),
            seed: 2026 + u64::from(i),
        },
        params,
        horizon,
        touchdown,
    }
}

/// The CPU twin of one run: `(state at the horizon, first contact)`.
fn cpu_twin(m: &CpuModel, run: &Run) -> (EnvState, Touch) {
    let mut env = CpuEnv::from_init(m, &run.init, 1);
    let mut at_horizon = None;
    loop {
        assert!(env.tick < MAX_TICKS, "CPU twin: no ground contact");
        if env.tick == HORIZON_TICK {
            at_horizon = Some(env.to_state());
        }
        if env.tick.is_multiple_of(10) {
            let a = xval_action(f64::from(env.tick / 10) * 0.01);
            apply_actions(m, &mut env, &a);
        }
        let before = env.to_state();
        substep(m, &mut env);
        if env.ev.flags & FLAG_GROUND != 0 {
            let at = env.to_state();
            let h = at_horizon.expect("ground contact before the horizon");
            return (h, touch(m, &run.params, &before, &at));
        }
    }
}

/// The GPU side: one env per run. Returns, per run, the state at the
/// horizon and the first contact.
fn gpu_runs(
    m: &CpuModel,
    ctx: orb_lab_gpu::gpu::context::GpuContext,
    runs: &[Run],
) -> Vec<(EnvState, Touch)> {
    let n = runs.len();
    let mut g = GpuBackend::with_context(ctx, &m.cfg, n as u32).expect("gpu backend");
    let inits: Vec<EnvInit> = runs.iter().map(|r| r.init.clone()).collect();
    g.reset_explicit(&vec![1; n], &inits)
        .expect("reset_explicit");
    let mut prev = g.read_state().expect("read_state").envs;
    let mut first: Vec<Option<(EnvState, EnvState)>> = vec![None; n];
    let mut horizon: Option<Vec<EnvState>> = None;
    let mut k = 0u32;
    while first.iter().any(Option::is_none) {
        assert!(k < MAX_TICKS, "GPU: not every env reached the ground");
        if k.is_multiple_of(10) {
            let row = xval_action(f64::from(k / 10) * 0.01);
            let a: Vec<f32> = (0..n).flat_map(|_| row).collect();
            g.set_actions(&a).expect("set_actions");
        }
        let far = (0..n).filter(|&i| first[i].is_none()).all(|i| {
            let s = &prev[i];
            m.pad.alt_sphere(&v3(s.pos_enu)) > NEAR_GROUND_M + POINT_REACH_M
                || low_alt(m, s, &runs[i].params) > NEAR_GROUND_M
        });
        let ticks = if far && k.is_multiple_of(10) { 10 } else { 1 };
        g.step(ticks).expect("step");
        k += ticks;
        let s = g.read_state().expect("read_state").envs;
        for i in 0..n {
            if first[i].is_none() && s[i].flags & FLAG_GROUND != 0 {
                first[i] = Some((prev[i].clone(), s[i].clone()));
            }
        }
        if k == HORIZON_TICK {
            horizon = Some(s.clone());
        }
        prev = s;
    }
    let horizon = horizon.expect("GPU horizon state");
    first
        .into_iter()
        .zip(horizon)
        .zip(runs)
        .map(|((f, h), r)| {
            let (before, at) = f.expect("first contact");
            (h, touch(m, &r.params, &before, &at))
        })
        .collect()
}

fn cross_validate(n_runs: u32) {
    let cfg = xval_config();
    let m = CpuModel::new(&cfg).expect("model");
    let runs: Vec<Run> = (0..n_runs)
        .into_par_iter()
        .map(|i| reference(&cfg, i))
        .collect();
    let t_min = runs.iter().map(|r| r.touchdown.t).fold(f64::MAX, f64::min);
    let t_max = runs.iter().map(|r| r.touchdown.t).fold(0.0, f64::max);
    println!("{n_runs} reference runs: first contact at t in [{t_min:.3}, {t_max:.3}] s");

    // CPU twin.
    let twins: Vec<(EnvState, Touch)> = runs.par_iter().map(|r| cpu_twin(&m, r)).collect();
    let mut wc = Worst::default();
    for (r, (h, t)) in runs.iter().zip(&twins) {
        wc.horizon(&r.horizon, h);
        wc.touchdown(&r.touchdown, t);
    }
    wc.check(
        "CPU twin",
        [0.1, 0.01, 2e-4, 1e-5, 0.01],
        [1e-3, 0.05, 0.01, 0.1, 0.01],
    );

    // GPU.
    let Some(ctx) = common::gpu() else { return };
    let gpu = gpu_runs(&m, ctx, &runs);
    let mut wg = Worst::default();
    for (r, (h, t)) in runs.iter().zip(&gpu) {
        wg.horizon(&r.horizon, h);
        wg.touchdown(&r.touchdown, t);
    }
    wg.check(
        "GPU",
        [1.0, 0.05, 8.7e-4, 1e-3, 1.0],
        [2e-3, 0.5, 0.1, 2.0, 1.0],
    );
    // Regression bounds, about 10x the measured worst (Piano 5b Task 1):
    // pos 4.9e-3, vel 1.3e-3, att 6.6e-5, omega 3.3e-5; touchdown t 9.3e-5,
    // vel 1.7e-3, tilt 1.3e-3 deg, offset 0.018; prop 3.3e-4 kg after the
    // compensated throttle lag (3.38e-3 kg before).
    wg.check(
        "GPU regression",
        [5.0e-2, 1.5e-2, 7.0e-4, 3.5e-4, 3.3e-3],
        [1.0e-3, 2.0e-2, 1.5e-2, 0.2, 3.3e-3],
    );
}

#[test]
fn cross_validation_randomized_vs_sim_core() {
    cross_validate(100);
}

#[test]
#[ignore = "1000 runs; run explicitly in release"]
fn cross_validation_randomized_vs_sim_core_1000() {
    cross_validate(1000);
}
