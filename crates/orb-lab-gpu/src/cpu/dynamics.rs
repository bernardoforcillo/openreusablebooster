//! CPU twin: the single-env physics tick in pad ENU (f64), the reference the
//! GPU step kernel (`dynamics.wgsl`) mirrors.
//!
//! The state is pad-centred ENU, Earth-relative velocity, `q_eb` body → ENU
//! and the inertial body rate `omega_b`. `sim_core::rk4_step` integrates it,
//! with `RigidBodyState` used as a plain container whose `pos_i`/`vel_i`/
//! `att_ib` hold the ENU values. A tick runs the actuators, the engine and
//! one RK4 step of `dt`, or `n_sub` RK4 steps of `dt / n_sub` while a locked
//! foot is near the ground (Decision 17, Piano 4 contact sub-stepping).

use crate::config::{BatchConfig, EnvInit, EnvParams};
use crate::cpu::actuators::{
    Command, EngineInput, delay_ticks, engine_tick, loss_onset_tick, mass_props, sanitize_action,
};
use crate::cpu::aero::{AeroInput, aero_loads_scaled};
use crate::cpu::contact::{
    BodyState, ContactModel, EventState, contact_events_locked, foot_lever_max_m,
    gear_contact_locked, lowest_intact_foot_alt,
};
use crate::cpu::env::{atmosphere, earth_rate_body, frame_accel, gravity_enu};
use crate::cpu::monitor::{MonitorInput, MonitorState, MonitorTicks, monitor_update};
use crate::error::BatchError;
use crate::frame::{Kinematics, PadFrame};
use crate::layout::{ACT_DIM, FLAG_NONFINITE, FLAG_PROP_EXHAUSTED, TICK_NONE};
use crate::rng::key_from_seed;
use crate::state::EnvState;
use msgs::GearCommand;
use nalgebra::{Quaternion, Vector3};
use sim_core::contact::{CONTACT_SUBSTEP_GATE_M, contact_substeps, friction_roll_lambda_max};
use sim_core::sim::thrust_loads;
use sim_core::{RigidBodyState, StateDot, rk4_step};
use sim_models::vehicle::{
    GearActuator, GearAero, GimbalActuator, LEGS, TableAero, ThrottleActuator,
};
use std::cell::Cell;

/// Constant term of [`stage_gate_margin_m`], m: it covers the acceleration
/// part `½·a·dt²` of a foot's motion within one tick for `a` up to
/// 2e4 m/s² at `dt = 1 ms`.
pub const STAGE_GATE_SLACK_M: f64 = 0.01;

/// The stage contact gate's margin above `CONTACT_SUBSTEP_GATE_M`, m:
/// `2·dt·(speed + omega·lever) + STAGE_GATE_SLACK_M`. Within one tick a foot
/// moves at most `dt·(|v| + |ω_rel|·L) + ½·a·dt²`; the factor 2 covers the
/// change of `|v|` and `|ω_rel|` over the RK4 stages. When the tick-start
/// lowest intact foot is at least `CONTACT_SUBSTEP_GATE_M` plus this margin
/// above the ground, no stage state puts a foot below it, so the locked-gear
/// contact of every stage is exactly zero and the gate may skip it
/// (Piano 5b-perf Decision 5).
pub fn stage_gate_margin_m(speed_mps: f64, omega_rel_rad_s: f64, lever_m: f64, dt_s: f64) -> f64 {
    2.0 * dt_s * (speed_mps + omega_rel_rad_s * lever_m) + STAGE_GATE_SLACK_M
}

/// Everything the envs of a batch share.
#[derive(Debug, Clone)]
pub struct CpuModel {
    pub cfg: BatchConfig,
    pub aero: TableAero,
    pub pad: PadFrame,
    pub contact: ContactModel,
    /// Tick length, `1 / physics_hz`, s.
    pub dt: f64,
    /// RK4 sub-steps of a contact tick (18 for the booster at 1 kHz).
    pub n_sub: u32,
    /// Settle hold and settle timeout of the episode monitor, ticks.
    pub monitor: MonitorTicks,
    /// `foot_lever_max_m(&contact)`, the lever of the stage gate's spin term.
    pub foot_lever_m: f64,
}

impl CpuModel {
    /// Validates `cfg` and derives the shared model. `n_sub` is Piano 4's
    /// `contact_substeps(dt, friction_roll_lambda_max(gear, dry Ixx))`.
    pub fn new(cfg: &BatchConfig) -> Result<CpuModel, BatchError> {
        cfg.validate()?;
        let aero = cfg
            .vehicle
            .aero()
            .map_err(|e| BatchError::InvalidConfig(format!("vehicle aero: {e}")))?;
        let dt = cfg.dt();
        let lambda =
            friction_roll_lambda_max(&cfg.vehicle.landing_gear, cfg.vehicle.mass.dry_inertia[0]);
        let contact = ContactModel::new(cfg);
        Ok(CpuModel {
            cfg: cfg.clone(),
            aero,
            pad: PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg),
            foot_lever_m: foot_lever_max_m(&contact),
            contact,
            dt,
            n_sub: contact_substeps(dt, lambda),
            monitor: MonitorTicks::new(cfg.physics_hz),
        })
    }
}

/// The complete state of one env.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuEnv {
    /// Kinematics; `kin.gear_pos` mirrors `gear.state().pos`.
    pub kin: Kinematics,
    pub gimbal: GimbalActuator,
    pub throttle: ThrottleActuator,
    pub gear: GearActuator,
    /// Command of the last `apply_actions`.
    pub cmd: Command,
    /// Command before it, flown while `since_action < delay_ticks`.
    pub prev_cmd: Command,
    /// Ticks since the last `apply_actions` (saturating).
    pub since_action: u32,
    pub delay_ticks: u32,
    /// First tick of the thrust loss, `loss_onset_tick(params.
    /// thrust_loss_onset_s, hz)`.
    pub loss_onset_tick: u32,
    pub params: EnvParams,
    pub tick: u32,
    pub episode_id: u32,
    /// Latched contact flags (`ev.flags` are the env flags) and the start
    /// tick of the current probe contact.
    pub ev: EventState,
    pub contact_count: u32,
    pub invalid_cmd_count: u32,
    pub leg_load_n: [f64; LEGS],
    /// Specific force, body axes, from stage 1 of the tick's first RK4
    /// (sub-)step (Decision 6).
    pub spec_force_b: Vector3<f64>,
    /// Philox key, `key_from_seed(seed)`.
    pub key: [u32; 2],
    /// Episode monitor (Piano 5b Decision 4).
    pub mon: MonitorState,
    /// Touchdown snapshot of the first-contact tick, in `SIG_TD_*` order:
    /// `v·up`, horizontal speed, tilt, transverse rate, foot-plane offset
    /// and propellant (0 before the first contact).
    pub td: [f64; 6],
    /// Propellant flow of the last integrated tick, kg/s.
    pub mdot_last: f64,
}

impl CpuEnv {
    /// A freshly reset env (Decision 12): `tick = 0`, flags, counts, loads
    /// and specific force cleared, gimbal centred, throttle off, and
    /// `cmd = prev_cmd = SAFE` with the gear bit `gear_pos >= 0.5` held from
    /// the first tick (`since_action = delay_ticks`). The gear lock fails
    /// when `params.gear_lock_fails`; the monitor starts at
    /// `MonitorState::NEW`, the touchdown snapshot and the last mass flow
    /// at 0.
    pub fn from_init(m: &CpuModel, init: &EnvInit, episode_id: u32) -> CpuEnv {
        let v = &m.cfg.vehicle;
        let p = &init.params;
        let g = &v.landing_gear;
        let mut gear = GearActuator::new(g.deploy_s, g.stow_s, init.ic.gear_pos);
        gear.set_lock_failure(p.gear_lock_fails);
        let mut kin = m.pad.initial_state(&init.ic);
        kin.gear_pos = gear.state().pos;
        let mut gimbal = v.gimbal();
        gimbal.tau = p.gimbal_tau_s;
        let throttle =
            ThrottleActuator::new(p.throttle_tau_s, p.ignition_delay_s, v.engine.min_throttle);
        let delay = delay_ticks(p.cmd_delay_s, m.cfg.physics_hz);
        let safe = Command {
            gear_deploy: kin.gear_pos >= 0.5,
            ..Command::SAFE
        };
        CpuEnv {
            kin,
            gimbal,
            throttle,
            gear,
            cmd: safe,
            prev_cmd: safe,
            since_action: delay,
            delay_ticks: delay,
            loss_onset_tick: loss_onset_tick(p.thrust_loss_onset_s, m.cfg.physics_hz),
            params: p.clone(),
            tick: 0,
            episode_id,
            ev: EventState {
                flags: 0,
                probe_since: None,
            },
            contact_count: 0,
            invalid_cmd_count: 0,
            leg_load_n: [0.0; LEGS],
            spec_force_b: Vector3::zeros(),
            key: key_from_seed(init.seed),
            mon: MonitorState::NEW,
            td: [0.0; 6],
            mdot_last: 0.0,
        }
    }

    /// The host view of this env.
    pub fn to_state(&self) -> EnvState {
        let k = &self.kin;
        let q = k.q_eb.into_inner();
        EnvState {
            pos_enu: k.pos.into(),
            vel_enu: k.vel.into(),
            q_eb: [q.w, q.i, q.j, q.k],
            omega_b: k.omega_b.into(),
            prop_mass: k.prop_mass,
            throttle_level: self.throttle.level(),
            gimbal: self.gimbal.angle(),
            gear_pos: k.gear_pos,
            spec_force_b: self.spec_force_b.into(),
            leg_load_n: self.leg_load_n,
            tick: self.tick,
            episode_id: self.episode_id,
            flags: self.ev.flags,
            contact_count: self.contact_count,
            invalid_cmd_count: self.invalid_cmd_count,
            first_contact_tick: self.mon.first_contact_tick,
            still_since_tick: self.mon.still_since_tick,
            end_reason: self.mon.end_reason,
            end_tick: self.mon.end_tick,
            touchdown: self.td,
            mdot_last: self.mdot_last,
            loss_onset_tick: self.loss_onset_tick,
            gear_lock_fails: self.params.gear_lock_fails,
        }
    }

    /// The env is frozen (Decision 15 and Piano 5b Decision 11): its state is
    /// non-finite, or its monitor has latched an end reason while
    /// `freeze_on_end` is set. Only `tick` advances.
    pub fn frozen(&self, m: &CpuModel) -> bool {
        self.ev.flags & FLAG_NONFINITE != 0 || (m.cfg.freeze_on_end && self.mon.end_reason != 0)
    }
}

/// Angle between body x and the local up at the CG, `atan2(|x × up|, x·up)`.
pub fn tilt(m: &CpuModel, kin: &Kinematics) -> f64 {
    let bx = kin.q_eb * Vector3::x();
    let up = m.pad.local_up(&kin.pos);
    bx.cross(&up).norm().atan2(bx.dot(&up))
}

/// Horizontal (E, N) distance of the foot-plane centre from the pad,
/// `pos + q·(foot_plane_body − (cg_x, 0, 0))`, with the CG of the current
/// propellant.
pub fn foot_plane_offset(m: &CpuModel, env: &CpuEnv) -> f64 {
    let k = &env.kin;
    let cg_x = mass_props(&m.cfg.vehicle, &env.params, k.prop_mass).cg_x;
    let r = m.contact.gear.foot_plane_body() - Vector3::new(cg_x, 0.0, 0.0);
    let fp = k.pos + k.q_eb * r;
    fp.x.hypot(fp.y)
}

/// The touchdown snapshot of the current state, `CpuEnv::td` order.
pub fn touchdown_snapshot(m: &CpuModel, env: &CpuEnv) -> [f64; 6] {
    let k = &env.kin;
    let up = m.pad.local_up(&k.pos);
    let vz = k.vel.dot(&up);
    let w = rel_roll_rate(m, env);
    [
        vz,
        (k.vel - up * vz).norm(),
        tilt(m, k),
        w.y.hypot(w.z),
        foot_plane_offset(m, env),
        k.prop_mass,
    ]
}

/// Applies one raw action row (Decisions 10 and 11): `prev_cmd = cmd`,
/// `cmd = sanitize_action(raw, max_gimbal, cmd.gear_deploy)`,
/// `invalid += n` (saturating), `since_action = 0`.
pub fn apply_actions(m: &CpuModel, env: &mut CpuEnv, raw: &[f32; ACT_DIM as usize]) {
    let max_gimbal = m.cfg.vehicle.gimbal.max_angle_deg.to_radians();
    let (cmd, n) = sanitize_action(raw, max_gimbal, env.cmd.gear_deploy);
    env.prev_cmd = env.cmd;
    env.cmd = cmd;
    env.invalid_cmd_count = env.invalid_cmd_count.saturating_add(n);
    env.since_action = 0;
}

/// The body rate relative to the ground, `omega_b − earth_rate_body(q)`.
pub fn rel_roll_rate(m: &CpuModel, env: &CpuEnv) -> Vector3<f64> {
    env.kin.omega_b - earth_rate_body(&m.pad, &env.kin.q_eb)
}

fn body_at<'a>(m: &'a CpuModel, kin: &Kinematics, cg_x: f64) -> BodyState<'a> {
    BodyState {
        pad: &m.pad,
        pos: kin.pos,
        vel: kin.vel,
        q_eb: kin.q_eb,
        omega_rel_b: kin.omega_b - earth_rate_body(&m.pad, &kin.q_eb),
        cg_x,
    }
}

/// The contact-model view of `env`, with the CG of its current propellant.
pub fn body_state<'a>(m: &'a CpuModel, env: &CpuEnv) -> BodyState<'a> {
    let cg_x = mass_props(&m.cfg.vehicle, &env.params, env.kin.prop_mass).cg_x;
    body_at(m, &env.kin, cg_x)
}

/// Loads and constants held for one tick (the `StageConst` of the kernel).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageConst {
    /// Mass, CG and diagonal inertia frozen at tick start.
    pub mass: f64,
    pub cg_x: f64,
    pub inertia: Vector3<f64>,
    /// Thrust force and torque about the CG, body axes, held for the tick.
    pub thrust_f_b: Vector3<f64>,
    pub thrust_t_b: Vector3<f64>,
    /// Propellant flow, kg/s, held for the tick.
    pub mdot: f64,
    /// Gear position after this tick's actuator update, and its aero.
    pub gear_pos: f64,
    pub gear_aero: GearAero,
    /// The gear is locked after this tick's actuator update (only a locked
    /// gear pushes), and the stage contact gate did not prove its contact
    /// zero for this tick.
    pub locked: bool,
    /// Env flags at tick start (the failed-leg bits matter).
    pub flags: u32,
}

/// One derivative evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageEval {
    pub dot: StateDot,
    /// `(thrust_f_b + aero_b + q⁻¹·contact_f) / mass`, body axes.
    pub spec_force_b: Vector3<f64>,
}

/// Time derivative of the pad-ENU stage state `s`:
/// - `d_pos = vel`
/// - `d_vel = (q·(thrust + aero) + contact)/mass + g(p) − 2Ω×v − Ω×(Ω×(R0 + p))`
/// - `d_att = 0.5·q ⊗ (0, ω − q⁻¹Ω)`
/// - `d_omega = I⁻¹(τ − ω×Iω)` with diagonal `I`
/// - `d_prop = −mdot`
///
/// Aero (on `v − wind`, gear increment included), gravity, frame terms and
/// gear contact are evaluated at `s`.
pub fn stage_derivative(
    m: &CpuModel,
    params: &EnvParams,
    k: &StageConst,
    s: &RigidBodyState,
) -> StageEval {
    let pad = &m.pad;
    let (p, v, q, w) = (s.pos_i, s.vel_i, s.att_ib, s.omega_b);
    let air = atmosphere(m.cfg.atmosphere, pad.alt_sphere(&p));
    let v_rel_b = q.inverse_transform_vector(&(v - Vector3::from(params.wind_enu_mps)));
    let aero = aero_loads_scaled(
        &m.aero,
        m.cfg.vehicle.geometry.ref_area,
        &k.gear_aero,
        &AeroInput {
            v_rel_b,
            density: air.density,
            speed_of_sound: air.speed_of_sound,
            cg_x: k.cg_x,
            ca_scale: params.ca_scale,
            cn_scale: params.cn_scale,
        },
    );
    let w_rel = w - earth_rate_body(pad, &q);
    let body = BodyState {
        pad,
        pos: p,
        vel: v,
        q_eb: q,
        omega_rel_b: w_rel,
        cg_x: k.cg_x,
    };
    let c = gear_contact_locked(&m.contact, &body, k.locked, k.flags);
    let f_b = k.thrust_f_b + aero.force_b;
    let force = q * f_b + c.f_enu;
    let torque = k.thrust_t_b + aero.torque_b + c.t_b;
    let i = k.inertia;
    let rhs = torque - w.cross(&i.component_mul(&w));
    let dot = StateDot {
        d_pos: v,
        d_vel: force / k.mass + gravity_enu(pad, &p) + frame_accel(pad, &p, &v),
        d_att: q.into_inner() * Quaternion::new(0.0, w_rel.x, w_rel.y, w_rel.z) * 0.5,
        d_omega: rhs.component_div(&i),
        d_prop: -k.mdot,
    };
    StageEval {
        dot,
        spec_force_b: (f_b + q.inverse_transform_vector(&c.f_enu)) / k.mass,
    }
}

fn is_finite(k: &Kinematics) -> bool {
    let q = k.q_eb.into_inner();
    k.pos.iter().all(|x| x.is_finite())
        && k.vel.iter().all(|x| x.is_finite())
        && q.coords.iter().all(|x| x.is_finite())
        && k.omega_b.iter().all(|x| x.is_finite())
        && k.prop_mass.is_finite()
}

/// Advances `env` by one tick, in this order (Task 10
/// copies it into WGSL):
/// 1. A frozen env (`FLAG_NONFINITE`, Decision 15, or an ended episode with
///    `freeze_on_end`, Piano 5b Decision 11) only advances `tick`.
/// 2. `eff = prev_cmd` while `since_action < delay_ticks`, else `cmd`;
///    `since_action` saturating `+1`.
/// 3. Mass properties at tick start.
/// 4. Gimbal, throttle and gear actuators; `locked` is the actuator's lock
///    (`gear_pos == 1.0` unless the lock fails).
/// 5. Engine at the tick-start ambient pressure, with the thrust loss from
///    `loss_onset_tick` on; thrust loads.
/// 6. One RK4 step of `dt`, or `n_sub` steps of `dt / n_sub` when the gear is
///    locked and the lowest intact foot of the tick-start state is below
///    `CONTACT_SUBSTEP_GATE_M`; stage 1 of the first step gives
///    `spec_force_b`. With `kernel.stage_contact_gate`, the stages evaluate
///    the gear contact only when that foot is also below
///    `CONTACT_SUBSTEP_GATE_M + stage_gate_margin_m(|v|, |ω_rel|, L, dt)`.
/// 7. `prop = 0` and `FLAG_PROP_EXHAUSTED` if the tick exhausts it, else
///    `max(0, prop)`.
/// 8. Post-step gear loads (with the CG of the new propellant mass, as
///    `sim-core` does), leg loads, contact count and
///    `contact_events(.., tick + 1)`.
/// 9. `FLAG_NONFINITE` if any state component is not finite;
///    `mdot_last = mdot`.
/// 10. Unless the state is non-finite, the episode monitor of `tick + 1`
///     (speed `|v|`, rate `|ω_b − earth_rate_body|`, tilt, engine off ⇔
///     thrust `<= 0`); on the first-contact tick, the touchdown snapshot.
/// 11. `tick += 1` (wrapping).
pub fn substep(m: &CpuModel, env: &mut CpuEnv) {
    // (1)
    if env.frozen(m) {
        env.tick = env.tick.wrapping_add(1);
        return;
    }
    let v = &m.cfg.vehicle;
    let dt = m.dt;

    // (2)
    let eff = if env.since_action < env.delay_ticks {
        env.prev_cmd
    } else {
        env.cmd
    };
    env.since_action = env.since_action.saturating_add(1);

    // (3)
    let mp = mass_props(v, &env.params, env.kin.prop_mass);

    // (4)
    let gimbal = env.gimbal.update(eff.gimbal, dt);
    let level = env.throttle.update(eff.engine_on, eff.throttle, dt);
    let gear_cmd = if eff.gear_deploy {
        GearCommand::Deploy
    } else {
        GearCommand::Stow
    };
    let gs = env.gear.update(gear_cmd, dt);
    let (gear_pos, locked) = (gs.pos, gs.locked);
    env.kin.gear_pos = gear_pos;

    // (5)
    let air0 = atmosphere(m.cfg.atmosphere, m.pad.alt_sphere(&env.kin.pos));
    let et = engine_tick(
        v,
        &env.params,
        &EngineInput {
            level,
            p_amb: air0.pressure,
            prop_mass: env.kin.prop_mass,
            tick: env.tick,
            loss_onset_tick: env.loss_onset_tick,
            dt,
        },
    );
    let (thrust_f_b, thrust_t_b) = thrust_loads(et.thrust, gimbal, mp.cg_x);

    // (6) Sub-step gate and stage contact gate, both from the tick-start
    // lowest intact foot `low`. The stages see the gear as locked only when
    // `low` is within the gate plus the margin a foot can travel in one
    // tick; above it their contact is exactly zero, so skipping it adds the
    // same +0.0 bits (Piano 5b-perf Decision 5).
    let (n, stage_locked) = if locked {
        let body = body_at(m, &env.kin, mp.cg_x);
        let low = lowest_intact_foot_alt(&m.contact, &body, gear_pos, env.ev.flags);
        let n = if low < CONTACT_SUBSTEP_GATE_M {
            m.n_sub
        } else {
            1
        };
        let margin = stage_gate_margin_m(
            env.kin.vel.norm(),
            body.omega_rel_b.norm(),
            m.foot_lever_m,
            dt,
        );
        let gated = m.cfg.kernel.stage_contact_gate;
        (n, !gated || low < CONTACT_SUBSTEP_GATE_M + margin)
    } else {
        (1, false)
    };
    let k = StageConst {
        mass: mp.mass,
        cg_x: mp.cg_x,
        inertia: mp.inertia_b.diagonal(),
        thrust_f_b,
        thrust_t_b,
        mdot: et.mdot,
        gear_pos,
        gear_aero: m.contact.gear.aero(gear_pos),
        locked: stage_locked,
        flags: env.ev.flags,
    };
    let k0 = &env.kin;
    let mut s = RigidBodyState {
        pos_i: k0.pos,
        vel_i: k0.vel,
        att_ib: k0.q_eb,
        omega_b: k0.omega_b,
        prop_mass: k0.prop_mass,
    };
    let spec: Cell<Option<Vector3<f64>>> = Cell::new(None);
    let params = &env.params;
    let f = |st: &RigidBodyState| {
        let e = stage_derivative(m, params, &k, st);
        if spec.get().is_none() {
            spec.set(Some(e.spec_force_b));
        }
        e.dot
    };
    let h = dt / f64::from(n);
    for _ in 0..n {
        s = rk4_step(&s, h, f);
    }
    env.spec_force_b = spec.get().unwrap_or_else(Vector3::zeros);

    // (7)
    let prop = if et.exhausts {
        env.ev.flags |= FLAG_PROP_EXHAUSTED;
        0.0
    } else {
        s.prop_mass.max(0.0)
    };
    env.kin.pos = s.pos_i;
    env.kin.vel = s.vel_i;
    env.kin.q_eb = s.att_ib;
    env.kin.omega_b = s.omega_b;
    env.kin.prop_mass = prop;

    // (8)
    let body = body_state(m, env);
    let c1 = gear_contact_locked(&m.contact, &body, locked, env.ev.flags);
    env.leg_load_n = c1.leg_load_n;
    env.contact_count = c1.n_contact;
    let tick_next = env.tick.wrapping_add(1);
    contact_events_locked(
        &m.contact,
        &body,
        gear_pos,
        locked,
        &c1,
        tick_next,
        &mut env.ev,
    );

    // (9)
    if !is_finite(&env.kin) {
        env.ev.flags |= FLAG_NONFINITE;
    }
    env.mdot_last = et.mdot;

    // (10)
    if env.ev.flags & FLAG_NONFINITE == 0 {
        let first = env.mon.first_contact_tick;
        let input = MonitorInput {
            tick_next,
            flags: env.ev.flags,
            tilt_rad: tilt(m, &env.kin),
            speed_mps: env.kin.vel.norm(),
            rate_rad_s: rel_roll_rate(m, env).norm(),
            engine_off: et.thrust <= 0.0,
        };
        monitor_update(&mut env.mon, &input, &m.monitor);
        if first == TICK_NONE && env.mon.first_contact_tick != TICK_NONE {
            env.td = touchdown_snapshot(m, env);
        }
    }

    // (11)
    env.tick = tick_next;
}
