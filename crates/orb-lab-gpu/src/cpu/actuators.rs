//! CPU twin (f64) of the command sanitizing, the engine and the mass
//! properties. It reuses `sim_core::sim::sanitize_command` and the
//! `sim-models` engine and mass models; the gimbal and throttle actuators are
//! `sim_models::vehicle::{GimbalActuator, ThrottleActuator}` themselves.

use crate::config::EnvParams;
use crate::layout::{
    ACT_DIM, ACT_ENGINE_ON, ACT_GEAR, ACT_GIMBAL_PITCH, ACT_GIMBAL_YAW, ACT_THROTTLE,
};
use msgs::CommandFrame;
use nalgebra::{Matrix3, Vector3};
use sim_core::sim::sanitize_command;
use sim_models::vehicle::{Engine, LinearEngine, MassModel, MassProps, VehicleConfig};

/// A sanitized command: what the actuators of one env follow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Command {
    pub engine_on: bool,
    /// Commanded throttle in `[0, 1]`.
    pub throttle: f64,
    /// Commanded gimbal `[pitch, yaw]`, rad, within `±max_angle`.
    pub gimbal: [f64; 2],
    pub gear_deploy: bool,
}

impl Command {
    /// Engine off, throttle 0, gimbal centred, gear stowed.
    pub const SAFE: Command = Command {
        engine_on: false,
        throttle: 0.0,
        gimbal: [0.0, 0.0],
        gear_deploy: false,
    };
}

/// Sanitizes one raw action row `[engine_on, throttle, gimbal_pitch_rad,
/// gimbal_yaw_rad, gear]` (Decision 10) and returns the command with the
/// number of non-finite slots.
///
/// - `engine_on > 0.5` means on; non-finite means off (+1).
/// - Throttle and gimbal follow `sim_core::sim::sanitize_command` exactly.
/// - `gear > 0.5` means deploy; non-finite keeps `prev_gear_deploy` (+1).
pub fn sanitize_action(
    raw: &[f32; ACT_DIM as usize],
    max_gimbal_rad: f64,
    prev_gear_deploy: bool,
) -> (Command, u32) {
    let mut invalid = 0;
    let e = raw[ACT_ENGINE_ON as usize];
    let engine_on = if e.is_finite() {
        e > 0.5
    } else {
        invalid += 1;
        false
    };
    let frame = CommandFrame {
        engine_on,
        throttle: f64::from(raw[ACT_THROTTLE as usize]),
        gimbal_pitch_rad: f64::from(raw[ACT_GIMBAL_PITCH as usize]),
        gimbal_yaw_rad: f64::from(raw[ACT_GIMBAL_YAW as usize]),
        ..CommandFrame::SAFE
    };
    let (c, n) = sanitize_command(&frame, max_gimbal_rad);
    invalid += n;
    let g = raw[ACT_GEAR as usize];
    let gear_deploy = if g.is_finite() {
        g > 0.5
    } else {
        invalid += 1;
        prev_gear_deploy
    };
    (
        Command {
            engine_on: c.engine_on,
            throttle: c.throttle,
            gimbal: [c.gimbal_pitch_rad, c.gimbal_yaw_rad],
            gear_deploy,
        },
        invalid,
    )
}

/// Ignition delay in ticks for the integer-tick throttle actuator:
/// `ceil(delay·hz − 1e-6)`, at least 0. The actuator increments `on_ticks`
/// before it compares, so it lights on update `max(ignition_ticks, 1)`, the
/// same update on which `ThrottleActuator` lights (Decision 14).
pub fn ignition_ticks(ignition_delay_s: f64, physics_hz: u32) -> u32 {
    (ignition_delay_s * f64::from(physics_hz) - 1e-6)
        .ceil()
        .max(0.0) as u32
}

/// Thrust-loss onset in ticks: `ceil(onset·hz − 1e-6)`, at least 0 and
/// saturating at `u32::MAX` ("never"). The loss applies on every tick with
/// `tick >= loss_onset_tick` (Piano 5b Decision 8).
pub fn loss_onset_tick(thrust_loss_onset_s: f64, physics_hz: u32) -> u32 {
    (thrust_loss_onset_s * f64::from(physics_hz) - 1e-6)
        .ceil()
        .max(0.0) as u32
}

/// Command delay in ticks: `round(delay·hz)` (Decision 11).
pub fn delay_ticks(cmd_delay_s: f64, physics_hz: u32) -> u32 {
    (cmd_delay_s * f64::from(physics_hz)).round().max(0.0) as u32
}

/// Engine output held for one tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineTick {
    /// Thrust, N (>= 0).
    pub thrust: f64,
    /// Propellant flow, kg/s (>= 0).
    pub mdot: f64,
    /// The tick's flow exhausts the propellant (thrust and flow scaled).
    pub exhausts: bool,
}

/// Inputs of one engine tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineInput {
    /// Actual throttle level (0 = off).
    pub level: f64,
    /// Ambient pressure, Pa.
    pub p_amb: f64,
    /// Remaining propellant, kg.
    pub prop_mass: f64,
    /// Tick index at the start of this tick.
    pub tick: u32,
    /// First tick of the thrust loss, `loss_onset_tick(thrust_loss_onset_s,
    /// hz)` (`u32::MAX` = never).
    pub loss_onset_tick: u32,
    /// Tick length, s.
    pub dt: f64,
}

/// The engine of `v` with the per-env thrust and Isp of `p`, evaluated as
/// `sim-core` does within a tick (sim.rs `forces`): `LinearEngine::output`,
/// times the thrust-loss factor on every tick with `tick >= loss_onset_tick`
/// (as `DegradedEngine`, in integer ticks), clamped to `>= 0`, then scaled
/// by `k = prop/(mdot·dt)` when the tick's flow exhausts the propellant.
pub fn engine_tick(v: &VehicleConfig, p: &EnvParams, inp: &EngineInput) -> EngineTick {
    let engine = LinearEngine {
        thrust_vac: p.thrust_vac_n,
        isp_vac: p.isp_vac_s,
        ..v.engine()
    };
    let mut out = engine.output(inp.level, inp.p_amb, inp.prop_mass);
    if inp.tick >= inp.loss_onset_tick {
        out.thrust *= p.thrust_loss_factor;
        out.mdot *= p.thrust_loss_factor;
    }
    let (mut thrust, mut mdot) = (out.thrust.max(0.0), out.mdot.max(0.0));
    let prop = inp.prop_mass.max(0.0);
    let exhausts = mdot > 0.0 && mdot * inp.dt >= prop;
    if exhausts {
        let k = prop / (mdot * inp.dt);
        thrust *= k;
        mdot *= k;
    }
    EngineTick {
        thrust,
        mdot,
        exhausts,
    }
}

/// Mass, cg_x and inertia of `v` with the per-env dry mass, dry cg and
/// inertia scale of `p`, through `MassModel::properties`.
pub fn mass_props(v: &VehicleConfig, p: &EnvParams, prop_mass: f64) -> MassProps {
    let i = v.mass.dry_inertia;
    let s = p.inertia_scale;
    MassModel {
        dry_mass: p.dry_mass_kg,
        dry_cg_x: p.dry_cg_x_m,
        dry_inertia_b: Matrix3::from_diagonal(&Vector3::new(i[0] * s, i[1] * s, i[2] * s)),
        ..v.mass_model()
    }
    .properties(prop_mass)
}
