//! Deterministic multi-rate simulation loop.
//!
//! Conventions:
//! - Integration in ECI (coincides with ECEF at t = 0), fixed-step RK4
//!   `1 / physics_hz`. Time is an integer tick counter: `t = tick / hz`,
//!   never a float sum.
//! - Interchangeable models ([`SimModels`]): mass, engines, aerodynamics,
//!   atmosphere, gravity, wind and sensors are trait objects; the RCS and the
//!   grid fins are optional concrete models. `Simulation::new`
//!   builds the defaults from vehicle and scenario; `Simulation::with_models`
//!   accepts arbitrary models (e.g. a sensor wrapped by a fault
//!   injector) without changing the loop.
//! - Order within a tick `k`: (1) the due sensors sample the truth at
//!   tick `k` and the measurement enters the sensor queue; measurements whose
//!   latency has elapsed (delivery at tick `measurement + latency`) pass to the
//!   FSW; (2) if due, the FSW receives the measurements delivered since the last
//!   call and its (sanitized) command stays constant until the next
//!   call (zero-order hold); (3) the actuators (gimbal, throttles with
//!   ignition delay, gear, RCS valves, grid fins) advance by `dt`; (4) if
//!   due, the telemetry row is
//!   recorded; (5) RK4 step `k -> k+1`.
//! - Each sensor has its own `ChaCha8Rng` seeded `run_seed ^ seed_id` and
//!   is brought back to its power-on state (`reset`) at the start of every run.
//! - Body axis +x = nose; nozzle at x = 0. Thrust along +x deflected by the gimbal
//!   (pitch about body y, yaw about body z), torque `r_nozzle × F`
//!   with `r_nozzle = (0 - cg_x, 0, 0)`.
//! - Aerodynamics on the air-relative velocity (rotating Earth + wind).
//!   `aoa` = angle between body +x and the relative velocity: tail-first descent
//!   (engine forward) = 180 degrees. Axial force `-ca·q·S` along x, normal force
//!   `cn·q·S` (with `cn >= 0`) opposite to the transverse component
//!   of the relative velocity, applied at `xcp`. Below `MIN_AIRSPEED`
//!   no force.
//! - Engine thrust and flow rate are constant within the tick; gravity and
//!   aerodynamics are re-evaluated at every RK4 stage (wind at the instant
//!   the tick starts). If the propellant would run out within the tick, thrust and flow rate
//!   are scaled so that the propellant reaches exactly 0 at the end of the tick.
//! - Ground contact ([`crate::contact`]): four landing legs, deployed and
//!   locked by the gear actuator (updated with the other actuators in step
//!   (3)), push on the ground as spring-dampers with regularized Coulomb
//!   friction; the foot loads are evaluated at every RK4 stage. Only locked,
//!   intact legs push. Structural probes (nozzle exit and body rings) and the
//!   feet of an unlocked gear carry no force: touching the ground with them
//!   is a structural impact. While the gear is locked and a foot is within
//!   [`CONTACT_SUBSTEP_GATE_M`] of the ground the tick is propagated with
//!   `n_sub` RK4 sub-steps (stiff friction roll mode, see
//!   [`crate::contact::CONTACT_RK4_Z`]); otherwise one RK4 step as before.
//! - The first contact of any foot or probe (lowest point from > 0 to <= 0 in
//!   a tick) records the [`TouchdownState`], linearly interpolated to the
//!   crossing; integration continues from the end of the tick. From then on a
//!   [`ContactMonitor`] ends the run (Settled, TippedOver, LegFailure,
//!   StructuralImpact, SettleTimeout) with a final telemetry row at the end of
//!   the tick that carries the end reason. `initial.alt_m` is the CG
//!   altitude: a start with a probe or an unlocked foot at or below the ground
//!   is an immediate structural impact at t = 0, never flight through the
//!   ground; locked feet below the ground at t = 0 are a vehicle standing on
//!   its legs.
//! - `base_altitude` (telemetry) is the foot-plane centre (body x =
//!   `-foot_below_nozzle_m`), the FSW landing reference. The radar altimeter
//!   stays at the nozzle exit and measures its altitude
//!   (`Truth::nozzle_altitude`).
//! - Engine cluster: engine `i` has its own throttle actuator, commanded
//!   `engine_on && engine_mask bit i` with the shared throttle. Engine 0 (the
//!   centre engine) always goes through [`thrust_loads`] with the gimbal; every
//!   other engine that produces thrust adds [`fixed_engine_loads`]. The flow
//!   rate is the sum over the lit engines.
//! - RCS: the open valves (command, minus the RCS fault, while gas is left)
//!   push like the engines, constant within the tick. The gas used is counted
//!   per tick; the tick that exhausts it is scaled so the gas reaches exactly
//!   zero. The gas is inside the dry mass, so the mass model is unchanged.
//! - Grid fins: a deploy latch and a 4-fin actuator advance with the other
//!   actuators in step (3); the fin loads are aerodynamic, evaluated with the
//!   body aerodynamics at every RK4 stage. A stuck fin holds its angle.
//! - Models that are off contribute nothing and are not even summed: outer
//!   engines without thrust, RCS with no valve open, fins with deploy 0. A
//!   single-engine run with stowed fins (M1) is therefore bit-identical to the
//!   single-engine loop.
//! - Dispersions (`[dispersions]`): `thrust_scale` multiplies the thrust and
//!   flow rate of every engine, `aero_scale` the body, gear and grid-fin
//!   aerodynamic loads. A scale of exactly 1.0 is skipped (no
//!   multiplication), so runs without dispersions are bit-identical to the
//!   unscaled loop.
//! - Load peaks ([`Peaks`]): dynamic pressure, heating proxy and specific
//!   force of the true state at the start of every tick, plus the final
//!   state of the run, so every telemetry row is at or below them.

use crate::contact::{
    CONTACT_SUBSTEP_GATE_M, ContactMonitor, ContactObs, FeetLoads, GearSnapshot, contact_substeps,
    feet_loads, friction_roll_lambda_max, ground_rate_deg_s, ground_speed, probe_check, tilt_deg,
};
use crate::dynamics::{Loads, derivatives};
use crate::initial::{PadGeometry, earth_rate, initial_pose};
use crate::integrator::rk4_step;
use crate::scenario::{MissionProfileCfg, Scenario, ScenarioError};
use crate::state::RigidBodyState;
use crate::telemetry::{Telemetry, TelemetryRow};
use msgs::{
    CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, MAX_ENGINES, MAX_RCS_THRUSTERS,
    MissionProfile, NavEstimate, SensorFrame, TimeNs,
};
use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector3};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sim_models::env::earth::{
    OMEGA_EARTH, RE, eci_to_ecef, enu_basis, geodetic_to_ecef, geometric_to_geopotential,
};
use sim_models::env::{Atmosphere, ConstantWind, Gravity, PointMassJ2, Us76Extended, Vacuum, Wind};
use sim_models::faults::{
    ActuatorFaults, DegradedEngine, ExtraNoise, FAULT_NOISE_SEED_ID, FailedEngine, FaultSpec,
    FaultedSensor, SensorFaultMode,
};
use sim_models::sensors::{SensorModel, Truth};
use sim_models::vehicle::{
    Aero, ConfigError, Engine, EngineMount, EngineOutput, FINS, FinActuator, FinDeploy, FinFlow,
    GearAero, GearState, GridFins, LEGS, LandingGear, MassProperties, MassProps, RcsModel,
    SensorsConfig, VehicleConfig, fixed_engine_loads, structural_probes,
};
use std::collections::VecDeque;
use std::fmt;

/// Air-relative velocity below which the aerodynamic forces are zero, m/s.
pub const MIN_AIRSPEED: f64 = 1e-3;

/// Sutton-Graves stagnation heating constant for air, SI units
/// (`q = K sqrt(rho / R_n) v^3`, W/m^2).
pub const HEAT_K_SUTTON_GRAVES: f64 = 1.7415e-4;
/// Nose radius of the heating proxy, m.
pub const HEAT_NOSE_RADIUS_M: f64 = 1.0;

/// Sutton-Graves stagnation heating proxy, W/m^2, at density `density`
/// (kg/m^3) and air-relative speed `speed` (m/s).
pub fn heat_proxy(density: f64, speed: f64) -> f64 {
    HEAT_K_SUTTON_GRAVES * (density / HEAT_NOSE_RADIUS_M).sqrt() * speed * speed * speed
}

/// Largest loads of a run, from the true state (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Peaks {
    /// Dynamic pressure `0.5 rho |v_air|^2`, Pa.
    pub max_q_pa: f64,
    /// Heating proxy ([`heat_proxy`]), W/m^2.
    pub max_heat_w_m2: f64,
    /// Norm of the specific force (non-gravitational forces / mass), m/s^2.
    pub max_specific_force_mps2: f64,
}

impl Peaks {
    /// Folds in the loads `fz` and the specific force norm of one state.
    /// NaN values are ignored (`f64::max`).
    fn update(&mut self, fz: &TickForces, specific_force: f64) {
        self.max_q_pa = self.max_q_pa.max(fz.q_pa);
        self.max_heat_w_m2 = self.max_heat_w_m2.max(fz.heat_w_m2);
        self.max_specific_force_mps2 = self.max_specific_force_mps2.max(specific_force);
    }
}

#[derive(Debug)]
pub enum SimError {
    InvalidScenario(ScenarioError),
    InvalidVehicle(ConfigError),
    /// A rate (FSW, telemetry or sensor) does not divide `physics_hz`.
    InvalidRate(String),
    /// A model declares unusable parameters (e.g. non-finite latency,
    /// repeated `seed_id` across two sensors).
    InvalidModel(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScenario(e) => write!(f, "{e}"),
            Self::InvalidVehicle(e) => write!(f, "{e}"),
            Self::InvalidRate(s) => write!(f, "invalid rate: {s}"),
            Self::InvalidModel(s) => write!(f, "invalid model: {s}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Why the run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    /// `duration_s` reached (with or without a contact).
    Timeout,
    /// At rest on the legs after the first contact.
    Settled,
    /// Tilt above `TIP_OVER_DEG` after the first contact.
    TippedOver,
    /// A leg load above `leg_max_load_n`.
    LegFailure,
    /// A structural probe or an unlocked foot hit the ground.
    StructuralImpact,
    /// Not settled `SETTLE_TIMEOUT_S` after the first contact.
    SettleTimeout,
}

impl EndReason {
    /// Telemetry code, 1..=6 in the order of `telemetry::END_REASONS`.
    pub const fn code(self) -> u32 {
        match self {
            Self::Timeout => 1,
            Self::Settled => 2,
            Self::TippedOver => 3,
            Self::LegFailure => 4,
            Self::StructuralImpact => 5,
            Self::SettleTimeout => 6,
        }
    }
}

/// State at the end of the run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EndState {
    pub t: f64,
    pub tilt_deg: f64,
    /// Horizontal distance of the foot-plane centre from the pad, m.
    pub foot_offset_m: f64,
    /// Bit i set: leg i + 1 failed.
    pub failed_legs: u8,
    /// Largest leg normal load of the run, N.
    pub peak_leg_load_n: f64,
    /// Ground-relative CG speed, m/s, and body rate relative to the Earth, deg/s.
    pub speed_mps: f64,
    pub rate_deg_s: f64,
}

/// State at the first ground contact of any foot or probe, linearly
/// interpolated to the crossing of the lowest point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchdownState {
    pub t: f64,
    /// Ground-relative velocity in the pad ENU frame, m/s.
    pub vel_enu: Vector3<f64>,
    /// Angle between body +x and the local vertical, degrees.
    pub tilt_deg: f64,
    /// Horizontal distance (E, N) of the foot-plane centre from the pad, m.
    pub horiz_offset_m: f64,
    pub prop_mass: f64,
    /// Geometric altitude of the lowest contact point (feet and probes) of
    /// the interpolated state (~0; negative only for a contact at t = 0), m.
    pub alt: f64,
    /// Geometric altitude of the CG of the interpolated state, m.
    pub cg_alt: f64,
    /// Inertial angular velocity in body axes, rad/s (interpolated state).
    pub omega_b: Vector3<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunResult {
    pub telemetry: Telemetry,
    pub end: EndReason,
    pub touchdown: Option<TouchdownState>,
    /// Last state read by the FSW.
    pub final_status: FswStatus,
    /// Time `t` of the first FSW step after which `status.mode == Abort`.
    pub first_abort_t: Option<f64>,
    /// Minimum `onset_s` among the faults with `onset_s` <= the final time of the run.
    pub fault_onset_t: Option<f64>,
    pub end_state: EndState,
    /// Largest loads of the run.
    pub peaks: Peaks,
}

/// Aerodynamic loads in body axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeroLoads {
    pub force_b: Vector3<f64>,
    /// Torque about the CG, body axes.
    pub torque_b: Vector3<f64>,
    pub mach: f64,
    /// Total angle of attack in [0, pi], rad.
    pub aoa: f64,
}

/// Aerodynamic forces from the air-relative velocity in body axes.
///
/// The gear increment `gear` is applied to the table coefficients
/// ([`GearAero::apply`]); `GearAero::NONE` leaves them unchanged.
///
/// Returns zero (including Mach and aoa) if `|v_rel_b| < MIN_AIRSPEED` or it is not
/// finite.
pub fn aero_loads(
    aero: &dyn Aero,
    gear: &GearAero,
    v_rel_b: &Vector3<f64>,
    density: f64,
    speed_of_sound: f64,
    ref_area: f64,
    cg_x: f64,
) -> AeroLoads {
    let v = v_rel_b.norm();
    if !(v >= MIN_AIRSPEED && v.is_finite()) {
        return AeroLoads {
            force_b: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mach: 0.0,
            aoa: 0.0,
        };
    }
    let mach = if speed_of_sound > 0.0 {
        v / speed_of_sound
    } else {
        0.0
    };
    let aoa = (v_rel_b.x / v).clamp(-1.0, 1.0).acos();
    let c = gear.apply(aero.coeffs(mach, aoa), aoa, ref_area);
    let qs = 0.5 * density * v * v * ref_area;
    let axial = Vector3::new(-c.ca * qs, 0.0, 0.0);
    let cross = Vector3::new(0.0, v_rel_b.y, v_rel_b.z);
    let cross_n = cross.norm();
    let normal = if cross_n > 0.0 {
        -cross / cross_n * (c.cn * qs)
    } else {
        Vector3::zeros()
    };
    // The axial force passes through the x axis: only the normal one generates torque.
    let torque_b = Vector3::new(c.xcp - cg_x, 0.0, 0.0).cross(&normal);
    AeroLoads {
        force_b: axial + normal,
        torque_b,
        mach,
        aoa,
    }
}

/// Force and torque (about the CG) of the thrust in body axes.
/// `gimbal = [pitch about y, yaw about z]`, rad.
pub fn thrust_loads(thrust: f64, gimbal: [f64; 2], cg_x: f64) -> (Vector3<f64>, Vector3<f64>) {
    let (sp, cp) = gimbal[0].sin_cos();
    let (sy, cy) = gimbal[1].sin_cos();
    // Rz(yaw) * Ry(pitch) * x
    let f = Vector3::new(cy * cp, sy * cp, -sp) * thrust;
    let r = Vector3::new(-cg_x, 0.0, 0.0);
    (f, r.cross(&f))
}

/// Actuator limits used to sanitize an FSW command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandLimits {
    /// Gimbal limit per axis, rad.
    pub max_gimbal: f64,
    /// Engines of the vehicle: `engine_mask` bits at or above it are cleared.
    pub n_engines: usize,
    /// RCS thrusters of the vehicle: `rcs_mask` bits at or above it are cleared.
    pub n_rcs: usize,
    /// Grid-fin deflection limit, rad (0 without grid fins).
    pub max_fin_rad: f64,
}

/// Mask with the `n` lowest of `width` bits set.
fn low_bits(n: usize, width: u32) -> u32 {
    if n >= width as usize {
        u32::MAX >> (32 - width)
    } else {
        (1u32 << n) - 1
    }
}

/// Sanitizes an FSW command against the actuator limits `lim`.
///
/// - non-finite throttle: engine off, throttle 0, +1 to the counter;
/// - non-finite gimbal: 0, +1 to the counter per axis;
/// - non-finite fin deflection: 0, +1 to the counter per fin;
/// - finite out-of-range values: clamp (throttle in [0, 1], gimbal in
///   [-max_gimbal, max_gimbal], fins in [-max_fin_rad, max_fin_rad])
///   without counting;
/// - engine and RCS bits above the configured counts: cleared without
///   counting;
/// - gear and `fins_deploy`: copied.
pub fn sanitize_command_ext(raw: &CommandFrame, lim: &CommandLimits) -> (CommandFrame, u32) {
    let mut invalid = 0;
    let (engine_on, throttle) = if raw.throttle.is_finite() {
        (raw.engine_on, raw.throttle.clamp(0.0, 1.0))
    } else {
        invalid += 1;
        (false, 0.0)
    };
    let mut axis = |x: f64, max: f64| {
        if x.is_finite() {
            x.clamp(-max, max)
        } else {
            invalid += 1;
            0.0
        }
    };
    let gimbal_pitch_rad = axis(raw.gimbal_pitch_rad, lim.max_gimbal);
    let gimbal_yaw_rad = axis(raw.gimbal_yaw_rad, lim.max_gimbal);
    let fin_deflection_rad = raw.fin_deflection_rad.map(|d| axis(d, lim.max_fin_rad));
    // The masks fit their field: `low_bits(_, 16)` <= u16::MAX, `(_, 8)` <= u8::MAX.
    let engine_mask = raw.engine_mask & low_bits(lim.n_engines, u16::BITS) as u16;
    let rcs_mask = raw.rcs_mask & low_bits(lim.n_rcs, u8::BITS) as u8;
    (
        CommandFrame {
            engine_on,
            throttle,
            gimbal_pitch_rad,
            gimbal_yaw_rad,
            gear: raw.gear,
            engine_mask,
            rcs_mask,
            fins_deploy: raw.fins_deploy,
            fin_deflection_rad,
        },
        invalid,
    )
}

/// Sanitizes an FSW command for the single-engine M1 vehicle:
/// [`sanitize_command_ext`] with one engine, no RCS and no grid fins.
///
/// - non-finite throttle: engine off, throttle 0, +1 to the counter;
/// - non-finite gimbal: 0, +1 to the counter per axis;
/// - finite out-of-range values: clamp (throttle in [0, 1], gimbal in
///   [-max_gimbal, max_gimbal]) without counting.
pub fn sanitize_command(raw: &CommandFrame, max_gimbal: f64) -> (CommandFrame, u32) {
    sanitize_command_ext(
        raw,
        &CommandLimits {
            max_gimbal,
            n_engines: 1,
            n_rcs: 0,
            max_fin_rad: 0.0,
        },
    )
}

/// Every how many physics ticks an event at `rate` Hz fires.
fn ticks_per(physics_hz: u32, rate: f64, name: &str) -> Result<u64, SimError> {
    let ok = rate.is_finite()
        && rate >= 1.0
        && rate.fract() == 0.0
        && rate <= f64::from(physics_hz)
        && physics_hz.is_multiple_of(rate as u32);
    if !ok {
        return Err(SimError::InvalidRate(format!(
            "{name} = {rate} Hz does not divide physics_hz = {physics_hz}"
        )));
    }
    Ok(u64::from(physics_hz / rate as u32))
}

/// Latency in physics ticks, rounded to the nearest tick.
fn latency_ticks(physics_hz: u32, latency_s: f64, name: &str) -> Result<u64, SimError> {
    let ticks = latency_s * f64::from(physics_hz);
    if !(latency_s.is_finite() && latency_s >= 0.0 && ticks <= 1e9) {
        return Err(SimError::InvalidModel(format!(
            "{name}: latency_s = {latency_s} must be finite, >= 0 and below 1e9 ticks"
        )));
    }
    Ok(ticks.round() as u64)
}

fn ns_at(tick: u64, hz: u64) -> TimeNs {
    TimeNs((u128::from(tick) * 1_000_000_000 / u128::from(hz)) as u64)
}

/// Copies into `dst` the fields present in `src` (the most recent measurement wins).
fn merge(dst: &mut SensorFrame, src: &SensorFrame) {
    if src.imu.is_some() {
        dst.imu = src.imu;
    }
    if src.gnss.is_some() {
        dst.gnss = src.gnss;
    }
    if src.radar.is_some() {
        dst.radar = src.radar;
    }
    if src.gear.is_some() {
        dst.gear = src.gear;
    }
    if src.fins.is_some() {
        dst.fins = src.fins;
    }
}

/// Physical models and sensors used by the loop, behind traits: replacing or
/// decorating them (e.g. injected faults) requires no changes to the core.
pub struct SimModels {
    pub mass: Box<dyn MassProperties>,
    /// Engines of the cluster: index `i` is bit `i` of the engine mask and
    /// mount `i` of the vehicle (engine 0 = centre, gimballed).
    pub engines: Vec<Box<dyn Engine>>,
    /// Cold-gas RCS, if the vehicle has one.
    pub rcs: Option<RcsModel>,
    /// Grid fins, if the vehicle has them.
    pub fins: Option<GridFins>,
    pub aero: Box<dyn Aero>,
    pub atmosphere: Box<dyn Atmosphere>,
    pub gravity: Box<dyn Gravity>,
    pub wind: Box<dyn Wind>,
    /// On-board sensors. Rate, latency and seed are read from the model.
    pub sensors: Vec<Box<dyn SensorModel>>,
}

impl SimModels {
    /// Default models: mass, engines (one copy of `[engine]` per mount),
    /// RCS, grid fins, aerodynamics and sensors from the vehicle;
    /// US76 atmosphere with the isothermal tail above 86 km
    /// ([`Us76Extended`], identical to `UsStd1976` below it; vacuum if
    /// `env.atmosphere = false`), J2 gravity and constant wind from the
    /// scenario.
    pub fn from_config(vehicle: &VehicleConfig, scenario: &Scenario) -> Result<Self, SimError> {
        let aero = vehicle.aero().map_err(SimError::InvalidVehicle)?;
        let atmosphere: Box<dyn Atmosphere> = if scenario.env.atmosphere {
            Box::new(Us76Extended)
        } else {
            Box::new(Vacuum)
        };
        let engines = vehicle
            .engine_mounts()
            .iter()
            .map(|_| Box::new(vehicle.engine()) as Box<dyn Engine>)
            .collect();
        let mut models = Self {
            mass: Box::new(vehicle.mass_model()),
            engines,
            rcs: vehicle.rcs_model(),
            fins: vehicle.grid_fins(),
            aero: Box::new(aero),
            atmosphere,
            gravity: Box::new(PointMassJ2::EARTH),
            wind: Box::new(ConstantWind(Vector3::from(scenario.env.wind_enu_mps))),
            sensors: vehicle.sensor_models(),
        };
        models.apply_faults(scenario, &vehicle.sensors)?;
        Ok(models)
    }

    /// Wraps with the scenario's fault decorators the sensor with the
    /// same name and the engines (`ThrustLoss` on engine 0, `EngineOut` on
    /// its engine). A fault on a sensor, engine, RCS or grid fin absent from
    /// the models gives `InvalidModel` (and changes nothing). The RCS and fin
    /// faults are applied by the loop ([`ActuatorFaults`]).
    pub fn apply_faults(
        &mut self,
        scenario: &Scenario,
        sensors: &SensorsConfig,
    ) -> Result<(), SimError> {
        let absent =
            |what: String| Err(SimError::InvalidModel(format!("fault on an absent {what}")));
        for f in &scenario.faults {
            match *f {
                FaultSpec::SensorStuck { sensor, .. } | FaultSpec::SensorNoise { sensor, .. }
                    if !self.sensors.iter().any(|m| m.name() == sensor.name()) =>
                {
                    return absent(format!("sensor: {}", sensor.name()));
                }
                FaultSpec::ThrustLoss { .. } if self.engines.is_empty() => {
                    return absent("engine: 0".into());
                }
                FaultSpec::EngineOut { engine, .. }
                    if usize::from(engine) >= self.engines.len() =>
                {
                    return absent(format!("engine: {engine}"));
                }
                FaultSpec::RcsStuckOff { .. } if self.rcs.is_none() => {
                    return absent("RCS".into());
                }
                FaultSpec::FinStuck { fin, .. }
                    if self.fins.is_none() || usize::from(fin) >= FINS =>
                {
                    return absent(format!("grid fin: {fin}"));
                }
                _ => {}
            }
        }
        for f in &scenario.faults {
            match *f {
                FaultSpec::SensorStuck { sensor, onset_s } => {
                    self.wrap_sensor(scenario, sensor.name(), SensorFaultMode::Stuck, onset_s);
                }
                FaultSpec::SensorNoise {
                    sensor,
                    onset_s,
                    factor,
                } => {
                    let n = ExtraNoise::for_sensor(sensors, sensor, factor);
                    self.wrap_sensor(scenario, sensor.name(), SensorFaultMode::Noise(n), onset_s);
                }
                FaultSpec::ThrustLoss { onset_s, factor } => {
                    let e = &mut self.engines[0];
                    let inner = std::mem::replace(e, Box::new(NoEngine));
                    *e = Box::new(DegradedEngine::new(inner, onset_s, factor));
                }
                FaultSpec::EngineOut { engine, onset_s } => {
                    let e = &mut self.engines[usize::from(engine)];
                    let inner = std::mem::replace(e, Box::new(NoEngine));
                    *e = Box::new(FailedEngine::new(inner, onset_s));
                }
                FaultSpec::RcsStuckOff { .. } | FaultSpec::FinStuck { .. } => {}
            }
        }
        Ok(())
    }

    fn wrap_sensor(&mut self, scenario: &Scenario, name: &str, mode: SensorFaultMode, onset: f64) {
        let old = std::mem::take(&mut self.sensors);
        self.sensors = old
            .into_iter()
            .map(|m| {
                if m.name() == name {
                    let seed = scenario.seed ^ FAULT_NOISE_SEED_ID ^ m.seed_id();
                    Box::new(FaultedSensor::new(m, mode, onset, seed)) as Box<dyn SensorModel>
                } else {
                    m
                }
            })
            .collect();
    }
}

/// Temporary placeholder while the real engine is being wrapped.
struct NoEngine;

impl Engine for NoEngine {
    fn output(&self, _: f64, _: f64, _: f64) -> EngineOutput {
        EngineOutput {
            thrust: 0.0,
            mdot: 0.0,
        }
    }
}

/// Air data at a point.
struct Air {
    density: f64,
    pressure: f64,
    speed_of_sound: f64,
    /// Air-relative velocity, ECI.
    v_rel_i: Vector3<f64>,
}

/// Loads evaluated at the start of a tick.
struct TickForces {
    /// Non-gravitational forces (thrust + RCS + aero + feet) in body axes.
    nongrav_b: Vector3<f64>,
    /// Foot loads of the gear snapshot used for the tick.
    feet: FeetLoads,
    /// Force and torque of the engines and the RCS, constant within the tick.
    thrust_f_b: Vector3<f64>,
    thrust_t_b: Vector3<f64>,
    /// Propellant flow of the lit engines, kg/s.
    mdot: f64,
    /// Total engine thrust, N.
    thrust: f64,
    /// Bit i: engine i producing thrust.
    lit_mask: u32,
    mach: f64,
    /// The tick's flow rate exhausts the propellant.
    exhausts: bool,
    /// Dynamic pressure of the state, Pa.
    q_pa: f64,
    /// Total angle of attack of the state, deg (0 below `MIN_AIRSPEED`).
    aoa_deg: f64,
    /// Heating proxy of the state, W/m^2.
    heat_w_m2: f64,
}

#[derive(Debug, Clone, Copy)]
struct Schedule {
    hz: u64,
    fsw: u64,
    telemetry: u64,
    end_tick: u64,
}

/// Cadence and latency of a sensor, in physics ticks.
#[derive(Debug, Clone, Copy)]
struct SensorSlot {
    every: u64,
    latency: u64,
}

/// Per-run state of a sensor: generator and measurements awaiting delivery.
struct SensorRun {
    rng: ChaCha8Rng,
    slot: SensorSlot,
    /// `(delivery tick, measurement)` in delivery order.
    queue: VecDeque<(u64, SensorFrame)>,
}

/// Grid-fin state: deploy fraction and deflections (rad).
#[derive(Clone, Copy, Debug, PartialEq)]
struct FinPose {
    deploy: f64,
    angles: [f64; FINS],
}

/// Actuator state in effect for a tick (after the step (3) update).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Actuation {
    /// Actual throttle of each engine (0 = off); only the first
    /// `engines.len()` entries are used.
    levels: [f64; MAX_ENGINES],
    /// Gimbal of engine 0 `[pitch, yaw]`, rad.
    gimbal: [f64; 2],
    /// RCS valves open this tick (command, fault and gas applied).
    rcs_mask: u8,
    /// Fraction of the tick the RCS fires: 1, below 1 only on the tick that
    /// exhausts the gas.
    rcs_scale: f64,
    fin: FinPose,
}

/// Everything a row records beyond the true state.
#[derive(Clone, Copy)]
struct LogCtx {
    cmd: CommandFrame,
    status: FswStatus,
    invalid: u32,
    /// Actuators after the last update.
    act: Actuation,
    /// Cumulative RCS gas used, kg.
    rcs_gas_used: f64,
    /// Last measurement delivered by each sensor.
    sensors: SensorFrame,
    estimate: Option<NavEstimate>,
    debug: FswDebug,
    /// Gear actuator state after the last update.
    gear: GearState,
    /// Failed legs.
    failed: [bool; LEGS],
}

impl LogCtx {
    fn snapshot(&self) -> GearSnapshot {
        GearSnapshot {
            pos: self.gear.pos,
            locked: self.gear.locked,
            failed: self.failed,
        }
    }
}

/// Contact bookkeeping of a run.
struct ContactRun {
    touchdown: Option<TouchdownState>,
    peak_leg_load_n: f64,
}

/// Simulation of a booster with an external flight software.
pub struct Simulation {
    vehicle: VehicleConfig,
    scenario: Scenario,
    models: SimModels,
    sched: Schedule,
    slots: Vec<SensorSlot>,
    pad_lat: f64,
    pad_lon: f64,
    /// ENU origin (pad at altitude 0), ECEF.
    pad_origin: Vector3<f64>,
    /// E, N, U columns of the pad in ECEF.
    pad_enu: Matrix3<f64>,
    /// ECEF -> ENU rotation of the pad.
    q_enu_ecef: UnitQuaternion<f64>,
    gear: LandingGear,
    /// Structural probes, body axes from the nozzle exit centre.
    probes: Vec<Vector3<f64>>,
    /// Upper bound of the distance of any probe or foot (any gear position)
    /// from the nozzle exit centre, m.
    reach_m: f64,
    /// RK4 sub-steps of a contact tick.
    contact_substeps: u32,
    /// Fault hook: the gear never locks.
    gear_lock_fails: bool,
    /// Engine mount points, one per entry of `models.engines`.
    mounts: Vec<EngineMount>,
    /// RCS and grid-fin faults of the scenario.
    act_faults: ActuatorFaults,
}

impl Simulation {
    /// Creates the simulation with the default models ([`SimModels::from_config`]).
    ///
    /// Errors: invalid scenario, invalid vehicle (including non-positive
    /// dry inertia, which would make the dynamics singular) or a
    /// rate (FSW, telemetry, sensors) that does not divide `physics_hz`.
    pub fn new(vehicle: VehicleConfig, scenario: Scenario) -> Result<Self, SimError> {
        scenario.validate().map_err(SimError::InvalidScenario)?;
        vehicle.validate().map_err(SimError::InvalidVehicle)?;
        let models = SimModels::from_config(&vehicle, &scenario)?;
        Self::with_models(vehicle, scenario, models)
    }

    /// Creates the simulation with caller-chosen models. The vehicle
    /// provides geometry, dry inertia, engine mounts and actuators (gimbal,
    /// throttle).
    ///
    /// Errors as [`Simulation::new`], plus `InvalidModel` for invalid
    /// latencies, repeated `seed_id` across sensors, an engine count that
    /// differs from the vehicle's mounts, or an unusable RCS.
    pub fn with_models(
        vehicle: VehicleConfig,
        scenario: Scenario,
        models: SimModels,
    ) -> Result<Self, SimError> {
        scenario.validate().map_err(SimError::InvalidScenario)?;
        vehicle.validate().map_err(SimError::InvalidVehicle)?;
        if vehicle.mass.dry_inertia.iter().any(|&i| i <= 0.0) {
            return Err(SimError::InvalidVehicle(ConfigError::Invalid(
                "mass.dry_inertia: every component must be > 0".into(),
            )));
        }
        let mounts = vehicle.engine_mounts();
        if models.engines.len() != mounts.len() || mounts.len() > MAX_ENGINES {
            return Err(SimError::InvalidModel(format!(
                "engines: {} models for {} mounts (at most {MAX_ENGINES})",
                models.engines.len(),
                mounts.len()
            )));
        }
        if let Some(r) = &models.rcs {
            let ok = r.thrusters.len() <= MAX_RCS_THRUSTERS
                && r.isp_s.is_finite()
                && r.isp_s > 0.0
                && r.gas_mass_kg.is_finite()
                && r.gas_mass_kg >= 0.0
                && r.thrusters.iter().all(|t| {
                    t.thrust_n.is_finite()
                        && t.thrust_n >= 0.0
                        && t.pos_b.iter().all(|x| x.is_finite())
                        && t.dir_b.iter().all(|x| x.is_finite())
                });
            if !ok {
                return Err(SimError::InvalidModel(format!(
                    "rcs: at most {MAX_RCS_THRUSTERS} finite thrusters, isp > 0, gas >= 0"
                )));
            }
        }
        let r = &scenario.rates;
        let p = r.physics_hz;
        let end_tick = (scenario.duration_s * f64::from(p)).round() as u64;
        if end_tick == 0 {
            return Err(SimError::InvalidScenario(ScenarioError::Invalid(
                "duration_s: shorter than one tick".into(),
            )));
        }
        let sched = Schedule {
            hz: u64::from(p),
            fsw: ticks_per(p, f64::from(r.fsw_hz), "fsw_hz")?,
            telemetry: ticks_per(p, f64::from(r.telemetry_hz), "telemetry_hz")?,
            end_tick,
        };
        let mut slots = Vec::with_capacity(models.sensors.len());
        let mut ids: Vec<u64> = Vec::with_capacity(models.sensors.len());
        for m in &models.sensors {
            let every = ticks_per(p, m.rate_hz(), m.name())?;
            let latency = latency_ticks(p, m.latency_s(), m.name())?;
            if ids.contains(&m.seed_id()) {
                return Err(SimError::InvalidModel(format!(
                    "{}: seed_id {:#x} already used by another sensor",
                    m.name(),
                    m.seed_id()
                )));
            }
            ids.push(m.seed_id());
            slots.push(SensorSlot { every, latency });
        }
        let pad_lat = scenario.pad_lat_deg.to_radians();
        let pad_lon = scenario.pad_lon_deg.to_radians();
        let pad_enu = enu_basis(pad_lat, pad_lon);
        let gear = vehicle.landing_gear();
        let probes = structural_probes(&vehicle.geometry, vehicle.landing_gear.probe_spacing_m);
        let leg_reach = (0..LEGS)
            .map(|i| gear.hinge_body(i).norm() + gear.leg_length_m())
            .fold(0.0, f64::max);
        let reach_m = probes.iter().map(|p| p.norm()).fold(leg_reach, f64::max);
        let lambda_max =
            friction_roll_lambda_max(&vehicle.landing_gear, vehicle.mass.dry_inertia[0]);
        let contact_substeps = contact_substeps(1.0 / f64::from(p), lambda_max);
        Ok(Self {
            gear,
            probes,
            reach_m,
            contact_substeps,
            gear_lock_fails: false,
            mounts,
            act_faults: ActuatorFaults::from_specs(&scenario.faults),
            models,
            sched,
            slots,
            pad_lat,
            pad_lon,
            pad_origin: geodetic_to_ecef(pad_lat, pad_lon, 0.0),
            pad_enu,
            q_enu_ecef: UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
                pad_enu.transpose(),
            )),
            vehicle,
            scenario,
        })
    }

    pub fn scenario(&self) -> &Scenario {
        &self.scenario
    }

    /// Fault hook: the gear of the next runs never locks.
    pub fn set_gear_lock_failure(&mut self, fails: bool) {
        self.gear_lock_fails = fails;
    }

    /// Altitudes above the sphere of the four feet of state `s` at gear
    /// position `pos`, m.
    pub fn foot_altitudes(&self, s: &RigidBodyState, pos: f64) -> [f64; LEGS] {
        let cg_x = self.models.mass.properties(s.prop_mass).cg_x;
        std::array::from_fn(|i| self.point_altitude(s, cg_x, &self.gear.foot_body(i, pos)))
    }

    /// Initial state in ECI (= ECEF at t = 0), from [`initial_pose`].
    ///
    /// Attitude `tilt`: at tilt 0 the body has +x = Up, +y = East, +z = North;
    /// the nose is then tilted by `tilt_deg` towards the azimuth
    /// `tilt_azimuth_deg` (from north towards east). `prograde`/`retrograde`:
    /// body +x along/against the air-relative velocity. `frame` selects the
    /// pad or the local ENU basis. `omega_b` is taken as is, as the inertial
    /// angular velocity.
    pub fn initial_state(&self) -> RigidBodyState {
        let i = &self.scenario.initial;
        let pad = PadGeometry {
            lat: self.pad_lat,
            lon: self.pad_lon,
            origin_ecef: self.pad_origin,
        };
        let (pos, vel, att) = initial_pose(i, self.scenario.env.wind_enu_mps, &pad);
        RigidBodyState {
            pos_i: pos,
            vel_i: vel,
            att_ib: att,
            omega_b: Vector3::from(i.omega_b),
            prop_mass: i.prop_mass_kg,
        }
    }

    fn air(&self, s: &RigidBodyState, t: f64) -> Air {
        let r = s.pos_i.norm();
        let alt = r - RE;
        let v_ground = s.vel_i - earth_rate().cross(&s.pos_i);
        let atm = self
            .models
            .atmosphere
            .sample(geometric_to_geopotential(alt));
        // Local ENU basis expressed in ECI: lat/lon computed from the inertial
        // position (the Earth's rotation is about z).
        let lat = (s.pos_i.z / r).clamp(-1.0, 1.0).asin();
        let lon = s.pos_i.y.atan2(s.pos_i.x);
        let wind_i = enu_basis(lat, lon) * self.models.wind.wind_enu(alt, t);
        Air {
            density: atm.density,
            pressure: atm.pressure,
            speed_of_sound: atm.speed_of_sound,
            v_rel_i: v_ground - wind_i,
        }
    }

    /// Body, gear and grid-fin aerodynamic loads. The fins are skipped (not
    /// summed) when stowed (`fin.deploy == 0`) or absent.
    fn aero_at(
        &self,
        s: &RigidBodyState,
        air: &Air,
        cg_x: f64,
        gear: &GearAero,
        fin: &FinPose,
    ) -> AeroLoads {
        let v_rel_b = s.att_ib.inverse_transform_vector(&air.v_rel_i);
        if air.density <= 0.0 {
            return AeroLoads {
                force_b: Vector3::zeros(),
                torque_b: Vector3::zeros(),
                mach: 0.0,
                aoa: 0.0,
            };
        }
        let mut a = aero_loads(
            self.models.aero.as_ref(),
            gear,
            &v_rel_b,
            air.density,
            air.speed_of_sound,
            self.vehicle.geometry.ref_area,
            cg_x,
        );
        if fin.deploy > 0.0
            && let Some(g) = &self.models.fins
        {
            let flow = FinFlow {
                v_rel_b,
                density: air.density,
                mach: a.mach,
            };
            let (f, t) = g.loads(fin.deploy, fin.angles, &flow, cg_x);
            a.force_b += f;
            a.torque_b += t;
        }
        let k = self.scenario.dispersions.aero_scale;
        if k != 1.0 {
            // Body, gear and fin aero together: the gear increment and the
            // fin loads are in `a`.
            a.force_b *= k;
            a.torque_b *= k;
        }
        a
    }

    /// Dynamic pressure (Pa), total angle of attack (deg) and heating proxy
    /// (W/m^2) of state `s` in the air `air`, unscaled by the dispersions.
    fn flight_loads(s: &RigidBodyState, air: &Air) -> (f64, f64, f64) {
        let v = air.v_rel_i.norm();
        let q = 0.5 * air.density * v * v;
        let aoa_deg = if v >= MIN_AIRSPEED && v.is_finite() {
            // atan2 keeps full precision near 0 and 180 deg.
            let vb = s.att_ib.inverse_transform_vector(&air.v_rel_i);
            vb.y.hypot(vb.z).atan2(vb.x).to_degrees()
        } else {
            0.0
        };
        (q, aoa_deg, heat_proxy(air.density, v))
    }

    /// Thrust and flow of engine `i` at throttle `level`, with the thrust
    /// dispersion.
    fn engine_output(
        &self,
        i: usize,
        level: f64,
        t: f64,
        p_amb: f64,
        prop_mass: f64,
    ) -> (f64, f64) {
        let out = self.models.engines[i].output_at(t, level, p_amb, prop_mass);
        let (mut thrust, mut mdot) = (out.thrust.max(0.0), out.mdot.max(0.0));
        let ks = self.scenario.dispersions.thrust_scale;
        if ks != 1.0 {
            // Engine dispersion: thrust and flow rate together (same Isp).
            thrust *= ks;
            mdot *= ks;
        }
        (thrust, mdot)
    }

    /// Loads with the actuators `act` and the gear `gear`.
    fn forces(
        &self,
        s: &RigidBodyState,
        act: &Actuation,
        mp: &MassProps,
        dt: f64,
        t: f64,
        gear: &GearSnapshot,
    ) -> TickForces {
        let air = self.air(s, t);
        // Engine 0 always goes through the single-engine path; the other
        // engines only when lit, so an M1 run sums nothing extra.
        let n = self.models.engines.len();
        let mut thrusts = [0.0; MAX_ENGINES];
        let (thrust0, mut mdot) =
            self.engine_output(0, act.levels[0], t, air.pressure, s.prop_mass);
        thrusts[0] = thrust0;
        for (i, (th, &level)) in thrusts[..n].iter_mut().zip(&act.levels).enumerate().skip(1) {
            if level > 0.0 {
                let (thrust_i, md) = self.engine_output(i, level, t, air.pressure, s.prop_mass);
                *th = thrust_i;
                mdot += md;
            }
        }
        let prop = s.prop_mass.max(0.0);
        let exhausts = mdot > 0.0 && mdot * dt >= prop;
        if exhausts {
            // The propellant runs out within the tick: impulse and mass scaled.
            let k = prop / (mdot * dt);
            for th in &mut thrusts[..n] {
                *th *= k;
            }
            mdot *= k;
        }
        let (mut thrust_f_b, mut thrust_t_b) = thrust_loads(thrusts[0], act.gimbal, mp.cg_x);
        let mut thrust = thrusts[0];
        let mut lit_mask = u32::from(thrusts[0] > 0.0);
        for (i, (&th, mount)) in thrusts[..n].iter().zip(&self.mounts).enumerate().skip(1) {
            if th > 0.0 {
                let (f, tq) = fixed_engine_loads(th, mount, mp.cg_x);
                thrust_f_b += f;
                thrust_t_b += tq;
                thrust += th;
                lit_mask |= 1 << i;
            }
        }
        if act.rcs_mask != 0
            && let Some(r) = &self.models.rcs
        {
            let (mut f, mut tq) = r.loads(act.rcs_mask, mp.cg_x);
            if act.rcs_scale != 1.0 {
                f *= act.rcs_scale;
                tq *= act.rcs_scale;
            }
            thrust_f_b += f;
            thrust_t_b += tq;
        }
        let a = self.aero_at(s, &air, mp.cg_x, &self.gear.aero(gear.pos), &act.fin);
        let feet = feet_loads(s, mp.cg_x, &self.gear, gear);
        let (q_pa, aoa_deg, heat_w_m2) = Self::flight_loads(s, &air);
        TickForces {
            nongrav_b: thrust_f_b + a.force_b + feet.force_b,
            feet,
            thrust_f_b,
            thrust_t_b,
            mdot,
            thrust,
            lit_mask,
            mach: a.mach,
            exhausts,
            q_pa,
            aoa_deg,
            heat_w_m2,
        }
    }

    /// Body point `p_body` (origin at the nozzle exit centre) in ECI.
    fn point_i(&self, s: &RigidBodyState, cg_x: f64, p_body: &Vector3<f64>) -> Vector3<f64> {
        s.pos_i
            + s.att_ib
                .transform_vector(&(p_body - Vector3::new(cg_x, 0.0, 0.0)))
    }

    /// Geometric altitude of a body point above the sphere, m.
    fn point_altitude(&self, s: &RigidBodyState, cg_x: f64, p_body: &Vector3<f64>) -> f64 {
        self.point_i(s, cg_x, p_body).norm() - RE
    }

    /// Altitude of the nozzle exit centre (radar mount), m.
    fn nozzle_altitude(&self, s: &RigidBodyState) -> f64 {
        let cg_x = self.models.mass.properties(s.prop_mass).cg_x;
        self.point_altitude(s, cg_x, &Vector3::zeros())
    }

    /// Altitude of the foot-plane centre (`base_altitude` in telemetry), m.
    fn foot_plane_altitude(&self, s: &RigidBodyState) -> f64 {
        let cg_x = self.models.mass.properties(s.prop_mass).cg_x;
        self.point_altitude(s, cg_x, &self.gear.foot_plane_body())
    }

    /// Body points of the feet at gear position `pos`.
    fn foot_points(&self, pos: f64) -> [Vector3<f64>; LEGS] {
        std::array::from_fn(|i| self.gear.foot_body(i, pos))
    }

    /// `true` if no probe or foot of `s` can be within 1 m of the ground
    /// (CG higher than the reach of every point plus 1 m): the probe checks
    /// are skipped.
    fn far_from_ground(&self, s: &RigidBodyState, cg_x: f64) -> bool {
        s.pos_i.norm() - RE > self.reach_m + cg_x.abs() + 1.0
    }

    /// Altitude of the lowest point (feet at gear position `pos` and
    /// structural probes), m.
    fn lowest_point(&self, s: &RigidBodyState, cg_x: f64, pos: f64) -> f64 {
        let feet = probe_check(s, cg_x, &self.foot_points(pos)).min_altitude_m;
        feet.min(probe_check(s, cg_x, &self.probes).min_altitude_m)
    }

    /// Truth of state `s` with the gear and fin actuators of `ctx` in effect.
    fn truth(
        &self,
        t: f64,
        s: &RigidBodyState,
        specific_force_b: Vector3<f64>,
        ctx: &LogCtx,
    ) -> Truth {
        Truth {
            t,
            pos_ecef: eci_to_ecef(&s.pos_i, t),
            vel_ecef: eci_to_ecef(&(s.vel_i - earth_rate().cross(&s.pos_i)), t),
            att_ib: s.att_ib,
            omega_b: s.omega_b,
            specific_force_b,
            altitude: s.pos_i.norm() - RE,
            nozzle_altitude: self.nozzle_altitude(s),
            gear_pos: ctx.gear.pos,
            gear_locked: ctx.gear.locked,
            fin_deploy: ctx.act.fin.deploy,
            fin_deflection: ctx.act.fin.angles,
        }
    }

    /// Position and velocity (ground-relative) in the pad ENU frame.
    fn enu(&self, t: f64, s: &RigidBodyState) -> (Vector3<f64>, Vector3<f64>) {
        let tr = self.pad_enu.transpose();
        let p = tr * (eci_to_ecef(&s.pos_i, t) - self.pad_origin);
        let v = tr * eci_to_ecef(&(s.vel_i - earth_rate().cross(&s.pos_i)), t);
        (p, v)
    }

    /// FSW estimate (ECEF) in the telemetry frame: position and
    /// velocity in the pad ENU frame, body -> ENU quaternion. The declared
    /// quaternion is not normalized.
    fn estimate_enu(&self, e: &NavEstimate) -> (Vector3<f64>, Vector3<f64>, Quaternion<f64>) {
        let tr = self.pad_enu.transpose();
        let p = tr * (Vector3::from(e.pos_ecef) - self.pad_origin);
        let v = tr * Vector3::from(e.vel_ecef);
        let [w, x, y, z] = e.q_ecef_b;
        let q = self.q_enu_ecef.into_inner() * Quaternion::new(w, x, y, z);
        (p, v, q)
    }

    /// Mission profile flown by the scenario.
    fn mission_profile(&self) -> MissionProfile {
        match self.scenario.mission.profile {
            MissionProfileCfg::Landing => MissionProfile::Landing,
            MissionProfileCfg::Rtls => MissionProfile::Rtls,
        }
    }

    fn row(&self, t: f64, s: &RigidBodyState, ctx: &LogCtx, fz: &TickForces) -> TelemetryRow {
        let (p, v) = self.enu(t, s);
        let q_ecef_eci = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -OMEGA_EARTH * t);
        let q = (self.q_enu_ecef * q_ecef_eci * s.att_ib).into_inner();
        let mut r = TelemetryRow {
            t,
            pos_e: p.x,
            pos_n: p.y,
            pos_u: p.z,
            vel_e: v.x,
            vel_n: v.y,
            vel_u: v.z,
            q_w: q.w,
            q_x: q.i,
            q_y: q.j,
            q_z: q.k,
            omega_x: s.omega_b.x,
            omega_y: s.omega_b.y,
            omega_z: s.omega_b.z,
            prop_mass: s.prop_mass,
            throttle: ctx.cmd.throttle,
            gimbal_pitch: ctx.cmd.gimbal_pitch_rad,
            gimbal_yaw: ctx.cmd.gimbal_yaw_rad,
            engine_on: ctx.cmd.engine_on,
            mode: ctx.status.mode.code(),
            fault_code: ctx.status.fault_code,
            fault_active: self
                .scenario
                .faults
                .iter()
                .filter(|f| t >= f.onset_s())
                .fold(0, |m, f| m | f.truth_bit()),
            invalid_cmd_count: ctx.invalid,
            altitude: s.pos_i.norm() - RE,
            mach: fz.mach,
            thrust: fz.thrust,
            // Engine 0, the centre engine of every engine set.
            throttle_act: ctx.act.levels[0],
            gimbal_pitch_act: ctx.act.gimbal[0],
            gimbal_yaw_act: ctx.act.gimbal[1],
            base_altitude: self.foot_plane_altitude(s),
            gear_cmd: ctx.cmd.gear.code(),
            gear_pos: ctx.gear.pos,
            gear_locked: ctx.gear.locked,
            leg_load_n_1: fz.feet.normal_n[0],
            leg_load_n_2: fz.feet.normal_n[1],
            leg_load_n_3: fz.feet.normal_n[2],
            leg_load_n_4: fz.feet.normal_n[3],
            leg_stroke_m_1: fz.feet.stroke_m[0],
            leg_stroke_m_2: fz.feet.stroke_m[1],
            leg_stroke_m_3: fz.feet.stroke_m[2],
            leg_stroke_m_4: fz.feet.stroke_m[3],
            leg_failed_1: ctx.failed[0],
            leg_failed_2: ctx.failed[1],
            leg_failed_3: ctx.failed[2],
            leg_failed_4: ctx.failed[3],
            contact_count: fz.feet.normal_n.iter().filter(|&&n| n > 0.0).count() as u32,
            foot_altitude: fz
                .feet
                .altitude_m
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            mission_profile: self.mission_profile().code(),
            engine_mask_cmd: if ctx.cmd.engine_on {
                u32::from(ctx.cmd.engine_mask)
            } else {
                0
            },
            engine_lit_mask: fz.lit_mask,
            rcs_cmd: u32::from(ctx.cmd.rcs_mask),
            rcs_gas_used_kg: ctx.rcs_gas_used,
            fins_deploy_cmd: ctx.cmd.fins_deploy,
            fins_deploy_pos: ctx.act.fin.deploy,
            fin_cmd_1: ctx.cmd.fin_deflection_rad[0],
            fin_cmd_2: ctx.cmd.fin_deflection_rad[1],
            fin_cmd_3: ctx.cmd.fin_deflection_rad[2],
            fin_cmd_4: ctx.cmd.fin_deflection_rad[3],
            fin_act_1: ctx.act.fin.angles[0],
            fin_act_2: ctx.act.fin.angles[1],
            fin_act_3: ctx.act.fin.angles[2],
            fin_act_4: ctx.act.fin.angles[3],
            q_dyn: fz.q_pa,
            aoa_deg: fz.aoa_deg,
            heat_proxy: fz.heat_w_m2,
            downrange_m: p.x.hypot(p.y),
            dbg_target_e: ctx.debug.target_en_m[0],
            dbg_target_n: ctx.debug.target_en_m[1],
            dbg_impact_e: ctx.debug.impact_en_m[0],
            dbg_impact_n: ctx.debug.impact_en_m[1],
            dbg_q_peak_pred: ctx.debug.q_peak_pred_pa,
            dbg_dv_go: ctx.debug.dv_go_mps,
            dbg_committed: ctx.debug.committed,
            end_reason: 0,
            ..TelemetryRow::default()
        };
        if let Some(i) = ctx.sensors.imu {
            r.imu_valid = true;
            r.imu_t = i.t.as_secs_f64();
            [r.imu_ax, r.imu_ay, r.imu_az] = i.accel_b;
            [r.imu_gx, r.imu_gy, r.imu_gz] = i.gyro_b;
        }
        if let Some(g) = ctx.sensors.gnss {
            r.gnss_valid = true;
            r.gnss_t = g.t.as_secs_f64();
            [r.gnss_px, r.gnss_py, r.gnss_pz] = g.pos_ecef;
            [r.gnss_vx, r.gnss_vy, r.gnss_vz] = g.vel_ecef;
        }
        if let Some(a) = ctx.sensors.radar {
            r.radar_valid = true;
            r.radar_t = a.t.as_secs_f64();
            r.radar_range = a.range_m;
        }
        r.dbg_pos_sigma = ctx.debug.pos_sigma_m;
        r.dbg_vel_sigma = ctx.debug.vel_sigma_mps;
        r.dbg_att_sigma_deg = ctx.debug.att_sigma_rad.to_degrees();
        r.dbg_h_stop = ctx.debug.h_stop_m;
        r.dbg_k_cal = ctx.debug.k_cal;
        r.dbg_thrust_ratio = ctx.debug.thrust_ratio;
        r.dbg_nav_rejects = ctx.debug.nav_rejects;
        if let Some(e) = &ctx.estimate {
            let (p, v, q) = self.estimate_enu(e);
            r.est_valid = true;
            r.est_t = e.t.as_secs_f64();
            (r.est_pos_e, r.est_pos_n, r.est_pos_u) = (p.x, p.y, p.z);
            (r.est_vel_e, r.est_vel_n, r.est_vel_u) = (v.x, v.y, v.z);
            (r.est_q_w, r.est_q_x, r.est_q_y, r.est_q_z) = (q.w, q.i, q.j, q.k);
        }
        r
    }

    /// Runs the simulation until an end reason ([`EndReason`]): a terminal
    /// contact event, settling on the legs or `duration_s`.
    ///
    /// Every call restarts from the initial state with fresh generators and
    /// sensors brought back to power-on: two calls with the same FSW
    /// produce bit-for-bit identical results.
    pub fn run(&mut self, fsw: &mut dyn FlightComputer) -> RunResult {
        let sc = self.sched;
        let hz_f = sc.hz as f64;
        let dt = 1.0 / hz_f;
        let seed = self.scenario.seed;
        let mut sensors: Vec<SensorRun> = self
            .models
            .sensors
            .iter_mut()
            .zip(&self.slots)
            .map(|(m, slot)| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed ^ m.seed_id());
                m.reset(&mut rng);
                SensorRun {
                    rng,
                    slot: *slot,
                    queue: VecDeque::new(),
                }
            })
            .collect();
        let mut gimbal = self.vehicle.gimbal();
        // One throttle actuator per engine (copies of `[engine]`).
        let mut throttles = vec![self.vehicle.throttle(); self.models.engines.len()];
        let mut gear_act = self.vehicle.gear_actuator(self.scenario.initial.gear_pos);
        gear_act.set_lock_failure(self.gear_lock_fails);
        // Grid fins: deploy latch (stowed at start), actuator and deploy time.
        let mut fins: Option<(FinDeploy, FinActuator, f64)> = self
            .models
            .fins
            .as_ref()
            .map(|g| (FinDeploy::new(0.0), g.actuator(), g.deploy_s));
        // Command limits from the vehicle. `FinActuator::new` keeps the
        // angle limit finite-or-infinite and >= 0, so the clamp cannot panic.
        let limits = CommandLimits {
            max_gimbal: gimbal.max_angle,
            n_engines: self.models.engines.len(),
            n_rcs: self.models.rcs.as_ref().map_or(0, |r| r.thrusters.len()),
            max_fin_rad: fins.as_ref().map_or(0.0, |(_, a, _)| a.max_angle),
        };
        let gear_cfg = &self.vehicle.landing_gear;
        let (leg_max_load, impact_speed) = (
            gear_cfg.leg_max_load_n,
            gear_cfg.structural_impact_speed_mps,
        );
        let mut monitor = ContactMonitor::new(gear_cfg.structural_contact_max_s);

        let mut st = self.initial_state();
        let mut ctx = LogCtx {
            cmd: CommandFrame::SAFE,
            status: fsw.status(),
            invalid: 0,
            act: Actuation {
                levels: [throttles[0].level(); MAX_ENGINES],
                gimbal: gimbal.angle(),
                rcs_mask: 0,
                rcs_scale: 1.0,
                fin: FinPose {
                    deploy: fins.as_ref().map_or(0.0, |(d, _, _)| d.pos()),
                    angles: fins.as_ref().map_or([0.0; FINS], |(_, a, _)| a.angles()),
                },
            },
            rcs_gas_used: 0.0,
            sensors: SensorFrame::default(),
            estimate: fsw.estimate(),
            debug: fsw.debug(),
            gear: gear_act.state(),
            failed: [false; LEGS],
        };
        let mut cr = ContactRun {
            touchdown: None,
            peak_leg_load_n: 0.0,
        };
        let mut first_abort_t: Option<f64> = None;
        let mut peaks = Peaks::default();
        let mut pending = SensorFrame::default();
        let mut rows = Vec::new();
        let mut tick: u64 = 0;

        // Start: a structural probe or an unlocked foot at or below the
        // ground (CG altitude below the vehicle's reach, or a rounding of
        // alt_m > 0) is an immediate structural impact at t = 0, never flight
        // through the ground. Locked feet below the ground are a vehicle
        // standing on its legs: its first contact is at t = 0.
        {
            let mp = self.models.mass.properties(st.prop_mass);
            let snap = ctx.snapshot();
            let low = self.lowest_point(&st, mp.cg_x, snap.pos);
            if low <= 0.0 || low.is_nan() {
                cr.touchdown = Some(self.touchdown_state(0.0, &st, low));
            }
            let probes = probe_check(&st, mp.cg_x, &self.probes);
            let loose =
                !snap.locked && probe_check(&st, mp.cg_x, &self.foot_points(snap.pos)).in_contact;
            if probes.in_contact || loose {
                let fz = self.forces(&st, &ctx.act, &mp, dt, 0.0, &snap);
                cr.peak_leg_load_n = max_load(&fz.feet);
                return self.finish(
                    0.0,
                    &st,
                    &ctx,
                    &fz,
                    rows,
                    EndReason::StructuralImpact,
                    &cr,
                    first_abort_t,
                    peaks,
                );
            }
        }

        loop {
            let t = tick as f64 / hz_f;
            let mp = self.models.mass.properties(st.prop_mass);

            if tick >= sc.end_tick {
                let fz = self.forces(&st, &ctx.act, &mp, dt, t, &ctx.snapshot());
                return self.finish(
                    t,
                    &st,
                    &ctx,
                    &fz,
                    rows,
                    EndReason::Timeout,
                    &cr,
                    first_abort_t,
                    peaks,
                );
            }

            // (1) Sensors: truth with the actuator and foot loads in effect;
            // measurement queued, delivered to the FSW after the latency.
            let fz = self.forces(&st, &ctx.act, &mp, dt, t, &ctx.snapshot());
            let truth = self.truth(t, &st, fz.nongrav_b / mp.mass, &ctx);
            peaks.update(&fz, truth.specific_force_b.norm());
            for (m, run) in self.models.sensors.iter_mut().zip(&mut sensors) {
                if tick.is_multiple_of(run.slot.every) {
                    let mut f = SensorFrame::default();
                    m.sample_into(&truth, &mut run.rng, &mut f);
                    run.queue.push_back((tick + run.slot.latency, f));
                }
                while let Some(&(due, f)) = run.queue.front() {
                    if due > tick {
                        break;
                    }
                    run.queue.pop_front();
                    merge(&mut pending, &f);
                    merge(&mut ctx.sensors, &f);
                }
            }

            // (2) FSW with zero-order hold.
            if tick.is_multiple_of(sc.fsw) {
                let raw = fsw.step(ns_at(tick, sc.hz), &pending);
                pending = SensorFrame::default();
                let (c, n) = sanitize_command_ext(&raw, &limits);
                ctx.cmd = c;
                ctx.invalid = ctx.invalid.saturating_add(n);
                ctx.status = fsw.status();
                ctx.estimate = fsw.estimate();
                ctx.debug = fsw.debug();
                if first_abort_t.is_none() && ctx.status.mode == FswMode::Abort {
                    first_abort_t = Some(t);
                }
            }

            // (3) Actuators (gimbal, throttles, gear, RCS valves, grid fins)
            // and step loads.
            let cmd = ctx.cmd;
            ctx.act.gimbal = gimbal.update([cmd.gimbal_pitch_rad, cmd.gimbal_yaw_rad], dt);
            for (i, th) in throttles.iter_mut().enumerate() {
                let on = cmd.engine_on && cmd.engine_mask & (1 << i) != 0;
                ctx.act.levels[i] = th.update(on, cmd.throttle, dt);
            }
            ctx.gear = gear_act.update(cmd.gear, dt);
            (ctx.act.rcs_mask, ctx.act.rcs_scale) =
                self.rcs_valves(t, cmd.rcs_mask, &mut ctx.rcs_gas_used, dt);
            if let Some((deploy, act, deploy_s)) = &mut fins {
                let next = act.update(cmd.fin_deflection_rad, dt);
                ctx.act.fin = FinPose {
                    deploy: deploy.update(cmd.fins_deploy, *deploy_s, dt),
                    angles: self.act_faults.stick_fins(t, ctx.act.fin.angles, next),
                };
            }
            let snap = ctx.snapshot();
            let fz = self.forces(&st, &ctx.act, &mp, dt, t, &snap);

            // (4) Telemetry.
            if tick.is_multiple_of(sc.telemetry) {
                rows.push(self.row(t, &st, &ctx, &fz));
            }

            // (5) RK4 step, sub-stepped while a locked foot is near the ground.
            let fin = ctx.act.fin;
            let f = |s: &RigidBodyState| {
                let air = self.air(s, t);
                let a = self.aero_at(s, &air, mp.cg_x, &self.gear.aero(snap.pos), &fin);
                let mut force_b = fz.thrust_f_b + a.force_b;
                let mut torque_b = fz.thrust_t_b + a.torque_b;
                if snap.locked {
                    let feet = feet_loads(s, mp.cg_x, &self.gear, &snap);
                    force_b += feet.force_b;
                    torque_b += feet.torque_b;
                }
                let force_i = s.att_ib.transform_vector(&force_b)
                    + self.models.gravity.accel_i(&s.pos_i) * mp.mass;
                let loads = Loads {
                    force_i,
                    torque_b,
                    mdot: fz.mdot,
                };
                derivatives(s, mp.mass, &mp.inertia_b, &loads)
            };
            let lowest_intact = (0..LEGS)
                .filter(|&i| !snap.failed[i])
                .map(|i| fz.feet.altitude_m[i])
                .fold(f64::INFINITY, f64::min);
            let mut next = if snap.locked && lowest_intact < CONTACT_SUBSTEP_GATE_M {
                let n = self.contact_substeps;
                let h = dt / f64::from(n);
                let mut s = st;
                for _ in 0..n {
                    s = rk4_step(&s, h, f);
                }
                s
            } else {
                rk4_step(&st, dt, f)
            };
            next.prop_mass = if fz.exhausts {
                0.0
            } else {
                next.prop_mass.max(0.0)
            };

            // (6) Contact at the end of the tick.
            let t_next = (tick + 1) as f64 / hz_f;
            let mp_n = self.models.mass.properties(next.prop_mass);
            let feet_n = feet_loads(&next, mp_n.cg_x, &self.gear, &snap);
            let far = self.far_from_ground(&next, mp_n.cg_x);
            let probes_n = if far {
                None
            } else {
                Some(probe_check(&next, mp_n.cg_x, &self.probes))
            };
            let loose_n = if far || snap.locked {
                None
            } else {
                Some(probe_check(&next, mp_n.cg_x, &self.foot_points(snap.pos)))
            };
            if cr.touchdown.is_none() {
                let feet_low = feet_n
                    .altitude_m
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let a1 = probes_n.map_or(feet_low, |p| p.min_altitude_m.min(feet_low));
                if a1.is_nan() || a1 <= 0.0 {
                    let a0 = self.lowest_point(&st, mp.cg_x, snap.pos);
                    let f = if a0 > 0.0 && a1 <= 0.0 {
                        a0 / (a0 - a1)
                    } else {
                        // Non-finite state: record it at the end of the tick.
                        1.0
                    };
                    let td_state = lerp_state(&st, &next, f);
                    let cg_td = self.models.mass.properties(td_state.prop_mass).cg_x;
                    let low = self.lowest_point(&td_state, cg_td, snap.pos);
                    cr.touchdown = Some(self.touchdown_state(t + f * dt, &td_state, low));
                }
            }
            cr.peak_leg_load_n = cr.peak_leg_load_n.max(max_load(&feet_n));
            let mut leg_overload = false;
            for i in 0..LEGS {
                // A NaN load is a failure too.
                if feet_n.normal_n[i] > leg_max_load || feet_n.normal_n[i].is_nan() {
                    ctx.failed[i] = true;
                    leg_overload = true;
                }
            }
            let probe_contact = probes_n.is_some_and(|p| p.in_contact);
            let loose_contact = loose_n.is_some_and(|p| p.in_contact);
            let impact =
                probes_n.is_some_and(|p| p.in_contact && p.max_closing_speed_mps > impact_speed);
            let obs = ContactObs {
                t: t_next,
                contact: feet_n.normal_n.iter().any(|&n| n > 0.0) || probe_contact || loose_contact,
                leg_overload,
                structural_impact: loose_contact || impact,
                probe_contact,
                tilt_deg: tilt_deg(&next),
                speed_mps: ground_speed(&next),
                rate_deg_s: ground_rate_deg_s(&next),
                engine_off: fz.thrust.is_nan() || fz.thrust <= 0.0,
            };
            if let Some(reason) = monitor.update(&obs) {
                let fz_n = self.forces(&next, &ctx.act, &mp_n, dt, t_next, &ctx.snapshot());
                return self.finish(
                    t_next,
                    &next,
                    &ctx,
                    &fz_n,
                    rows,
                    reason,
                    &cr,
                    first_abort_t,
                    peaks,
                );
            }

            st = next;
            tick += 1;
        }
    }

    /// RCS valves open in the tick starting at `t` for the command `cmd_mask`
    /// and the fraction of the tick they fire, with the RCS fault and the gas
    /// left applied. Adds the tick's gas to `used`; the tick that would use
    /// more than is left fires for the fraction that empties the tank.
    fn rcs_valves(&self, t: f64, cmd_mask: u8, used: &mut f64, dt: f64) -> (u8, f64) {
        let Some(r) = &self.models.rcs else {
            return (0, 1.0);
        };
        let mask = self.act_faults.rcs_mask(t, cmd_mask);
        let left = r.gas_mass_kg - *used;
        let need = r.gas_flow_kg_s(mask) * dt;
        if mask == 0 || !(left > 0.0 && need > 0.0) {
            // Closed, out of gas, or no thruster behind the bits.
            return (0, 1.0);
        }
        if need >= left {
            *used = r.gas_mass_kg;
            (mask, left / need)
        } else {
            *used += need;
            (mask, 1.0)
        }
    }

    /// First-contact metrics of state `s` at time `t`; `low` is the altitude
    /// of its lowest contact point.
    fn touchdown_state(&self, t: f64, s: &RigidBodyState, low: f64) -> TouchdownState {
        let (_, v) = self.enu(t, s);
        TouchdownState {
            t,
            vel_enu: v,
            tilt_deg: tilt_deg(s),
            horiz_offset_m: self.foot_plane_offset(t, s),
            prop_mass: s.prop_mass,
            alt: low,
            cg_alt: s.pos_i.norm() - RE,
            omega_b: s.omega_b,
        }
    }

    /// Horizontal distance of the foot-plane centre from the pad, m.
    fn foot_plane_offset(&self, t: f64, s: &RigidBodyState) -> f64 {
        let cg_x = self.models.mass.properties(s.prop_mass).cg_x;
        let p = self.point_i(s, cg_x, &self.gear.foot_plane_body());
        let enu = self.pad_enu.transpose() * (eci_to_ecef(&p, t) - self.pad_origin);
        enu.x.hypot(enu.y)
    }

    /// Ends the run in state `s` at time `t`: final telemetry row carrying the
    /// end reason, end state, peaks with the final state folded in.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        t: f64,
        s: &RigidBodyState,
        ctx: &LogCtx,
        fz: &TickForces,
        mut rows: Vec<TelemetryRow>,
        end: EndReason,
        cr: &ContactRun,
        first_abort_t: Option<f64>,
        mut peaks: Peaks,
    ) -> RunResult {
        let mass = self.models.mass.properties(s.prop_mass).mass;
        peaks.update(fz, (fz.nongrav_b / mass).norm());
        let mut row = self.row(t, s, ctx, fz);
        row.end_reason = end.code();
        rows.push(row);
        let failed_legs = ctx
            .failed
            .iter()
            .enumerate()
            .fold(0u8, |m, (i, &f)| if f { m | (1 << i) } else { m });
        RunResult {
            telemetry: Telemetry { rows },
            end,
            touchdown: cr.touchdown,
            final_status: ctx.status,
            first_abort_t,
            fault_onset_t: self.fault_onset(t),
            end_state: EndState {
                t,
                tilt_deg: tilt_deg(s),
                foot_offset_m: self.foot_plane_offset(t, s),
                failed_legs,
                peak_leg_load_n: cr.peak_leg_load_n,
                speed_mps: ground_speed(s),
                rate_deg_s: ground_rate_deg_s(s),
            },
            peaks,
        }
    }

    /// Minimum `onset_s` among the faults that start within `t_end`.
    fn fault_onset(&self, t_end: f64) -> Option<f64> {
        self.scenario
            .faults
            .iter()
            .map(FaultSpec::onset_s)
            .filter(|&o| o <= t_end)
            .min_by(f64::total_cmp)
    }
}

/// Largest leg normal load, N.
fn max_load(f: &FeetLoads) -> f64 {
    f.normal_n.iter().copied().fold(0.0, f64::max)
}

/// Linear interpolation between two states (attitude with nlerp).
fn lerp_state(a: &RigidBodyState, b: &RigidBodyState, f: f64) -> RigidBodyState {
    RigidBodyState {
        pos_i: a.pos_i + (b.pos_i - a.pos_i) * f,
        vel_i: a.vel_i + (b.vel_i - a.vel_i) * f,
        att_ib: a.att_ib.nlerp(&b.att_ib, f),
        omega_b: a.omega_b + (b.omega_b - a.omega_b) * f,
        prop_mass: a.prop_mass + (b.prop_mass - a.prop_mass) * f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::GearCommand;

    #[test]
    fn thrust_along_x_without_gimbal() {
        let (f, t) = thrust_loads(1000.0, [0.0, 0.0], 15.0);
        assert_eq!(f, Vector3::new(1000.0, 0.0, 0.0));
        assert_eq!(t, Vector3::zeros());
    }

    #[test]
    fn gimbal_pitch_deflects_thrust_and_makes_torque() {
        let p = 0.05_f64;
        let (f, t) = thrust_loads(1000.0, [p, 0.0], 15.0);
        assert!((f.x - 1000.0 * p.cos()).abs() < 1e-9);
        assert!((f.z + 1000.0 * p.sin()).abs() < 1e-9);
        // r = (-15, 0, 0), Fz < 0: r x F = (0, 15 Fz, 0), negative pitch torque.
        let expected = Vector3::new(-15.0, 0.0, 0.0).cross(&f);
        assert_eq!(t, expected);
        assert!(t.y < 0.0 && t.x == 0.0 && t.z == 0.0);
        let (f, t) = thrust_loads(1000.0, [0.0, p], 15.0);
        assert!((f.y - 1000.0 * p.sin()).abs() < 1e-9);
        // r x F = (0, 0, -15 Fy): negative yaw torque.
        assert!(t.z < 0.0 && (t.z + 15.0 * f.y).abs() < 1e-9);
    }

    #[test]
    fn sanitize_keeps_gear_command() {
        let raw = CommandFrame {
            throttle: f64::NAN,
            gear: GearCommand::Deploy,
            ..CommandFrame::SAFE
        };
        let (c, n) = sanitize_command(&raw, 0.1);
        assert_eq!((c.gear, c.engine_on, n), (GearCommand::Deploy, false, 1));
    }

    #[test]
    fn sanitize_rules() {
        let max = 0.1;
        let (c, n) = sanitize_command(
            &CommandFrame {
                engine_on: true,
                throttle: -3.0,
                gimbal_pitch_rad: 2.0,
                gimbal_yaw_rad: -2.0,
                gear: GearCommand::Stow,
                ..CommandFrame::SAFE
            },
            max,
        );
        assert_eq!(n, 0);
        assert_eq!(
            (
                c.engine_on,
                c.throttle,
                c.gimbal_pitch_rad,
                c.gimbal_yaw_rad
            ),
            (true, 0.0, 0.1, -0.1)
        );
        let (c, n) = sanitize_command(
            &CommandFrame {
                engine_on: true,
                throttle: f64::NAN,
                gimbal_pitch_rad: f64::NAN,
                gimbal_yaw_rad: f64::NEG_INFINITY,
                gear: GearCommand::Stow,
                ..CommandFrame::SAFE
            },
            max,
        );
        assert_eq!(n, 3);
        assert_eq!(c, CommandFrame::SAFE);
    }

    #[test]
    fn sanitize_ext_masks_and_clamps_m2_fields() {
        let lim = CommandLimits {
            max_gimbal: 0.0873,
            n_engines: 9,
            n_rcs: 8,
            max_fin_rad: 20f64.to_radians(),
        };
        let raw = CommandFrame {
            engine_on: true,
            throttle: 0.7,
            engine_mask: 0xFFFF,
            rcs_mask: 0xFF,
            fins_deploy: true,
            fin_deflection_rad: [f64::NAN, 1.0, -1.0, 0.1],
            ..CommandFrame::SAFE
        };
        let (c, n) = sanitize_command_ext(&raw, &lim);
        assert_eq!(n, 1);
        assert_eq!(c.engine_mask, 0x01FF);
        assert_eq!(c.rcs_mask, 0xFF);
        assert!(c.fins_deploy);
        let m = 20f64.to_radians();
        assert_eq!(c.fin_deflection_rad, [0.0, m, -m, 0.1]);
        assert!((m - 0.3491).abs() < 1e-4);
        assert_eq!((c.engine_on, c.throttle), (true, 0.7));
        // Bits above the configured counts are cleared without counting.
        let (c, n) = sanitize_command_ext(
            &CommandFrame {
                engine_mask: 0xFE00,
                rcs_mask: 0xF0,
                ..CommandFrame::SAFE
            },
            &CommandLimits { n_rcs: 4, ..lim },
        );
        assert_eq!((c.engine_mask, c.rcs_mask, n), (0, 0, 0));
    }

    #[test]
    fn legacy_sanitize_keeps_centre_engine_only() {
        let raw = CommandFrame {
            engine_on: true,
            throttle: 0.5,
            gimbal_pitch_rad: 0.01,
            engine_mask: 0xFFFF,
            rcs_mask: 0xFF,
            fins_deploy: true,
            fin_deflection_rad: [0.1, -0.2, 0.3, -0.4],
            ..CommandFrame::SAFE
        };
        let g = 0.1;
        let (c, n) = sanitize_command(&raw, g);
        assert_eq!(n, 0);
        assert_eq!((c.engine_mask, c.rcs_mask), (1, 0));
        assert_eq!(c.fin_deflection_rad, [0.0; 4]);
        assert_eq!(
            (c.engine_on, c.throttle, c.gimbal_pitch_rad),
            (true, 0.5, 0.01)
        );
        let lim = CommandLimits {
            max_gimbal: g,
            n_engines: 1,
            n_rcs: 0,
            max_fin_rad: 0.0,
        };
        assert_eq!(sanitize_command_ext(&raw, &lim), (c, n));
    }

    #[test]
    fn rate_divisibility() {
        assert_eq!(ticks_per(1000, 100.0, "x").unwrap(), 10);
        assert_eq!(ticks_per(1000, 1000.0, "x").unwrap(), 1);
        assert!(ticks_per(1000, 300.0, "x").is_err());
        assert!(ticks_per(1000, 2000.0, "x").is_err());
        assert!(ticks_per(1000, 0.5, "x").is_err());
        assert!(ticks_per(1000, f64::NAN, "x").is_err());
    }

    #[test]
    fn integer_time() {
        assert_eq!(ns_at(1, 1000), TimeNs(1_000_000));
        assert_eq!(ns_at(3, 3), TimeNs(1_000_000_000));
        assert_eq!(
            ns_at(1_000_000_000_000, 1000),
            TimeNs(1_000_000_000_000_000_000)
        );
    }

    #[test]
    fn latency_rounds_to_ticks_and_rejects_bad_values() {
        assert_eq!(latency_ticks(1000, 0.0, "x").unwrap(), 0);
        assert_eq!(latency_ticks(1000, 0.002, "x").unwrap(), 2);
        assert_eq!(latency_ticks(1000, 0.0504, "x").unwrap(), 50);
        for bad in [-1e-3, f64::NAN, f64::INFINITY, 1e10] {
            assert!(matches!(
                latency_ticks(1000, bad, "x"),
                Err(SimError::InvalidModel(_))
            ));
        }
    }

    #[test]
    fn merge_keeps_latest_present_fields() {
        let imu = |t| msgs::ImuSample {
            t: TimeNs(t),
            accel_b: [0.0; 3],
            gyro_b: [0.0; 3],
        };
        let mut dst = SensorFrame {
            imu: Some(imu(1)),
            ..SensorFrame::default()
        };
        merge(&mut dst, &SensorFrame::default());
        assert_eq!(dst.imu, Some(imu(1)));
        let radar = msgs::RadarAltSample {
            t: TimeNs(3),
            range_m: 5.0,
        };
        merge(
            &mut dst,
            &SensorFrame {
                imu: Some(imu(2)),
                radar: Some(radar),
                ..SensorFrame::default()
            },
        );
        assert_eq!(
            (dst.imu, dst.gnss, dst.radar),
            (Some(imu(2)), None, Some(radar))
        );
        assert_eq!(dst.gear, None);
        let gear = msgs::GearReport {
            position: 0.5,
            locked: false,
        };
        merge(
            &mut dst,
            &SensorFrame {
                gear: Some(gear),
                ..SensorFrame::default()
            },
        );
        assert_eq!(dst.gear, Some(gear));
        merge(&mut dst, &SensorFrame::default());
        assert_eq!(dst.gear, Some(gear));
        assert_eq!(dst.fins, None);
        let fins = |d| msgs::FinReport {
            deploy: d,
            deflection_rad: [0.0, 0.1, -0.1, 0.2],
        };
        merge(
            &mut dst,
            &SensorFrame {
                fins: Some(fins(0.5)),
                ..SensorFrame::default()
            },
        );
        assert_eq!(dst.fins, Some(fins(0.5)));
        merge(
            &mut dst,
            &SensorFrame {
                fins: Some(fins(1.0)),
                ..SensorFrame::default()
            },
        );
        assert_eq!(dst.fins, Some(fins(1.0)));
        merge(&mut dst, &SensorFrame::default());
        assert_eq!((dst.fins, dst.gear), (Some(fins(1.0)), Some(gear)));
    }
}
