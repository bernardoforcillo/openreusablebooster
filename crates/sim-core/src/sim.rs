//! Deterministic multi-rate simulation loop.
//!
//! Conventions:
//! - Integration in ECI (coincides with ECEF at t = 0), fixed-step RK4
//!   `1 / physics_hz`. Time is an integer tick counter: `t = tick / hz`,
//!   never a float sum.
//! - Interchangeable models ([`SimModels`]): mass, engine, aerodynamics,
//!   atmosphere, gravity, wind and sensors are trait objects. `Simulation::new`
//!   builds the defaults from vehicle and scenario; `Simulation::with_models`
//!   accepts arbitrary models (e.g. a sensor wrapped by a fault
//!   injector) without changing the loop.
//! - Order within a tick `k`: (1) the due sensors sample the truth at
//!   tick `k` and the measurement enters the sensor queue; measurements whose
//!   latency has elapsed (delivery at tick `measurement + latency`) pass to the
//!   FSW; (2) if due, the FSW receives the measurements delivered since the last
//!   call and its (sanitized) command stays constant until the next
//!   call (zero-order hold); (3) the actuators (gimbal, throttle with
//!   ignition delay) advance by `dt`; (4) if due, the telemetry row is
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
//! - Ground: the lowest point of the vehicle is the base point, the centre
//!   of the nozzle exit plane (body x = 0), where the landing gear touches
//!   the ground: `p_base = pos - cg_x(prop) · x_body`. The run ends at the
//!   first crossing of the base altitude `|p_base| - RE` from > 0 to <= 0,
//!   with the state linearly interpolated to base altitude 0. The touchdown
//!   metrics are those of the vehicle (CG velocity, tilt, body rate) at that
//!   instant; the horizontal offset is the base point's. `initial.alt_m` is
//!   the CG altitude: a start with the base at or below the ground is an
//!   immediate contact at t = 0, never flight through the ground.
//! - The radar altimeter is mounted at the base and measures its altitude
//!   (`Truth::nozzle_altitude`).

use crate::dynamics::{Loads, derivatives};
use crate::integrator::rk4_step;
use crate::scenario::{Scenario, ScenarioError};
use crate::state::RigidBodyState;
use crate::telemetry::{Telemetry, TelemetryRow};
use msgs::{
    CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, NavEstimate, SensorFrame, TimeNs,
};
use nalgebra::{Matrix3, Quaternion, Rotation3, Unit, UnitQuaternion, Vector3};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sim_models::env::earth::{
    OMEGA_EARTH, RE, eci_to_ecef, enu_basis, geodetic_to_ecef, geometric_to_geopotential,
};
use sim_models::env::{Atmosphere, ConstantWind, Gravity, PointMassJ2, UsStd1976, Vacuum, Wind};
use sim_models::faults::{
    DegradedEngine, ExtraNoise, FAULT_NOISE_SEED_ID, FaultSpec, FaultedSensor, SensorFaultMode,
};
use sim_models::sensors::{SensorModel, Truth};
use sim_models::vehicle::{
    Aero, ConfigError, Engine, EngineOutput, MassProperties, MassProps, SensorsConfig,
    VehicleConfig,
};
use std::collections::VecDeque;
use std::fmt;

/// Air-relative velocity below which the aerodynamic forces are zero, m/s.
pub const MIN_AIRSPEED: f64 = 1e-3;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    GroundContact,
    Timeout,
}

/// State at ground contact, linearly interpolated to base altitude 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchdownState {
    pub t: f64,
    /// Ground-relative velocity in the pad ENU frame, m/s.
    pub vel_enu: Vector3<f64>,
    /// Angle between body +x and the local vertical, degrees.
    pub tilt_deg: f64,
    /// Horizontal distance (E, N) of the base point from the pad, m.
    pub horiz_offset_m: f64,
    pub prop_mass: f64,
    /// Geometric altitude of the base point of the interpolated state (~0;
    /// negative only for an immediate contact at t = 0), m.
    pub alt: f64,
    /// Geometric altitude of the CG of the interpolated state (~cg_x·cos
    /// tilt), m.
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
/// Returns zero (including Mach and aoa) if `|v_rel_b| < MIN_AIRSPEED` or it is not
/// finite.
pub fn aero_loads(
    aero: &dyn Aero,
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
    let c = aero.coeffs(mach, aoa);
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

/// Sanitizes an FSW command.
///
/// - non-finite throttle: engine off, throttle 0, +1 to the counter;
/// - non-finite gimbal: 0, +1 to the counter per axis;
/// - finite out-of-range values: clamp (throttle in [0, 1], gimbal in
///   [-max_gimbal, max_gimbal]) without counting.
pub fn sanitize_command(raw: &CommandFrame, max_gimbal: f64) -> (CommandFrame, u32) {
    let mut invalid = 0;
    let (engine_on, throttle) = if raw.throttle.is_finite() {
        (raw.engine_on, raw.throttle.clamp(0.0, 1.0))
    } else {
        invalid += 1;
        (false, 0.0)
    };
    let mut axis = |x: f64| {
        if x.is_finite() {
            x.clamp(-max_gimbal, max_gimbal)
        } else {
            invalid += 1;
            0.0
        }
    };
    let gimbal_pitch_rad = axis(raw.gimbal_pitch_rad);
    let gimbal_yaw_rad = axis(raw.gimbal_yaw_rad);
    (
        CommandFrame {
            engine_on,
            throttle,
            gimbal_pitch_rad,
            gimbal_yaw_rad,
            gear: raw.gear,
        },
        invalid,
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
}

/// Physical models and sensors used by the loop, behind traits: replacing or
/// decorating them (e.g. injected faults) requires no changes to the core.
pub struct SimModels {
    pub mass: Box<dyn MassProperties>,
    pub engine: Box<dyn Engine>,
    pub aero: Box<dyn Aero>,
    pub atmosphere: Box<dyn Atmosphere>,
    pub gravity: Box<dyn Gravity>,
    pub wind: Box<dyn Wind>,
    /// On-board sensors. Rate, latency and seed are read from the model.
    pub sensors: Vec<Box<dyn SensorModel>>,
}

impl SimModels {
    /// Default models: mass, engine, aerodynamics and sensors from the vehicle;
    /// US76 atmosphere (vacuum if `env.atmosphere = false`), J2 gravity and
    /// constant wind from the scenario.
    pub fn from_config(vehicle: &VehicleConfig, scenario: &Scenario) -> Result<Self, SimError> {
        let aero = vehicle.aero().map_err(SimError::InvalidVehicle)?;
        let atmosphere: Box<dyn Atmosphere> = if scenario.env.atmosphere {
            Box::new(UsStd1976)
        } else {
            Box::new(Vacuum)
        };
        let mut models = Self {
            mass: Box::new(vehicle.mass_model()),
            engine: Box::new(vehicle.engine()),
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
    /// same name and the engine. A fault on a sensor absent from
    /// `SimModels::sensors` gives `InvalidModel` (and changes nothing).
    pub fn apply_faults(
        &mut self,
        scenario: &Scenario,
        sensors: &SensorsConfig,
    ) -> Result<(), SimError> {
        for f in &scenario.faults {
            if let FaultSpec::SensorStuck { sensor, .. } | FaultSpec::SensorNoise { sensor, .. } = f
                && !self.sensors.iter().any(|m| m.name() == sensor.name())
            {
                return Err(SimError::InvalidModel(format!(
                    "fault on an absent sensor: {}",
                    sensor.name()
                )));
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
                    let inner = std::mem::replace(&mut self.engine, Box::new(NoEngine));
                    self.engine = Box::new(DegradedEngine::new(inner, onset_s, factor));
                }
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
    /// Non-gravitational forces (thrust + aero) in body axes.
    nongrav_b: Vector3<f64>,
    thrust_f_b: Vector3<f64>,
    thrust_t_b: Vector3<f64>,
    mdot: f64,
    thrust: f64,
    mach: f64,
    /// The tick's flow rate exhausts the propellant.
    exhausts: bool,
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

/// Everything a row records beyond the true state.
#[derive(Clone, Copy)]
struct LogCtx {
    cmd: CommandFrame,
    status: FswStatus,
    invalid: u32,
    throttle_act: f64,
    gimbal_act: [f64; 2],
    /// Last measurement delivered by each sensor.
    sensors: SensorFrame,
    estimate: Option<NavEstimate>,
    debug: FswDebug,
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
    /// provides geometry, dry inertia and actuators (gimbal, throttle).
    ///
    /// Errors as [`Simulation::new`], plus `InvalidModel` for invalid
    /// latencies or repeated `seed_id` across sensors.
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
        Ok(Self {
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

    /// Initial state in ECI (= ECEF at t = 0).
    ///
    /// Attitude: at tilt 0 the body has +x = Up, +y = East, +z = North; the nose is
    /// then tilted by `tilt_deg` towards the azimuth `tilt_azimuth_deg` (from north
    /// towards east). `omega_b` is taken as is, as the inertial
    /// angular velocity.
    pub fn initial_state(&self) -> RigidBodyState {
        let i = &self.scenario.initial;
        let b = enu_basis(self.pad_lat, self.pad_lon);
        let (e, n, u) = (
            b.column(0).into_owned(),
            b.column(1).into_owned(),
            b.column(2).into_owned(),
        );
        let pos = if i.offset_en_m == [0.0, 0.0] {
            geodetic_to_ecef(self.pad_lat, self.pad_lon, i.alt_m)
        } else {
            let [de, dn] = i.offset_en_m;
            (self.pad_origin + e * de + n * dn).normalize() * (RE + i.alt_m)
        };
        let vel = b * Vector3::from(i.vel_enu_mps) + earth_rate().cross(&pos);
        let q0 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            Matrix3::from_columns(&[u, e, n]),
        ));
        let az = i.tilt_azimuth_deg.to_radians();
        let h = n * az.cos() + e * az.sin();
        let axis = Unit::new_normalize(u.cross(&h));
        let att = UnitQuaternion::from_axis_angle(&axis, i.tilt_deg.to_radians()) * q0;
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

    fn aero_at(&self, s: &RigidBodyState, air: &Air, cg_x: f64) -> AeroLoads {
        let v_rel_b = s.att_ib.inverse_transform_vector(&air.v_rel_i);
        if air.density <= 0.0 {
            return AeroLoads {
                force_b: Vector3::zeros(),
                torque_b: Vector3::zeros(),
                mach: 0.0,
                aoa: 0.0,
            };
        }
        aero_loads(
            self.models.aero.as_ref(),
            &v_rel_b,
            air.density,
            air.speed_of_sound,
            self.vehicle.geometry.ref_area,
            cg_x,
        )
    }

    /// Loads with the actual throttle `throttle` (0 = off).
    fn forces(
        &self,
        s: &RigidBodyState,
        throttle: f64,
        gimbal: [f64; 2],
        mp: &MassProps,
        dt: f64,
        t: f64,
    ) -> TickForces {
        let air = self.air(s, t);
        let out = self
            .models
            .engine
            .output_at(t, throttle, air.pressure, s.prop_mass);
        let (mut thrust, mut mdot) = (out.thrust.max(0.0), out.mdot.max(0.0));
        let prop = s.prop_mass.max(0.0);
        let exhausts = mdot > 0.0 && mdot * dt >= prop;
        if exhausts {
            // The propellant runs out within the tick: impulse and mass scaled.
            let k = prop / (mdot * dt);
            thrust *= k;
            mdot *= k;
        }
        let (thrust_f_b, thrust_t_b) = thrust_loads(thrust, gimbal, mp.cg_x);
        let a = self.aero_at(s, &air, mp.cg_x);
        TickForces {
            nongrav_b: thrust_f_b + a.force_b,
            thrust_f_b,
            thrust_t_b,
            mdot,
            thrust,
            mach: a.mach,
            exhausts,
        }
    }

    /// Base point (nozzle exit plane, body x = 0) in ECI: `cg_x(prop)` behind
    /// the CG along the body x axis.
    fn base_point_i(&self, s: &RigidBodyState) -> Vector3<f64> {
        let cg_x = self.models.mass.properties(s.prop_mass).cg_x;
        s.pos_i - s.att_ib.transform_vector(&Vector3::x()) * cg_x
    }

    /// Geometric altitude of the base point above the sphere, m.
    fn base_altitude(&self, s: &RigidBodyState) -> f64 {
        self.base_point_i(s).norm() - RE
    }

    fn truth(&self, t: f64, s: &RigidBodyState, specific_force_b: Vector3<f64>) -> Truth {
        Truth {
            t,
            pos_ecef: eci_to_ecef(&s.pos_i, t),
            vel_ecef: eci_to_ecef(&(s.vel_i - earth_rate().cross(&s.pos_i)), t),
            att_ib: s.att_ib,
            omega_b: s.omega_b,
            specific_force_b,
            altitude: s.pos_i.norm() - RE,
            nozzle_altitude: self.base_altitude(s),
            gear_pos: 0.0,
            gear_locked: false,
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
            fault_code: u32::from(ctx.status.fault_code),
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
            throttle_act: ctx.throttle_act,
            gimbal_pitch_act: ctx.gimbal_act[0],
            gimbal_yaw_act: ctx.gimbal_act[1],
            base_altitude: self.base_altitude(s),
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

    /// Runs the simulation until ground contact or `duration_s`.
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
        let mut throttle = self.vehicle.throttle();
        let max_gimbal = gimbal.max_angle;

        let mut st = self.initial_state();
        let mut ctx = LogCtx {
            cmd: CommandFrame::SAFE,
            status: fsw.status(),
            invalid: 0,
            throttle_act: throttle.level(),
            gimbal_act: gimbal.angle(),
            sensors: SensorFrame::default(),
            estimate: fsw.estimate(),
            debug: fsw.debug(),
        };
        let mut first_abort_t: Option<f64> = None;
        let mut pending = SensorFrame::default();
        let mut rows = Vec::new();
        let mut tick: u64 = 0;

        // Start with the base already at or below the ground (CG altitude
        // below cg_x, or a rounding of alt_m > 0): immediate contact at
        // t = 0, never flight through the ground.
        if self.base_altitude(&st) <= 0.0 {
            let mp = self.models.mass.properties(st.prop_mass);
            let fz = self.forces(&st, 0.0, gimbal.angle(), &mp, dt, 0.0);
            return self.contact(0.0, &st, &ctx, &fz, rows, first_abort_t);
        }

        loop {
            let t = tick as f64 / hz_f;
            let mp = self.models.mass.properties(st.prop_mass);

            if tick >= sc.end_tick {
                if tick.is_multiple_of(sc.telemetry) {
                    let fz = self.forces(&st, ctx.throttle_act, ctx.gimbal_act, &mp, dt, t);
                    rows.push(self.row(t, &st, &ctx, &fz));
                }
                return RunResult {
                    telemetry: Telemetry { rows },
                    end: EndReason::Timeout,
                    touchdown: None,
                    final_status: ctx.status,
                    first_abort_t,
                    fault_onset_t: self.fault_onset(t),
                };
            }

            // (1) Sensors: truth with the actuator loads in effect;
            // measurement queued, delivered to the FSW after the latency.
            let fz = self.forces(&st, ctx.throttle_act, ctx.gimbal_act, &mp, dt, t);
            let truth = self.truth(t, &st, fz.nongrav_b / mp.mass);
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
                let (c, n) = sanitize_command(&raw, max_gimbal);
                ctx.cmd = c;
                ctx.invalid = ctx.invalid.saturating_add(n);
                ctx.status = fsw.status();
                ctx.estimate = fsw.estimate();
                ctx.debug = fsw.debug();
                if first_abort_t.is_none() && ctx.status.mode == FswMode::Abort {
                    first_abort_t = Some(t);
                }
            }

            // (3) Actuators and step loads.
            let cmd = ctx.cmd;
            ctx.gimbal_act = gimbal.update([cmd.gimbal_pitch_rad, cmd.gimbal_yaw_rad], dt);
            ctx.throttle_act = throttle.update(cmd.engine_on, cmd.throttle, dt);
            let fz = self.forces(&st, ctx.throttle_act, ctx.gimbal_act, &mp, dt, t);

            // (4) Telemetry.
            if tick.is_multiple_of(sc.telemetry) {
                rows.push(self.row(t, &st, &ctx, &fz));
            }

            // (5) RK4 step.
            let mut next = rk4_step(&st, dt, |s| {
                let air = self.air(s, t);
                let a = self.aero_at(s, &air, mp.cg_x);
                let force_b = fz.thrust_f_b + a.force_b;
                let force_i = s.att_ib.transform_vector(&force_b)
                    + self.models.gravity.accel_i(&s.pos_i) * mp.mass;
                let loads = Loads {
                    force_i,
                    torque_b: fz.thrust_t_b + a.torque_b,
                    mdot: fz.mdot,
                };
                derivatives(s, mp.mass, &mp.inertia_b, &loads)
            });
            next.prop_mass = if fz.exhausts {
                0.0
            } else {
                next.prop_mass.max(0.0)
            };

            // Ground contact: base altitude from > 0 to <= 0 in the tick.
            let a0 = self.base_altitude(&st);
            let a1 = self.base_altitude(&next);
            if a0 > 0.0 && a1 <= 0.0 {
                let f = a0 / (a0 - a1);
                let td_state = lerp_state(&st, &next, f);
                let t_td = t + f * dt;
                let mp_td = self.models.mass.properties(td_state.prop_mass);
                let fz_td = self.forces(
                    &td_state,
                    ctx.throttle_act,
                    ctx.gimbal_act,
                    &mp_td,
                    dt,
                    t_td,
                );
                return self.contact(t_td, &td_state, &ctx, &fz_td, rows, first_abort_t);
            }

            st = next;
            tick += 1;
        }
    }

    /// Ends the run at ground contact in state `td` at time `t`.
    fn contact(
        &self,
        t: f64,
        td: &RigidBodyState,
        ctx: &LogCtx,
        fz: &TickForces,
        mut rows: Vec<TelemetryRow>,
        first_abort_t: Option<f64>,
    ) -> RunResult {
        let row = self.row(t, td, ctx, fz);
        let (_, v) = self.enu(t, td);
        let up = td.pos_i.normalize();
        let nose = td.att_ib.transform_vector(&Vector3::x());
        let tilt = nose.dot(&up).clamp(-1.0, 1.0).acos().to_degrees();
        let base =
            self.pad_enu.transpose() * (eci_to_ecef(&self.base_point_i(td), t) - self.pad_origin);
        let touchdown = TouchdownState {
            t,
            vel_enu: v,
            tilt_deg: tilt,
            horiz_offset_m: base.x.hypot(base.y),
            prop_mass: td.prop_mass,
            alt: row.base_altitude,
            cg_alt: row.altitude,
            omega_b: td.omega_b,
        };
        rows.push(row);
        RunResult {
            telemetry: Telemetry { rows },
            end: EndReason::GroundContact,
            touchdown: Some(touchdown),
            final_status: ctx.status,
            first_abort_t,
            fault_onset_t: self.fault_onset(t),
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

fn earth_rate() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, OMEGA_EARTH)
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
            },
            max,
        );
        assert_eq!(n, 3);
        assert_eq!(c, CommandFrame::SAFE);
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
    }
}
