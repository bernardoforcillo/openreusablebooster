//! Loop di simulazione deterministico multi-frequenza.
//!
//! Convenzioni:
//! - Integrazione in ECI (a t = 0 coincide con ECEF), RK4 a passo fisso
//!   `1 / physics_hz`. Il tempo e' un contatore intero di tick: `t = tick / hz`,
//!   mai una somma di float.
//! - Ordine dentro un tick `k`: (1) i sensori dovuti campionano la verita' al
//!   tick `k`; (2) se dovuto, il FSW riceve i campioni accumulati dall'ultima
//!   chiamata e il suo comando (sanificato) resta costante fino alla chiamata
//!   successiva (zero-order hold); (3) l'attuatore gimbal avanza di `dt`;
//!   (4) se dovuta si registra la riga di telemetria; (5) passo RK4 `k -> k+1`.
//! - Asse corpo +x = muso; ugello in x = 0. Spinta lungo +x deflessa dal gimbal
//!   (pitch attorno a y corpo, yaw attorno a z corpo), coppia `r_ugello × F`
//!   con `r_ugello = (0 - cg_x, 0, 0)`.
//! - Aerodinamica sulla velocita' relativa all'aria (Terra rotante + vento).
//!   `aoa` = angolo tra +x corpo e la velocita' relativa: discesa di coda
//!   (motore avanti) = 180 gradi. Forza assiale `-ca·q·S` lungo x, forza
//!   normale `cn·q·S` opposta alla componente trasversale della velocita'
//!   relativa, applicata in `xcp`. Sotto `MIN_AIRSPEED` nessuna forza.
//! - Spinta e portata del motore sono costanti nel tick; gravita' e
//!   aerodinamica sono rivalutate in ogni stadio RK4. Se nel tick il
//!   propellente finirebbe, spinta e portata sono scalate cosi' che il
//!   propellente arrivi esattamente a 0 a fine tick.

use crate::dynamics::{Loads, derivatives};
use crate::integrator::rk4_step;
use crate::scenario::{Scenario, ScenarioError};
use crate::state::RigidBodyState;
use crate::telemetry::{Telemetry, TelemetryRow};
use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, SensorFrame, TimeNs};
use nalgebra::{Matrix3, Rotation3, Unit, UnitQuaternion, Vector3};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sim_models::env::earth::{
    OMEGA_EARTH, RE, eci_to_ecef, enu_basis, geodetic_to_ecef, geometric_to_geopotential,
};
use sim_models::env::{Atmosphere, Gravity, PointMassJ2, UsStd1976};
use sim_models::sensors::{
    GNSS_SEED_ID, Gnss, IMU_SEED_ID, Imu, RADAR_SEED_ID, RadarAltimeter, Sensor, Truth,
};
use sim_models::vehicle::{
    Aero, ConfigError, Engine, LinearEngine, MassModel, MassProps, TableAero, VehicleConfig,
};
use std::fmt;

/// Velocita' relativa all'aria sotto cui le forze aerodinamiche sono nulle, m/s.
pub const MIN_AIRSPEED: f64 = 1e-3;

#[derive(Debug)]
pub enum SimError {
    InvalidScenario(ScenarioError),
    InvalidVehicle(ConfigError),
    /// Una frequenza (FSW, telemetria o sensore) non divide `physics_hz`.
    InvalidRate(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScenario(e) => write!(f, "{e}"),
            Self::InvalidVehicle(e) => write!(f, "{e}"),
            Self::InvalidRate(s) => write!(f, "frequenza non valida: {s}"),
        }
    }
}

impl std::error::Error for SimError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    GroundContact,
    Timeout,
}

/// Stato al contatto col suolo, interpolato linearmente a quota 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchdownState {
    pub t: f64,
    /// Velocita' relativa al suolo in ENU del pad, m/s.
    pub vel_enu: Vector3<f64>,
    /// Angolo tra +x corpo e la verticale locale, gradi.
    pub tilt_deg: f64,
    /// Distanza orizzontale (E, N) dal pad, m.
    pub horiz_offset_m: f64,
    pub prop_mass: f64,
    /// Quota geometrica dello stato interpolato (~0), m.
    pub alt: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunResult {
    pub telemetry: Telemetry,
    pub end: EndReason,
    pub touchdown: Option<TouchdownState>,
}

/// Carichi aerodinamici in assi corpo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeroLoads {
    pub force_b: Vector3<f64>,
    /// Coppia attorno al cg, assi corpo.
    pub torque_b: Vector3<f64>,
    pub mach: f64,
    /// Angolo d'attacco totale in [0, pi], rad.
    pub aoa: f64,
}

/// Forze aerodinamiche dalla velocita' relativa all'aria in assi corpo.
///
/// Restituisce zero (anche Mach e aoa) se `|v_rel_b| < MIN_AIRSPEED` o non e'
/// finita.
pub fn aero_loads(
    aero: &impl Aero,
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
    // La forza assiale passa per l'asse x: solo la normale genera coppia.
    let torque_b = Vector3::new(c.xcp - cg_x, 0.0, 0.0).cross(&normal);
    AeroLoads {
        force_b: axial + normal,
        torque_b,
        mach,
        aoa,
    }
}

/// Forza e coppia (attorno al cg) della spinta in assi corpo.
/// `gimbal = [pitch attorno a y, yaw attorno a z]`, rad.
pub fn thrust_loads(thrust: f64, gimbal: [f64; 2], cg_x: f64) -> (Vector3<f64>, Vector3<f64>) {
    let (sp, cp) = gimbal[0].sin_cos();
    let (sy, cy) = gimbal[1].sin_cos();
    // Rz(yaw) * Ry(pitch) * x
    let f = Vector3::new(cy * cp, sy * cp, -sp) * thrust;
    let r = Vector3::new(-cg_x, 0.0, 0.0);
    (f, r.cross(&f))
}

/// Sanifica un comando del FSW.
///
/// - throttle non finito: motore spento, throttle 0, +1 al contatore;
/// - gimbal non finito: 0, +1 al contatore per asse;
/// - valori finiti fuori range: clamp (throttle in [0, 1], gimbal in
///   [-max_gimbal, max_gimbal]) senza contare.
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
        },
        invalid,
    )
}

fn mode_index(m: FswMode) -> u32 {
    match m {
        FswMode::Coast => 0,
        FswMode::Ignition => 1,
        FswMode::LandingBurn => 2,
        FswMode::Touchdown => 3,
        FswMode::Abort => 4,
    }
}

/// Ogni quanti tick fisici scatta un evento a `rate` Hz.
fn ticks_per(physics_hz: u32, rate: f64, name: &str) -> Result<u64, SimError> {
    let ok = rate.is_finite()
        && rate >= 1.0
        && rate.fract() == 0.0
        && rate <= f64::from(physics_hz)
        && physics_hz.is_multiple_of(rate as u32);
    if !ok {
        return Err(SimError::InvalidRate(format!(
            "{name} = {rate} Hz non divide physics_hz = {physics_hz}"
        )));
    }
    Ok(u64::from(physics_hz / rate as u32))
}

fn ns_at(tick: u64, hz: u64) -> TimeNs {
    TimeNs((u128::from(tick) * 1_000_000_000 / u128::from(hz)) as u64)
}

/// Dati dell'aria in un punto.
struct Air {
    density: f64,
    pressure: f64,
    speed_of_sound: f64,
    /// Velocita' relativa all'aria, ECI.
    v_rel_i: Vector3<f64>,
}

/// Carichi valutati all'inizio di un tick.
struct TickForces {
    /// Forze non gravitazionali (spinta + aero) in assi corpo.
    nongrav_b: Vector3<f64>,
    thrust_f_b: Vector3<f64>,
    thrust_t_b: Vector3<f64>,
    mdot: f64,
    thrust: f64,
    mach: f64,
    /// La portata del tick esaurisce il propellente.
    exhausts: bool,
}

#[derive(Debug, Clone, Copy)]
struct Schedule {
    hz: u64,
    fsw: u64,
    telemetry: u64,
    imu: u64,
    gnss: u64,
    radar: u64,
    end_tick: u64,
}

/// Simulazione di un booster con un software di volo esterno.
pub struct Simulation {
    vehicle: VehicleConfig,
    scenario: Scenario,
    mass: MassModel,
    engine: LinearEngine,
    aero: TableAero,
    gravity: PointMassJ2,
    sched: Schedule,
    pad_lat: f64,
    pad_lon: f64,
    /// Origine ENU (pad a quota 0), ECEF.
    pad_origin: Vector3<f64>,
    /// Colonne E, N, U del pad in ECEF.
    pad_enu: Matrix3<f64>,
}

impl Simulation {
    /// Crea la simulazione.
    ///
    /// Errori: scenario non valido, veicolo non valido (inclusa inerzia a
    /// secco non positiva, che renderebbe singolare la dinamica) o una
    /// frequenza (FSW, telemetria, IMU 100 Hz, GNSS 10 Hz, radar 20 Hz) che
    /// non divide `physics_hz`.
    pub fn new(vehicle: VehicleConfig, scenario: Scenario) -> Result<Self, SimError> {
        scenario.validate().map_err(SimError::InvalidScenario)?;
        vehicle.validate().map_err(SimError::InvalidVehicle)?;
        let aero = vehicle.aero().map_err(SimError::InvalidVehicle)?;
        if vehicle.mass.dry_inertia.iter().any(|&i| i <= 0.0) {
            return Err(SimError::InvalidVehicle(ConfigError::Invalid(
                "mass.dry_inertia: ogni componente deve essere > 0".into(),
            )));
        }
        let r = &scenario.rates;
        let p = r.physics_hz;
        let end_tick = (scenario.duration_s * f64::from(p)).round() as u64;
        if end_tick == 0 {
            return Err(SimError::InvalidScenario(ScenarioError::Invalid(
                "duration_s: inferiore a un tick".into(),
            )));
        }
        let sched = Schedule {
            hz: u64::from(p),
            fsw: ticks_per(p, f64::from(r.fsw_hz), "fsw_hz")?,
            telemetry: ticks_per(p, f64::from(r.telemetry_hz), "telemetry_hz")?,
            imu: ticks_per(p, Imu::RATE_HZ, "imu")?,
            gnss: ticks_per(p, Gnss::RATE_HZ, "gnss")?,
            radar: ticks_per(p, RadarAltimeter::RATE_HZ, "radar")?,
            end_tick,
        };
        let pad_lat = scenario.pad_lat_deg.to_radians();
        let pad_lon = scenario.pad_lon_deg.to_radians();
        Ok(Self {
            mass: vehicle.mass_model(),
            engine: vehicle.engine(),
            aero,
            gravity: PointMassJ2::EARTH,
            sched,
            pad_lat,
            pad_lon,
            pad_origin: geodetic_to_ecef(pad_lat, pad_lon, 0.0),
            pad_enu: enu_basis(pad_lat, pad_lon),
            vehicle,
            scenario,
        })
    }

    pub fn scenario(&self) -> &Scenario {
        &self.scenario
    }

    /// Stato iniziale in ECI (= ECEF a t = 0).
    ///
    /// Assetto: a tilt 0 il corpo ha +x = Up, +y = Est, +z = Nord; il muso e'
    /// poi inclinato di `tilt_deg` verso l'azimut `tilt_azimuth_deg` (da nord
    /// verso est). `omega_b` e' preso cosi' com'e' come velocita' angolare
    /// inerziale.
    fn initial_state(&self) -> RigidBodyState {
        let i = &self.scenario.initial;
        let b = enu_basis(self.pad_lat, self.pad_lon);
        let (e, n, u) = (
            b.column(0).into_owned(),
            b.column(1).into_owned(),
            b.column(2).into_owned(),
        );
        let pos = geodetic_to_ecef(self.pad_lat, self.pad_lon, i.alt_m);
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

    fn air(&self, s: &RigidBodyState) -> Air {
        let r = s.pos_i.norm();
        let v_ground = s.vel_i - earth_rate().cross(&s.pos_i);
        if !self.scenario.env.atmosphere {
            return Air {
                density: 0.0,
                pressure: 0.0,
                speed_of_sound: 0.0,
                v_rel_i: v_ground,
            };
        }
        let atm = UsStd1976.sample(geometric_to_geopotential(r - RE));
        // Base ENU locale espressa in ECI: lat/lon calcolate dalla posizione
        // inerziale (la rotazione terrestre e' attorno a z).
        let lat = (s.pos_i.z / r).clamp(-1.0, 1.0).asin();
        let lon = s.pos_i.y.atan2(s.pos_i.x);
        let wind_i = enu_basis(lat, lon) * Vector3::from(self.scenario.env.wind_enu_mps);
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
            &self.aero,
            &v_rel_b,
            air.density,
            air.speed_of_sound,
            self.vehicle.geometry.ref_area,
            cg_x,
        )
    }

    fn forces(
        &self,
        s: &RigidBodyState,
        cmd: &CommandFrame,
        gimbal: [f64; 2],
        mp: &MassProps,
        dt: f64,
    ) -> TickForces {
        let air = self.air(s);
        let throttle = if cmd.engine_on { cmd.throttle } else { 0.0 };
        let out = self.engine.output(throttle, air.pressure, s.prop_mass);
        let (mut thrust, mut mdot) = (out.thrust.max(0.0), out.mdot.max(0.0));
        let prop = s.prop_mass.max(0.0);
        let exhausts = mdot > 0.0 && mdot * dt >= prop;
        if exhausts {
            // Il propellente finisce dentro il tick: impulso e massa scalati.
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

    fn truth(&self, t: f64, s: &RigidBodyState, specific_force_b: Vector3<f64>) -> Truth {
        Truth {
            t,
            pos_ecef: eci_to_ecef(&s.pos_i, t),
            vel_ecef: eci_to_ecef(&(s.vel_i - earth_rate().cross(&s.pos_i)), t),
            att_ib: s.att_ib,
            omega_b: s.omega_b,
            specific_force_b,
            altitude: s.pos_i.norm() - RE,
        }
    }

    /// Posizione e velocita' (relativa al suolo) in ENU del pad.
    fn enu(&self, t: f64, s: &RigidBodyState) -> (Vector3<f64>, Vector3<f64>) {
        let tr = self.pad_enu.transpose();
        let p = tr * (eci_to_ecef(&s.pos_i, t) - self.pad_origin);
        let v = tr * eci_to_ecef(&(s.vel_i - earth_rate().cross(&s.pos_i)), t);
        (p, v)
    }

    #[allow(clippy::too_many_arguments)]
    fn row(
        &self,
        t: f64,
        s: &RigidBodyState,
        cmd: &CommandFrame,
        status: &FswStatus,
        invalid: u32,
        mach: f64,
        thrust: f64,
    ) -> TelemetryRow {
        let (p, v) = self.enu(t, s);
        let q_enu_ecef = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            self.pad_enu.transpose(),
        ));
        let q_ecef_eci = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -OMEGA_EARTH * t);
        let q = (q_enu_ecef * q_ecef_eci * s.att_ib).into_inner();
        TelemetryRow {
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
            throttle: cmd.throttle,
            gimbal_pitch: cmd.gimbal_pitch_rad,
            gimbal_yaw: cmd.gimbal_yaw_rad,
            engine_on: cmd.engine_on,
            mode: mode_index(status.mode),
            fault_code: u32::from(status.fault_code),
            invalid_cmd_count: invalid,
            altitude: s.pos_i.norm() - RE,
            mach,
            thrust,
        }
    }

    /// Esegue la simulazione fino al contatto col suolo o a `duration_s`.
    ///
    /// Ogni chiamata riparte dallo stato iniziale con generatori freschi:
    /// due chiamate con lo stesso FSW producono risultati identici bit per bit.
    pub fn run(&mut self, fsw: &mut dyn FlightComputer) -> RunResult {
        let sc = self.sched;
        let hz_f = sc.hz as f64;
        let dt = 1.0 / hz_f;
        let seed = self.scenario.seed;
        let mut rng_imu = ChaCha8Rng::seed_from_u64(seed ^ IMU_SEED_ID);
        let mut rng_gnss = ChaCha8Rng::seed_from_u64(seed ^ GNSS_SEED_ID);
        let mut rng_radar = ChaCha8Rng::seed_from_u64(seed ^ RADAR_SEED_ID);
        let mut imu = Imu::new(&mut rng_imu);
        let mut gnss = Gnss::new();
        let mut radar = RadarAltimeter::new();
        let mut gimbal = self.vehicle.gimbal();
        let max_gimbal = gimbal.max_angle;

        let mut st = self.initial_state();
        let mut cmd = CommandFrame::SAFE;
        let mut invalid: u32 = 0;
        let mut status = fsw.status();
        let mut pending = SensorFrame::default();
        let mut rows = Vec::new();
        let mut tick: u64 = 0;

        loop {
            let t = tick as f64 / hz_f;
            let mp = self.mass.properties(st.prop_mass);

            if tick >= sc.end_tick {
                if tick.is_multiple_of(sc.telemetry) {
                    let fz = self.forces(&st, &cmd, gimbal.angle(), &mp, dt);
                    rows.push(self.row(t, &st, &cmd, &status, invalid, fz.mach, fz.thrust));
                }
                return RunResult {
                    telemetry: Telemetry { rows },
                    end: EndReason::Timeout,
                    touchdown: None,
                };
            }

            // (1) Sensori: verita' con i carichi del comando in vigore.
            let fz = self.forces(&st, &cmd, gimbal.angle(), &mp, dt);
            let truth = self.truth(t, &st, fz.nongrav_b / mp.mass);
            if tick.is_multiple_of(sc.imu)
                && let Some(x) = imu.sample(&truth, &mut rng_imu)
            {
                pending.imu = Some(x);
            }
            if tick.is_multiple_of(sc.gnss)
                && let Some(x) = gnss.sample(&truth, &mut rng_gnss)
            {
                pending.gnss = Some(x);
            }
            if tick.is_multiple_of(sc.radar)
                && let Some(x) = radar.sample(&truth, &mut rng_radar)
            {
                pending.radar = Some(x);
            }

            // (2) FSW con zero-order hold.
            if tick.is_multiple_of(sc.fsw) {
                let raw = fsw.step(ns_at(tick, sc.hz), &pending);
                pending = SensorFrame::default();
                let (c, n) = sanitize_command(&raw, max_gimbal);
                cmd = c;
                invalid = invalid.saturating_add(n);
                status = fsw.status();
            }

            // (3) Gimbal e carichi del passo.
            let angles = gimbal.update([cmd.gimbal_pitch_rad, cmd.gimbal_yaw_rad], dt);
            let fz = self.forces(&st, &cmd, angles, &mp, dt);

            // (4) Telemetria.
            if tick.is_multiple_of(sc.telemetry) {
                rows.push(self.row(t, &st, &cmd, &status, invalid, fz.mach, fz.thrust));
            }

            // (5) Passo RK4.
            let mut next = rk4_step(&st, dt, |s| {
                let air = self.air(s);
                let a = self.aero_at(s, &air, mp.cg_x);
                let force_b = fz.thrust_f_b + a.force_b;
                let force_i =
                    s.att_ib.transform_vector(&force_b) + self.gravity.accel_i(&s.pos_i) * mp.mass;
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

            // Contatto col suolo: quota da > 0 a <= 0 nel tick.
            let a0 = st.pos_i.norm() - RE;
            let a1 = next.pos_i.norm() - RE;
            if a0 > 0.0 && a1 <= 0.0 {
                let f = a0 / (a0 - a1);
                let td_state = lerp_state(&st, &next, f);
                let t_td = t + f * dt;
                let mp_td = self.mass.properties(td_state.prop_mass);
                let fz_td = self.forces(&td_state, &cmd, angles, &mp_td, dt);
                let row = self.row(
                    t_td,
                    &td_state,
                    &cmd,
                    &status,
                    invalid,
                    fz_td.mach,
                    fz_td.thrust,
                );
                let (p, v) = self.enu(t_td, &td_state);
                let up = td_state.pos_i.normalize();
                let nose = td_state.att_ib.transform_vector(&Vector3::x());
                let tilt = nose.dot(&up).clamp(-1.0, 1.0).acos().to_degrees();
                let touchdown = TouchdownState {
                    t: t_td,
                    vel_enu: v,
                    tilt_deg: tilt,
                    horiz_offset_m: p.x.hypot(p.y),
                    prop_mass: td_state.prop_mass,
                    alt: row.altitude,
                };
                rows.push(row);
                return RunResult {
                    telemetry: Telemetry { rows },
                    end: EndReason::GroundContact,
                    touchdown: Some(touchdown),
                };
            }

            st = next;
            tick += 1;
        }
    }
}

fn earth_rate() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, OMEGA_EARTH)
}

/// Interpolazione lineare tra due stati (assetto con nlerp).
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
        // r = (-15, 0, 0), Fz < 0: r x F = (0, 15 Fz, 0), coppia di beccheggio negativa.
        let expected = Vector3::new(-15.0, 0.0, 0.0).cross(&f);
        assert_eq!(t, expected);
        assert!(t.y < 0.0 && t.x == 0.0 && t.z == 0.0);
        let (f, t) = thrust_loads(1000.0, [0.0, p], 15.0);
        assert!((f.y - 1000.0 * p.sin()).abs() < 1e-9);
        // r x F = (0, 0, -15 Fy): coppia di imbardata negativa.
        assert!(t.z < 0.0 && (t.z + 15.0 * f.y).abs() < 1e-9);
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
}
