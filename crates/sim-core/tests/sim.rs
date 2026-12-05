//! Test di integrazione del loop di simulazione (Task 6).

use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, SensorFrame, TimeNs};
use nalgebra::Vector3;
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, SimError, Simulation, aero_loads};
use sim_core::telemetry::TelemetryRow;
use sim_models::vehicle::{TableAero, VehicleConfig};
use std::path::Path;

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

const BASE: &str = r#"
name = "test"
seed = 42
duration_s = 60.0
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
alt_m = 1000.0
vel_enu_mps = [0.0, 0.0, 0.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 0.0
omega_b = [0.0, 0.0, 0.0]

[env]
atmosphere = false
wind_enu_mps = [0.0, 0.0, 0.0]

[rates]
physics_hz = 1000
fsw_hz = 100
telemetry_hz = 100
"#;

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(Path::new(VEHICLE)).unwrap()
}

fn scenario(f: impl FnOnce(&mut Scenario)) -> Scenario {
    let mut s: Scenario = BASE.parse().unwrap();
    f(&mut s);
    s
}

fn run(s: Scenario, fsw: &mut dyn FlightComputer) -> RunResult {
    Simulation::new(vehicle(), s).unwrap().run(fsw)
}

/// FSW di test: comanda sempre `CommandFrame::SAFE`.
struct NullFsw;

impl FlightComputer for NullFsw {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

/// FSW che restituisce un comando fisso.
struct ConstFsw(CommandFrame);

impl FlightComputer for ConstFsw {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        self.0
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::LandingBurn,
            fault_code: 7,
        }
    }
}

/// FSW che registra i frame ricevuti e produce un comando dipendente dai
/// sensori, cosi' la telemetria dipende dal rumore.
#[derive(Default)]
struct RecordingFsw {
    frames: Vec<(u64, SensorFrame)>,
}

impl FlightComputer for RecordingFsw {
    fn step(&mut self, t: TimeNs, s: &SensorFrame) -> CommandFrame {
        self.frames.push((t.0, *s));
        let a = s.imu.map_or(0.0, |i| i.accel_b[1]);
        CommandFrame {
            gimbal_pitch_rad: 1e-3 * a,
            ..CommandFrame::SAFE
        }
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

fn frame_bits(f: &SensorFrame) -> Vec<u64> {
    let mut v = Vec::new();
    if let Some(i) = f.imu {
        v.push(i.t.0);
        v.extend(i.accel_b.iter().chain(&i.gyro_b).map(|x| x.to_bits()));
    }
    if let Some(g) = f.gnss {
        v.push(g.t.0);
        v.extend(g.pos_ecef.iter().chain(&g.vel_ecef).map(|x| x.to_bits()));
    }
    if let Some(r) = f.radar {
        v.push(r.t.0);
        v.push(r.range_m.to_bits());
    }
    v
}

fn row_bits(r: &TelemetryRow) -> Vec<u64> {
    r.values().iter().map(|x| x.to_bits()).collect()
}

fn speed(r: &TelemetryRow) -> f64 {
    Vector3::new(r.vel_e, r.vel_n, r.vel_u).norm()
}

#[test]
fn vacuum_drop_matches_energy() {
    let r = run(scenario(|_| {}), &mut NullFsw);
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.expect("touchdown");
    let v = td.vel_enu.norm();
    let expected = (2.0 * 9.80 * 1000.0_f64).sqrt();
    assert!(
        ((v - expected) / expected).abs() < 5e-3,
        "{v} vs {expected}"
    );
}

#[test]
fn drag_slows_drop() {
    let vac = run(
        scenario(|s| {
            s.initial.alt_m = 5000.0;
            s.duration_s = 120.0;
        }),
        &mut NullFsw,
    );
    let air = run(
        scenario(|s| {
            s.initial.alt_m = 5000.0;
            s.duration_s = 120.0;
            s.env.atmosphere = true;
        }),
        &mut NullFsw,
    );
    let v_vac = vac.touchdown.unwrap().vel_enu.norm();
    let v_air = air.touchdown.unwrap().vel_enu.norm();
    assert!(v_air < v_vac, "{v_air} vs {v_vac}");
    // Caduta di coda (motore avanti): aoa ~180 deg, nessun NaN, Mach > 0.
    assert!(
        air.telemetry
            .rows
            .iter()
            .all(|r| r.values().iter().all(|x| x.is_finite()))
    );
    assert!(air.telemetry.rows.iter().any(|r| r.mach > 0.5));
}

#[test]
fn same_seed_bit_identical() {
    let s = || {
        scenario(|s| {
            s.duration_s = 3.0;
            s.env.atmosphere = true;
        })
    };
    let (mut fa, mut fb) = (RecordingFsw::default(), RecordingFsw::default());
    let a = run(s(), &mut fa);
    let b = run(s(), &mut fb);
    assert_eq!(a.telemetry.rows.len(), b.telemetry.rows.len());
    assert!(!a.telemetry.rows.is_empty());
    for (x, y) in a.telemetry.rows.iter().zip(&b.telemetry.rows) {
        assert_eq!(row_bits(x), row_bits(y));
    }
    assert_eq!(fa.frames.len(), fb.frames.len());
    for (x, y) in fa.frames.iter().zip(&fb.frames) {
        assert_eq!(x.0, y.0);
        assert_eq!(frame_bits(&x.1), frame_bits(&y.1));
    }
}

#[test]
fn rerun_same_simulation_is_identical() {
    let mut sim = Simulation::new(vehicle(), scenario(|s| s.duration_s = 1.0)).unwrap();
    let (mut fa, mut fb) = (RecordingFsw::default(), RecordingFsw::default());
    let a = sim.run(&mut fa);
    let b = sim.run(&mut fb);
    for (x, y) in a.telemetry.rows.iter().zip(&b.telemetry.rows) {
        assert_eq!(row_bits(x), row_bits(y));
    }
    for (x, y) in fa.frames.iter().zip(&fb.frames) {
        assert_eq!(frame_bits(&x.1), frame_bits(&y.1));
    }
}

#[test]
fn different_seed_differs() {
    let (mut fa, mut fb) = (RecordingFsw::default(), RecordingFsw::default());
    let a = run(scenario(|s| s.duration_s = 1.0), &mut fa);
    let b = run(
        scenario(|s| {
            s.duration_s = 1.0;
            s.seed = 43;
        }),
        &mut fb,
    );
    let differs = fa
        .frames
        .iter()
        .zip(&fb.frames)
        .any(|(x, y)| frame_bits(&x.1) != frame_bits(&y.1));
    assert!(differs);
    let tel_differs = a
        .telemetry
        .rows
        .iter()
        .zip(&b.telemetry.rows)
        .any(|(x, y)| row_bits(x) != row_bits(y));
    assert!(tel_differs);
}

#[test]
fn ground_contact_interpolated() {
    let r = run(scenario(|_| {}), &mut NullFsw);
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    assert!(td.alt.abs() < 1e-6, "{}", td.alt);
    let dt = 1e-3;
    for row in &r.telemetry.rows {
        assert!(row.altitude >= -speed(row) * dt, "{}", row.altitude);
    }
    let last = r.telemetry.rows.last().unwrap();
    assert!(last.altitude.abs() < 1e-6);
    assert_eq!(last.t, td.t);
    // Il contatto cade tra due tick consecutivi, nessun rimbalzo.
    let prev = &r.telemetry.rows[r.telemetry.rows.len() - 2];
    assert!(prev.altitude > 0.0 && td.t > prev.t && td.t - prev.t <= 0.01 + 1e-12);
    // Caduta verticale dal pad: offset orizzontale piccolo, assetto verticale.
    assert!(td.horiz_offset_m < 5.0, "{}", td.horiz_offset_m);
    assert!(td.tilt_deg < 0.1, "{}", td.tilt_deg);
    assert_eq!(td.prop_mass, 0.0);
}

#[test]
fn nan_command_is_engine_off_and_counted() {
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: f64::NAN,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
    });
    let r = run(
        scenario(|s| {
            s.duration_s = 2.0;
            s.initial.prop_mass_kg = 5000.0;
        }),
        &mut fsw,
    );
    assert!(
        r.telemetry
            .rows
            .iter()
            .all(|r| r.thrust == 0.0 && !r.engine_on)
    );
    let last = r.telemetry.rows.last().unwrap();
    assert!(last.invalid_cmd_count > 0);
    assert_eq!(last.invalid_cmd_count, 200);
    assert_eq!(last.prop_mass, 5000.0);
    assert_eq!((last.mode, last.fault_code), (2, 7));
}

#[test]
fn nan_and_infinite_gimbal_and_throttle_are_counted() {
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: f64::INFINITY,
        gimbal_pitch_rad: f64::NAN,
        gimbal_yaw_rad: 0.01,
    });
    let r = run(scenario(|s| s.duration_s = 0.1), &mut fsw);
    let last = r.telemetry.rows.last().unwrap();
    // 10 chiamate FSW, 2 campi invalidi ciascuna.
    assert_eq!(last.invalid_cmd_count, 20);
    assert!(!last.engine_on && last.thrust == 0.0);
    assert_eq!(last.gimbal_pitch, 0.0);
    assert_eq!(last.gimbal_yaw, 0.01);
}

#[test]
fn out_of_range_commands_are_clamped_not_counted() {
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: 5.0,
        gimbal_pitch_rad: 1.0,
        gimbal_yaw_rad: -1.0,
    });
    let r = run(
        scenario(|s| {
            s.duration_s = 0.5;
            s.initial.prop_mass_kg = 5000.0;
        }),
        &mut fsw,
    );
    let max = 5.0_f64.to_radians();
    for row in &r.telemetry.rows {
        assert_eq!(row.invalid_cmd_count, 0);
        assert_eq!(row.throttle, 1.0);
        assert!((row.gimbal_pitch - max).abs() < 1e-15);
        assert!((row.gimbal_yaw + max).abs() < 1e-15);
        assert!(row.thrust > 0.0 && row.thrust <= 914e3);
    }
}

#[test]
fn full_burn_runs_out_of_propellant() {
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: 1.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
    });
    let r = run(
        scenario(|s| {
            s.duration_s = 5.0;
            s.initial.alt_m = 100.0;
            s.initial.prop_mass_kg = 500.0;
            s.env.atmosphere = true;
        }),
        &mut fsw,
    );
    assert_eq!(r.end, EndReason::Timeout);
    let rows = &r.telemetry.rows;
    assert_eq!(rows.last().unwrap().prop_mass, 0.0);
    assert!(
        rows.iter().all(|r| r.prop_mass >= 0.0),
        "massa sotto il secco"
    );
    assert!(rows[0].thrust > 0.0);
    let first_empty = rows.iter().position(|r| r.prop_mass == 0.0).unwrap();
    assert!(rows[first_empty..].iter().all(|r| r.thrust == 0.0));
    // ~500 / 299.7 kg/s = 1.67 s di combustione.
    let t_empty = rows[first_empty].t;
    assert!((1.6..=1.8).contains(&t_empty), "{t_empty}");
    // Ha guadagnato quota e velocita' verso l'alto.
    assert!(rows[first_empty].vel_u > 30.0);
}

#[derive(Default)]
struct CountingFsw {
    calls: usize,
    imu: usize,
    gnss: usize,
    radar: usize,
    times: Vec<u64>,
}

impl FlightComputer for CountingFsw {
    fn step(&mut self, t: TimeNs, s: &SensorFrame) -> CommandFrame {
        self.calls += 1;
        self.times.push(t.0);
        self.imu += usize::from(s.imu.is_some());
        self.gnss += usize::from(s.gnss.is_some());
        self.radar += usize::from(s.radar.is_some());
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

#[test]
fn sensors_respect_rates() {
    let mut fsw = CountingFsw::default();
    let r = run(scenario(|s| s.duration_s = 1.0), &mut fsw);
    assert_eq!(r.end, EndReason::Timeout);
    assert_eq!(fsw.calls, 100);
    assert_eq!((fsw.imu, fsw.gnss, fsw.radar), (100, 10, 20));
    // Tempi interi in ns, passo esatto di 10 ms.
    assert!(fsw.times.windows(2).all(|w| w[1] - w[0] == 10_000_000));
    assert_eq!(fsw.times[0], 0);
    // Telemetria a 100 Hz: righe a t = 0, 0.01, ..., 1.0.
    assert_eq!(r.telemetry.rows.len(), 101);
}

#[test]
fn radar_silent_above_5000_m() {
    let mut fsw = CountingFsw::default();
    run(
        scenario(|s| {
            s.duration_s = 1.0;
            s.initial.alt_m = 10_000.0;
        }),
        &mut fsw,
    );
    assert_eq!((fsw.imu, fsw.gnss, fsw.radar), (100, 10, 0));
}

#[test]
fn rates_must_divide_physics_rate() {
    let bad = [
        scenario(|s| s.rates.fsw_hz = 300),
        scenario(|s| s.rates.telemetry_hz = 0),
        // 1010 Hz: l'IMU a 100 Hz non divide.
        scenario(|s| {
            s.rates.physics_hz = 1010;
            s.rates.fsw_hz = 101;
            s.rates.telemetry_hz = 101;
        }),
    ];
    for s in bad {
        assert!(matches!(
            Simulation::new(vehicle(), s),
            Err(SimError::InvalidRate(_)) | Err(SimError::InvalidScenario(_))
        ));
    }
}

#[test]
fn above_86_km_is_finite() {
    let r = run(
        scenario(|s| {
            s.duration_s = 1.0;
            s.initial.alt_m = 100_000.0;
            s.env.atmosphere = true;
            s.initial.vel_enu_mps = [0.0, 0.0, -1000.0];
        }),
        &mut NullFsw,
    );
    assert!(
        r.telemetry
            .rows
            .iter()
            .all(|r| r.values().iter().all(|x| x.is_finite()))
    );
}

#[test]
fn initial_attitude_from_tilt() {
    // Tilt 0: asse +x corpo = Up locale.
    let r = run(scenario(|s| s.duration_s = 0.01), &mut NullFsw);
    let q = &r.telemetry.rows[0];
    let x = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        q.q_w, q.q_x, q.q_y, q.q_z,
    )) * Vector3::x();
    assert!((x - Vector3::z()).norm() < 1e-9, "{x}");
    // Tilt 90 verso azimut 90 (est): +x corpo = Est.
    let r = run(
        scenario(|s| {
            s.duration_s = 0.01;
            s.initial.tilt_deg = 90.0;
            s.initial.tilt_azimuth_deg = 90.0;
        }),
        &mut NullFsw,
    );
    let q = &r.telemetry.rows[0];
    let x = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        q.q_w, q.q_x, q.q_y, q.q_z,
    )) * Vector3::x();
    assert!((x - Vector3::x()).norm() < 1e-9, "{x}");
    // Posizione iniziale ENU = (0, 0, alt), velocita' relativa al suolo nulla.
    assert!(q.pos_e.abs() < 1e-6 && q.pos_n.abs() < 1e-6);
    assert!((q.pos_u - 1000.0).abs() < 1e-6);
    assert!(speed(q) < 1e-9);
}

#[test]
fn initial_ground_velocity_and_wind_in_enu() {
    let r = run(
        scenario(|s| {
            s.duration_s = 0.01;
            s.initial.vel_enu_mps = [10.0, -5.0, 2.0];
        }),
        &mut NullFsw,
    );
    let q = &r.telemetry.rows[0];
    assert!((q.vel_e - 10.0).abs() < 1e-9);
    assert!((q.vel_n + 5.0).abs() < 1e-9);
    assert!((q.vel_u - 2.0).abs() < 1e-9);
}

#[test]
fn scenario_parse_and_load_errors() {
    assert!("name = 1".parse::<Scenario>().is_err());
    let bad = BASE.replace("duration_s = 60.0", "duration_s = -1.0");
    assert!(bad.parse::<Scenario>().is_err());
    assert!(Scenario::load(Path::new("nonexistent.toml")).is_err());
    let s: Scenario = BASE.parse().unwrap();
    assert_eq!(s.seed, 42);
    assert_eq!(s.rates.physics_hz, 1000);
    // [rates] opzionale, con i default del brief.
    let no_rates = BASE.split("[rates]").next().unwrap();
    let s: Scenario = no_rates.parse().unwrap();
    assert_eq!(
        (s.rates.physics_hz, s.rates.fsw_hz, s.rates.telemetry_hz),
        (1000, 100, 100)
    );
}

fn booster_aero() -> TableAero {
    vehicle().aero().unwrap()
}

#[test]
fn aero_zero_at_zero_airspeed() {
    let a = booster_aero();
    for v in [Vector3::zeros(), Vector3::new(0.0, 5e-4, 0.0)] {
        let l = aero_loads(&a, &v, 1.225, 340.0, 10.52, 15.0);
        assert_eq!(l.force_b, Vector3::zeros());
        assert_eq!(l.torque_b, Vector3::zeros());
        assert_eq!(l.mach, 0.0);
    }
}

#[test]
fn aero_engine_first_descent() {
    let a = booster_aero();
    // Vento relativo dalla coda: velocita' relativa lungo -x corpo.
    let l = aero_loads(
        &a,
        &Vector3::new(-100.0, 0.0, 0.0),
        1.225,
        340.0,
        10.52,
        15.0,
    );
    assert!((l.aoa - std::f64::consts::PI).abs() < 1e-12);
    let q = 0.5 * 1.225 * 100.0 * 100.0;
    // ca(180) = -0.30: la forza spinge verso +x, cioe' si oppone al moto.
    assert!(
        (l.force_b.x - 0.30 * q * 10.52).abs() < 1e-6,
        "{}",
        l.force_b
    );
    assert_eq!((l.force_b.y, l.force_b.z), (0.0, 0.0));
    assert!(l.torque_b.norm() < 1e-9);
    // Muso avanti: resistenza lungo -x.
    let l = aero_loads(
        &a,
        &Vector3::new(100.0, 0.0, 0.0),
        1.225,
        340.0,
        10.52,
        15.0,
    );
    assert!(l.aoa.abs() < 1e-12 && l.force_b.x < 0.0);
    // Vento trasversale (aoa 90): forza normale opposta alla velocita'
    // trasversale, coppia dal braccio xcp - cg.
    let l = aero_loads(
        &a,
        &Vector3::new(0.0, 0.0, -50.0),
        1.225,
        340.0,
        10.52,
        15.0,
    );
    let q = 0.5 * 1.225 * 2500.0;
    assert!(
        (l.force_b.z - 1.5 * q * 10.52).abs() < 1e-6,
        "{}",
        l.force_b
    );
    // xcp(90) = 20.6: braccio +5.6 m, r x F = (5.6,0,0) x (0,0,Fz) = (0, -5.6 Fz, 0).
    assert!((l.torque_b.y + 5.6 * l.force_b.z).abs() < 1e-6);
    // Quasi coda-avanti con piccolo disallineamento: tutto finito.
    let l = aero_loads(
        &a,
        &Vector3::new(-300.0, 1e-9, 0.0),
        1.0,
        300.0,
        10.52,
        15.0,
    );
    assert!(
        l.force_b
            .iter()
            .chain(l.torque_b.iter())
            .all(|x| x.is_finite())
    );
    assert!((l.mach - 1.0).abs() < 1e-12);
}

/// Vento relativo a `aoa` gradi dal muso, con componente trasversale lungo
/// `dir` (versore nel piano y-z del corpo).
fn v_rel_at(aoa_deg: f64, speed: f64, dir: Vector3<f64>) -> Vector3<f64> {
    let a = aoa_deg.to_radians();
    (Vector3::x() * a.cos() + dir * a.sin()) * speed
}

#[test]
fn aero_normal_force_is_restoring_engine_first() {
    // Discesa motore-avanti (aoa tra 90 e 180): xcp (20.6-24 m) e' sopra il
    // cg (15 m), cioe' dietro rispetto al flusso. La forza normale deve
    // opporsi alla velocita' trasversale e la coppia deve riallineare la
    // coda al vento (stabilita' passiva richiesta dallo spec prima
    // dell'accensione).
    let a = booster_aero();
    // Caso del finding: aoa = 170 gradi, v_rel_b = 300 (-cos 10, sin 10, 0).
    let v = 300.0
        * Vector3::new(
            -10.0_f64.to_radians().cos(),
            10.0_f64.to_radians().sin(),
            0.0,
        );
    let l = aero_loads(&a, &v, 1.0, 300.0, 10.52, 15.0);
    assert!(
        (l.aoa.to_degrees() - 170.0).abs() < 1e-9,
        "{}",
        l.aoa.to_degrees()
    );
    assert!(l.force_b.y < 0.0, "Fy = {}", l.force_b.y);
    // Coppia di imbardata negativa: ruota +x verso -y, quindi la coda (-x)
    // verso +y, cioe' verso la velocita' relativa.
    assert!(l.torque_b.z < 0.0, "Mz = {}", l.torque_b.z);
    // Su tutta la meta' motore-avanti e in entrambi i piani trasversali.
    for aoa in [91.0, 105.0, 120.0, 135.0, 150.0, 165.0, 170.0, 179.0] {
        for dir in [Vector3::y(), Vector3::z(), -Vector3::y(), -Vector3::z()] {
            let v = v_rel_at(aoa, 250.0, dir);
            let l = aero_loads(&a, &v, 1.0, 300.0, 10.52, 15.0);
            let cross = Vector3::new(0.0, v.y, v.z);
            assert!(
                l.force_b.dot(&cross) < 0.0,
                "aoa {aoa}, dir {dir}: F = {}",
                l.force_b
            );
            // Coppia restauratrice: fa ruotare -x (coda) verso la velocita'
            // trasversale, cioe' (omega x (-x)) . cross > 0 per omega = torque.
            let tail_motion = l.torque_b.cross(&-Vector3::x());
            assert!(
                tail_motion.dot(&cross) > 0.0,
                "aoa {aoa}, dir {dir}: M = {}",
                l.torque_b
            );
        }
    }
}

/// Inclinazione (gradi) dell'asse +x corpo dalla verticale locale e scarto
/// orizzontale (m) dal pad, al contatto.
fn engine_first_drop(f: impl FnOnce(&mut Scenario)) -> (f64, f64) {
    let r = run(
        scenario(|s| {
            s.initial.alt_m = 5000.0;
            s.duration_s = 120.0;
            s.initial.prop_mass_kg = 3000.0;
            s.env.atmosphere = true;
            f(s);
        }),
        &mut NullFsw,
    );
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    (td.tilt_deg, td.horiz_offset_m)
}

#[test]
fn engine_first_drop_is_passively_stable() {
    // Scenario drop_5km: caduta senza spinta, senza vento, con atmosfera.
    // Con cn < 0 oltre 90 gradi il booster si capovolgeva (tilt 41 gradi,
    // scarto 324 m); con la convenzione corretta l'assetto resta verticale e
    // lo scarto e' quello della caduta nel vuoto (~16 m, Coriolis + J2).
    let v = vehicle();
    let s = Scenario::load(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../scenarios/drop_5km.toml"
    )))
    .unwrap();
    let r = Simulation::new(v, s).unwrap().run(&mut NullFsw);
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    assert!(td.tilt_deg < 1.0, "tilt {}", td.tilt_deg);
    assert!(td.horiz_offset_m < 25.0, "offset {}", td.horiz_offset_m);
}

#[test]
fn engine_first_drop_recovers_from_initial_tilt() {
    // Muso inclinato di 5 gradi: la coppia aerodinamica riallinea la coda
    // alla velocita' e l'assetto non diverge.
    let (tilt, offset) = engine_first_drop(|s| {
        s.initial.tilt_deg = 5.0;
        s.initial.tilt_azimuth_deg = 30.0;
    });
    assert!(tilt < 5.0, "tilt {tilt}");
    assert!(offset < 100.0, "offset {offset}");
}

#[test]
fn start_at_or_below_ground_is_rejected() {
    // Regola: initial.alt_m > 0. Prima alt_m = -1 cadeva attraverso il
    // terreno fino al Timeout (-122.8 m dopo 5 s) e alt_m = 0 dava contatto
    // solo per un arrotondamento favorevole.
    for alt in [0.0, -0.0, -1.0, -1.0e4] {
        let s = scenario(|s| s.initial.alt_m = alt);
        assert!(s.validate().is_err(), "alt_m = {alt} accettato");
        assert!(
            matches!(
                Simulation::new(vehicle(), s),
                Err(SimError::InvalidScenario(_))
            ),
            "alt_m = {alt}"
        );
        let text = BASE.replace("alt_m = 1000.0", &format!("alt_m = {alt:?}"));
        assert!(text.parse::<Scenario>().is_err(), "{alt}");
    }
}
