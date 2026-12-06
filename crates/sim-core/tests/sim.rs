//! Test di integrazione del loop di simulazione (Task 6).

use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, NavEstimate, SensorFrame, TimeNs};
use nalgebra::Vector3;
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, SimError, SimModels, Simulation, aero_loads};
use sim_core::telemetry::TelemetryRow;
use sim_models::sensors::{Gnss, GnssConfig, Imu, ImuConfig, RadarAltimeter, RadarConfig};
use sim_models::vehicle::{TableAero, VehicleConfig};
use std::path::Path;

mod common;
use common::{BASE, ConstFsw, NullFsw, RecordingFsw};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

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

/// Tutte le colonne finite, tranne il canale di debug (NaN se assente).
fn finite_except_debug(r: &TelemetryRow) -> bool {
    TelemetryRow::COLUMNS
        .iter()
        .zip(r.values())
        .all(|(n, x)| n.starts_with("dbg_") || x.is_finite())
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
    // Contact on the nozzle exit: the CG falls 1000 m minus the dry cg_x.
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    let expected = (2.0 * 9.80 * (1000.0 - cg_x)).sqrt();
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
    assert!(air.telemetry.rows.iter().all(finite_except_debug));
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
        assert!(
            row.base_altitude >= -speed(row) * dt,
            "{}",
            row.base_altitude
        );
    }
    let last = r.telemetry.rows.last().unwrap();
    assert!(last.base_altitude.abs() < 1e-6);
    assert_eq!(last.t, td.t);
    // Il contatto cade tra due tick consecutivi, nessun rimbalzo.
    let prev = &r.telemetry.rows[r.telemetry.rows.len() - 2];
    assert!(prev.base_altitude > 0.0 && td.t > prev.t && td.t - prev.t <= 0.01 + 1e-12);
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
        // Dopo il ritardo d'accensione (0.2 s) il motore spinge.
        if row.t >= 0.2 {
            assert!(row.thrust > 0.0 && row.thrust <= 914e3, "{}", row.t);
        }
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
    // Ritardo d'accensione 0.2 s, poi spinta.
    assert!(rows.iter().filter(|r| r.t < 0.195).all(|r| r.thrust == 0.0));
    assert!(rows.iter().any(|r| r.thrust > 0.0));
    let first_empty = rows.iter().position(|r| r.prop_mass == 0.0).unwrap();
    assert!(rows[first_empty..].iter().all(|r| r.thrust == 0.0));
    // 0.2 s di ritardo + ~500 / 299.7 kg/s = 1.67 s di combustione + ~0.06 s
    // persi nella salita del primo ordine da 0.4 a 1 (0.6 * tau).
    let t_empty = rows[first_empty].t;
    assert!((1.85..=2.0).contains(&t_empty), "{t_empty}");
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
    // Latenze del booster: IMU 2 ms (il campione del tick 0 arriva alla
    // chiamata dei 10 ms, quello dei 990 ms dopo la fine), GNSS 50 ms, radar
    // 10 ms (tutti consegnati entro 1 s).
    assert_eq!((fsw.imu, fsw.gnss, fsw.radar), (99, 10, 20));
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
    assert_eq!((fsw.imu, fsw.gnss, fsw.radar), (99, 10, 0));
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
    assert!(r.telemetry.rows.iter().all(finite_except_debug));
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

#[test]
fn start_just_above_ground_is_immediate_contact() {
    // Quota positiva ma sotto la risoluzione di |r| - RE: il loop la tratta
    // come contatto immediato, mai come volo sotto terra.
    let r = run(
        scenario(|s| {
            s.initial.alt_m = 1e-12;
            s.duration_s = 5.0;
        }),
        &mut NullFsw,
    );
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    assert!(td.t < 1e-3, "{}", td.t);
    assert!(r.telemetry.rows.iter().all(|row| row.altitude > -1e-6));
}

/// FSW che registra, per ogni chiamata, l'eta' (ns) dei campioni ricevuti.
#[derive(Default)]
struct AgeFsw {
    imu: Vec<u64>,
    gnss: Vec<u64>,
    radar: Vec<u64>,
}

impl FlightComputer for AgeFsw {
    fn step(&mut self, t: TimeNs, s: &SensorFrame) -> CommandFrame {
        if let Some(x) = s.imu {
            self.imu.push(t.0 - x.t.0);
        }
        if let Some(x) = s.gnss {
            self.gnss.push(t.0 - x.t.0);
        }
        if let Some(x) = s.radar {
            self.radar.push(t.0 - x.t.0);
        }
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
fn sensor_latency_delays_delivery() {
    let mut fsw = AgeFsw::default();
    run(scenario(|s| s.duration_s = 1.0), &mut fsw);
    // GNSS: misura a 100 j ms, consegna a 100 j + 50 ms, che coincide con una
    // chiamata del FSW. Radar: misura a 50 j, consegna (e chiamata) a 50 j + 10.
    // IMU: consegna dopo 2 ms, letta alla chiamata successiva (+10 ms).
    assert!(fsw.gnss.iter().all(|&a| a == 50_000_000), "{:?}", fsw.gnss);
    assert!(
        fsw.radar.iter().all(|&a| a == 10_000_000),
        "{:?}",
        fsw.radar
    );
    assert!(fsw.imu.iter().all(|&a| a == 10_000_000), "{:?}", fsw.imu);
    assert_eq!(
        (fsw.imu.len(), fsw.gnss.len(), fsw.radar.len()),
        (99, 10, 20)
    );
}

/// Modelli di default con sensori sostituiti.
fn models_with(s: &Scenario, imu: ImuConfig, gnss: GnssConfig) -> SimModels {
    let mut m = SimModels::from_config(&vehicle(), s).unwrap();
    m.sensors = vec![
        Box::new(Imu::from_config(imu)),
        Box::new(Gnss::from_config(gnss)),
        Box::new(RadarAltimeter::from_config(RadarConfig {
            latency_s: 0.0,
            ..RadarConfig::default()
        })),
    ];
    m
}

#[test]
fn sensor_models_are_pluggable_and_rate_comes_from_the_model() {
    // Un IMU a 50 Hz senza latenza, passato con `with_models`: il loop usa la
    // frequenza e la latenza dichiarate dal modello, non costanti del nucleo.
    let s = scenario(|s| s.duration_s = 1.0);
    let models = models_with(
        &s,
        ImuConfig {
            rate_hz: 50.0,
            latency_s: 0.0,
            ..ImuConfig::default()
        },
        GnssConfig {
            latency_s: 0.0,
            ..GnssConfig::default()
        },
    );
    let mut sim = Simulation::with_models(vehicle(), s, models).unwrap();
    let mut fsw = AgeFsw::default();
    sim.run(&mut fsw);
    assert_eq!(
        (fsw.imu.len(), fsw.gnss.len(), fsw.radar.len()),
        (50, 10, 20)
    );
    assert!(
        fsw.imu
            .iter()
            .chain(&fsw.gnss)
            .chain(&fsw.radar)
            .all(|&a| a == 0)
    );
}

#[test]
fn invalid_sensor_models_are_rejected() {
    let s = scenario(|_| {});
    // Due sensori con lo stesso seed_id avrebbero sequenze casuali identiche.
    let mut m = SimModels::from_config(&vehicle(), &s).unwrap();
    m.sensors.push(Box::new(Gnss::new()));
    assert!(matches!(
        Simulation::with_models(vehicle(), s.clone(), m),
        Err(SimError::InvalidModel(_))
    ));
    // Frequenza che non divide physics_hz.
    let m = models_with(
        &s,
        ImuConfig {
            rate_hz: 300.0,
            ..ImuConfig::default()
        },
        GnssConfig::default(),
    );
    assert!(matches!(
        Simulation::with_models(vehicle(), s.clone(), m),
        Err(SimError::InvalidRate(_))
    ));
    // Latenza non finita.
    let m = models_with(
        &s,
        ImuConfig::default(),
        GnssConfig {
            latency_s: f64::NAN,
            ..GnssConfig::default()
        },
    );
    assert!(matches!(
        Simulation::with_models(vehicle(), s, m),
        Err(SimError::InvalidModel(_))
    ));
}

/// FSW che dichiara come stima l'ultimo fix GNSS, con assetto identita'
/// (corpo = ECEF).
#[derive(Default)]
struct EchoFsw {
    est: Option<NavEstimate>,
}

impl FlightComputer for EchoFsw {
    fn step(&mut self, _t: TimeNs, s: &SensorFrame) -> CommandFrame {
        if let Some(g) = s.gnss {
            self.est = Some(NavEstimate {
                t: g.t,
                pos_ecef: g.pos_ecef,
                vel_ecef: g.vel_ecef,
                q_ecef_b: [1.0, 0.0, 0.0, 0.0],
            });
        }
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
    fn estimate(&self) -> Option<NavEstimate> {
        self.est
    }
}

#[test]
fn telemetry_records_sensor_readings_and_fsw_estimate() {
    // GNSS senza rumore e senza latenza: la stima dichiarata dal FSW e'
    // esattamente lo stato vero all'istante del fix, e la telemetria la
    // riporta nello stesso frame (ENU del pad) dello stato vero.
    let s = scenario(|s| {
        s.duration_s = 2.0;
        s.initial.vel_enu_mps = [30.0, -20.0, 5.0];
    });
    let models = models_with(
        &s,
        ImuConfig::default(),
        GnssConfig {
            latency_s: 0.0,
            pos_noise: 0.0,
            vel_noise: 0.0,
            ..GnssConfig::default()
        },
    );
    let mut sim = Simulation::with_models(vehicle(), s, models).unwrap();
    let r = sim.run(&mut EchoFsw::default());
    let rows = &r.telemetry.rows;
    // Riga 0: nessuna IMU ancora consegnata (latenza 2 ms), GNSS e stima si'.
    assert!(!rows[0].imu_valid && rows[0].gnss_valid && rows[0].est_valid);
    assert!(rows[1].imu_valid && rows[1].radar_valid);
    let mut checked = 0;
    for row in rows {
        assert_eq!(row.est_t, row.gnss_t);
        if (row.t - row.gnss_t).abs() < 1e-12 {
            // Fix preso in questo tick: stima = verita'.
            let dp = Vector3::new(
                row.est_pos_e - row.pos_e,
                row.est_pos_n - row.pos_n,
                row.est_pos_u - row.pos_u,
            );
            let dv = Vector3::new(
                row.est_vel_e - row.vel_e,
                row.est_vel_n - row.vel_n,
                row.est_vel_u - row.vel_u,
            );
            assert!(
                dp.norm() < 1e-6 && dv.norm() < 1e-9,
                "t {}: {dp} {dv}",
                row.t
            );
            checked += 1;
        }
        // Assetto identita' (corpo = ECEF): +x corpo in ENU = colonna x di R^T.
        let q = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
            row.est_q_w,
            row.est_q_x,
            row.est_q_y,
            row.est_q_z,
        ));
        let b = sim_models::env::earth::enu_basis(28.5_f64.to_radians(), (-80.6_f64).to_radians());
        let expected = b.transpose() * Vector3::x();
        assert!((q * Vector3::x() - expected).norm() < 1e-12);
        // IMU registrata: forza specifica nulla in caduta nel vuoto (+ bias e
        // rumore piccoli), giroscopio ~ 0.
        if row.imu_valid {
            assert!(row.imu_t <= row.t && row.t - row.imu_t <= 0.012 + 1e-12);
            assert!(Vector3::new(row.imu_ax, row.imu_ay, row.imu_az).norm() < 0.2);
            assert!(Vector3::new(row.imu_gx, row.imu_gy, row.imu_gz).norm() < 1e-2);
        }
        if row.radar_valid {
            assert!((row.radar_range - row.altitude).abs() < 100.0);
        }
    }
    assert_eq!(checked, 20);
}

#[test]
fn throttle_response_follows_ignition_delay_and_first_order_lag() {
    // booster.toml: ignition_delay 0.2 s, throttle_tau 0.1 s, accensione a
    // min_throttle 0.4. L'accensione avviene all'aggiornamento del tick 199
    // (0.2 s di comando), poi level(k) = 1 - 0.6 exp(-(k - 199) dt / tau).
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: 1.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
    });
    let r = run(
        scenario(|s| {
            s.duration_s = 1.0;
            s.initial.prop_mass_kg = 5000.0;
        }),
        &mut fsw,
    );
    // L'ultima riga (t = duration_s, Timeout) registra gli attuatori dopo
    // l'ultimo aggiornamento, quello del tick 999.
    for row in &r.telemetry.rows {
        assert_eq!(row.throttle, 1.0);
        let k = (row.t * 1000.0).round().min(999.0);
        if k < 199.0 {
            assert_eq!((row.throttle_act, row.thrust), (0.0, 0.0), "t {}", row.t);
        } else {
            let exact = 1.0 - 0.6 * (-(k - 199.0) * 1e-3 / 0.1).exp();
            assert!(
                (row.throttle_act - exact).abs() < 1e-9,
                "t {}: {} vs {exact}",
                row.t,
                row.throttle_act
            );
            // Nel vuoto spinta = manetta * spinta nel vuoto.
            assert!((row.thrust - row.throttle_act * 914e3).abs() < 1e-6 * 914e3);
        }
    }
}

// ---- Task 2 (Piano 2): canale di debug, stato finale, velocita' angolare ----

/// FSW con canale di debug fisso.
struct DebugFsw;

impl FlightComputer for DebugFsw {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        FswStatus::default()
    }
    fn debug(&self) -> msgs::FswDebug {
        msgs::FswDebug {
            h_stop_m: 123.0,
            nav_rejects: 7,
            att_sigma_rad: 0.01,
            ..Default::default()
        }
    }
}

/// FSW che dichiara Abort dal primo passo con t >= 1.0 s.
struct AbortAtFsw {
    aborted: bool,
}

impl FlightComputer for AbortAtFsw {
    fn step(&mut self, t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        self.aborted = t.as_secs_f64() >= 1.0;
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        if self.aborted {
            FswStatus {
                mode: FswMode::Abort,
                fault_code: 0x0080,
            }
        } else {
            FswStatus::default()
        }
    }
}

#[test]
fn debug_columns_nan_without_debug() {
    let r = run(scenario(|_| {}), &mut NullFsw);
    assert!(!r.telemetry.rows.is_empty());
    for row in &r.telemetry.rows {
        assert!(row.dbg_h_stop.is_nan() && row.dbg_pos_sigma.is_nan());
        assert_eq!(row.dbg_nav_rejects, 0);
    }
}

#[test]
fn debug_columns_record_fsw_debug() {
    let r = run(scenario(|_| {}), &mut DebugFsw);
    for row in &r.telemetry.rows[1..] {
        assert_eq!(row.dbg_h_stop, 123.0);
        assert_eq!(row.dbg_nav_rejects, 7);
        assert_eq!(
            row.dbg_att_sigma_deg.to_bits(),
            0.01f64.to_degrees().to_bits()
        );
        assert!(row.dbg_k_cal.is_nan());
    }
}

#[test]
fn final_status_and_first_abort() {
    let r = run(scenario(|_| {}), &mut AbortAtFsw { aborted: false });
    assert_eq!(r.first_abort_t, Some(1.0));
    assert_eq!(
        r.final_status,
        FswStatus {
            mode: FswMode::Abort,
            fault_code: 0x0080
        }
    );
}

#[test]
fn no_abort_reports_none() {
    let r = run(scenario(|_| {}), &mut NullFsw);
    assert_eq!(r.first_abort_t, None);
    assert_eq!(r.final_status, FswStatus::default());
}

#[test]
fn touchdown_reports_body_rate() {
    let r = run(
        scenario(|s| s.initial.omega_b = [0.0, 0.02, 0.0]),
        &mut NullFsw,
    );
    let td = r.touchdown.expect("contatto");
    assert!((td.omega_b.y - 0.02).abs() < 1e-9, "{}", td.omega_b.y);
}

#[test]
fn vertical_descent_touches_down_when_base_reaches_ground() {
    // Nose-up drop in vacuum: the nozzle exit (body x = 0, landing-gear
    // contact point) is cg_x below the CG. Contact happens when the base
    // reaches altitude 0, i.e. with the CG still cg_x above the ground.
    let mass = vehicle().mass_model();
    for prop in [0.0, 4720.0] {
        let r = run(scenario(|s| s.initial.prop_mass_kg = prop), &mut NullFsw);
        assert_eq!(r.end, EndReason::GroundContact);
        let td = r.touchdown.unwrap();
        let cg_x = mass.properties(td.prop_mass).cg_x;
        assert!(cg_x > 10.0, "{cg_x}");
        assert!(td.alt.abs() < 1e-6, "base altitude at contact {}", td.alt);
        assert!(
            (td.cg_alt - cg_x).abs() < 1e-4,
            "CG altitude at contact {} vs cg_x {cg_x}",
            td.cg_alt
        );
        // Telemetry: `altitude` stays the CG altitude, `base_altitude` is
        // the nozzle exit, cg_x lower for a vertical vehicle.
        let last = r.telemetry.rows.last().unwrap();
        assert!((last.altitude - cg_x).abs() < 1e-4, "{}", last.altitude);
        assert!(last.base_altitude.abs() < 1e-6, "{}", last.base_altitude);
        for row in &r.telemetry.rows {
            let d = row.altitude - row.base_altitude;
            let want = mass.properties(row.prop_mass).cg_x;
            assert!((d - want).abs() < 1e-4, "t = {}: {d} vs {want}", row.t);
        }
    }
}

#[test]
fn tilted_vehicle_touches_down_on_nozzle_exit() {
    // Tilted 20 degrees in vacuum, no rotation: the base is cg_x·cos(tilt)
    // below the CG and the horizontal offset is the base point's.
    let tilt = 20.0_f64;
    let r = run(
        scenario(|s| {
            s.initial.tilt_deg = tilt;
            s.initial.tilt_azimuth_deg = 90.0;
        }),
        &mut NullFsw,
    );
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    assert!((td.tilt_deg - tilt).abs() < 0.1, "{}", td.tilt_deg);
    assert!(td.alt.abs() < 1e-6, "{}", td.alt);
    let want = cg_x * td.tilt_deg.to_radians().cos();
    assert!((td.cg_alt - want).abs() < 1e-3, "{} vs {want}", td.cg_alt);
    // The nose leans towards the azimuth (east) and the base the other way:
    // along the azimuth the base point is cg_x·sin(tilt) behind the CG.
    // The CG offset comes from the touchdown telemetry row; the base offset
    // `horiz_offset_m` is a distance, so its along-azimuth component is
    // recovered from the cross-azimuth one, shared with the CG (the base is
    // displaced along the azimuth only).
    let base_shift = cg_x * td.tilt_deg.to_radians().sin();
    let last = r.telemetry.rows.last().unwrap();
    assert_eq!(last.t, td.t);
    // Unit vectors (E, N) along the azimuth and across it.
    let (s, c) = 90f64.to_radians().sin_cos();
    let cg_along = last.pos_e * s + last.pos_n * c;
    let cg_across = last.pos_e * c - last.pos_n * s;
    assert!(
        last.pos_e.hypot(last.pos_n) < 5.0,
        "CG offset ({}, {})",
        last.pos_e,
        last.pos_n
    );
    let base_across = cg_across;
    let base_along = -(td.horiz_offset_m.powi(2) - base_across.powi(2)).sqrt();
    let shift = cg_along - base_along;
    assert!(
        (shift - base_shift).abs() < 0.2,
        "base {shift} m behind the CG along the azimuth, want {base_shift} m"
    );
}

#[test]
fn start_with_base_below_ground_is_immediate_contact() {
    // CG 5 m above the ground but nozzle exit 10 m below it: contact at t = 0
    // with the initial state, never flight through the ground.
    let r = run(
        scenario(|s| {
            s.initial.alt_m = 5.0;
            s.duration_s = 5.0;
        }),
        &mut NullFsw,
    );
    assert_eq!(r.end, EndReason::GroundContact);
    let td = r.touchdown.unwrap();
    assert_eq!(td.t, 0.0);
    assert!((td.cg_alt - 5.0).abs() < 1e-6, "{}", td.cg_alt);
    assert!(td.alt < 0.0, "{}", td.alt);
    assert_eq!(r.telemetry.rows.len(), 1);
}

#[test]
fn radar_measures_base_altitude() {
    // Radar at the base: over a vertical drop the measured range follows the
    // base altitude, cg_x below the CG altitude, within the noise.
    let mut fsw = RecordingFsw::default();
    let r = run(scenario(|_| {}), &mut fsw);
    let rows = &r.telemetry.rows;
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    let (mut n, mut sum_base, mut sum_cg) = (0, 0.0, 0.0);
    for (_, f) in &fsw.frames {
        let Some(a) = f.radar else { continue };
        let t = a.t.as_secs_f64();
        let row = rows
            .iter()
            .find(|row| (row.t - t).abs() < 1e-9)
            .expect("telemetry row at the radar instant");
        let sigma = 0.5 + 0.005 * row.base_altitude;
        assert!(
            (a.range_m - row.base_altitude).abs() < 5.0 * sigma,
            "t = {t}: range {} base {}",
            a.range_m,
            row.base_altitude
        );
        sum_base += a.range_m - row.base_altitude;
        sum_cg += a.range_m - row.altitude;
        n += 1;
    }
    assert!(n > 100, "{n} radar samples");
    let (m_base, m_cg) = (sum_base / n as f64, sum_cg / n as f64);
    assert!(m_base.abs() < 1.0, "mean range - base altitude {m_base}");
    assert!((m_cg + cg_x).abs() < 1.0, "mean range - CG altitude {m_cg}");
}
