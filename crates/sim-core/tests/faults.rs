//! Fault injection and initial offset (Plan 2, Task 3).

use msgs::{CommandFrame, FlightComputer, GearCommand, SensorFrame};
use sim_core::scenario::Scenario;
use sim_core::sim::{RunResult, Simulation};
use sim_core::telemetry::TelemetryRow;
use sim_models::env::earth::geodetic_to_ecef;
use sim_models::vehicle::VehicleConfig;
use std::path::Path;

mod common;
use common::{BASE, ConstFsw, RecordingFsw};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(Path::new(VEHICLE)).unwrap()
}

/// `BASE` with `extra` appended at the end (the `[[faults]]` sections) and `duration_s`.
fn scenario(duration_s: f64, extra: &str) -> Scenario {
    let text = BASE.replace("duration_s = 60.0", &format!("duration_s = {duration_s:?}"));
    format!("{text}\n{extra}\n").parse().unwrap()
}

fn run(s: Scenario, fsw: &mut dyn FlightComputer) -> RunResult {
    Simulation::new(vehicle(), s).unwrap().run(fsw)
}

fn bits(r: &TelemetryRow) -> Vec<u64> {
    r.values().iter().map(|x| x.to_bits()).collect()
}

fn full_thrust() -> ConstFsw {
    ConstFsw(CommandFrame {
        engine_on: true,
        throttle: 1.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
        gear: GearCommand::Stow,
        ..CommandFrame::SAFE
    })
}

fn sd(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0)).sqrt()
}

#[test]
fn fault_free_prefix_is_bit_identical() {
    let faulty = r#"
[[faults]]
kind = "sensor_noise"
sensor = "imu"
onset_s = 5.0
factor = 10.0
"#;
    let (mut fa, mut fb) = (RecordingFsw::default(), RecordingFsw::default());
    let a = run(scenario(8.0, ""), &mut fa);
    let b = run(scenario(8.0, faulty), &mut fb);
    let pre = |r: &RunResult| -> Vec<Vec<u64>> {
        r.telemetry
            .rows
            .iter()
            .filter(|x| x.t < 5.0)
            .map(bits)
            .collect()
    };
    let (pa, pb) = (pre(&a), pre(&b));
    assert!(pa.len() >= 499, "{}", pa.len());
    assert_eq!(pa, pb);
    // After the onset the rows really differ.
    assert_ne!(
        a.telemetry.rows.iter().map(bits).collect::<Vec<_>>(),
        b.telemetry.rows.iter().map(bits).collect::<Vec<_>>()
    );
}

#[test]
fn stuck_gnss_freezes_values_keeps_time() {
    let mut fsw = RecordingFsw::default();
    let extra = "[[faults]]\nkind = \"sensor_stuck\"\nsensor = \"gnss\"\nonset_s = 2.0\n";
    run(scenario(6.0, extra), &mut fsw);
    let fixes: Vec<_> = fsw
        .frames
        .iter()
        .filter_map(|(_, f): &(u64, SensorFrame)| f.gnss)
        .collect();
    let last_pre = fixes
        .iter()
        .rev()
        .find(|g| g.t.as_secs_f64() < 2.0)
        .unwrap();
    let post: Vec<_> = fixes.iter().filter(|g| g.t.as_secs_f64() >= 2.0).collect();
    assert!(post.len() >= 35, "{}", post.len());
    for g in &post {
        assert_eq!(g.pos_ecef, last_pre.pos_ecef);
        assert_eq!(g.vel_ecef, last_pre.vel_ecef);
    }
    assert!(fixes.windows(2).all(|w| w[1].t > w[0].t));
}

#[test]
fn noisy_imu_scales_sigma() {
    let mut fsw = RecordingFsw::default();
    let extra =
        "[[faults]]\nkind = \"sensor_noise\"\nsensor = \"imu\"\nonset_s = 2.0\nfactor = 10.0\n";
    run(scenario(8.0, extra), &mut fsw);
    let samples: Vec<(f64, f64)> = fsw
        .frames
        .iter()
        .filter_map(|(_, f)| f.imu)
        .map(|i| (i.t.as_secs_f64(), i.accel_b[0]))
        .collect();
    let window = |lo: f64, hi: f64| -> Vec<f64> {
        samples
            .iter()
            .filter(|(t, _)| *t >= lo && *t < hi)
            .map(|(_, a)| *a)
            .collect()
    };
    let (pre, post) = (sd(&window(0.1, 1.9)), sd(&window(2.5, 7.5)));
    assert!((0.09..=0.11).contains(&post), "post {post}");
    assert!((0.008..=0.012).contains(&pre), "pre {pre}");
}

fn row_at(r: &RunResult, t: f64) -> &TelemetryRow {
    r.telemetry
        .rows
        .iter()
        .find(|x| (x.t - t).abs() < 1e-9)
        .unwrap_or_else(|| panic!("no row at t = {t}"))
}

#[test]
fn thrust_loss_scales_thrust_and_mdot() {
    let text = BASE.replace("prop_mass_kg = 0.0", "prop_mass_kg = 3000.0");
    let extra = "[[faults]]\nkind = \"thrust_loss\"\nonset_s = 3.0\nfactor = 0.7\n";
    let s: Scenario = format!("{text}\n{extra}")
        .replace("duration_s = 60.0", "duration_s = 6.0")
        .parse()
        .unwrap();
    let r = run(s, &mut full_thrust());
    let ratio = row_at(&r, 3.5).thrust / row_at(&r, 2.9).thrust;
    assert!((ratio - 0.7).abs() < 1e-10, "{ratio}");
    let burn = |a: f64, b: f64| row_at(&r, a).prop_mass - row_at(&r, b).prop_mass;
    let mdot_ratio = burn(3.4, 3.5) / burn(2.8, 2.9);
    assert!((mdot_ratio - 0.7).abs() < 1e-9, "{mdot_ratio}");
}

#[test]
fn fault_active_and_onset_reported() {
    let text = BASE.replace("prop_mass_kg = 0.0", "prop_mass_kg = 3000.0");
    let extra = "[[faults]]\nkind = \"thrust_loss\"\nonset_s = 3.0\nfactor = 0.7\n";
    let s: Scenario = format!("{text}\n{extra}")
        .replace("duration_s = 60.0", "duration_s = 6.0")
        .parse()
        .unwrap();
    let r = run(s, &mut full_thrust());
    assert!(r.telemetry.rows.iter().any(|x| x.t < 3.0));
    for x in &r.telemetry.rows {
        assert_eq!(
            x.fault_active,
            if x.t >= 3.0 { 8 } else { 0 },
            "t = {}",
            x.t
        );
    }
    assert_eq!(r.fault_onset_t, Some(3.0));
    let r = run(scenario(6.0, ""), &mut full_thrust());
    assert_eq!(r.fault_onset_t, None);
    assert!(r.telemetry.rows.iter().all(|x| x.fault_active == 0));
    // Onset beyond the end of the run (contact first): not reported.
    let extra = "[[faults]]\nkind = \"thrust_loss\"\nonset_s = 55.0\nfactor = 0.7\n";
    let r = run(scenario(60.0, extra), &mut common::NullFsw);
    assert!(r.touchdown.is_some());
    assert_eq!(r.fault_onset_t, None);
}

#[test]
fn offset_moves_start() {
    let with = |off: &str| -> Scenario {
        BASE.replace(
            "prop_mass_kg = 0.0",
            &format!("prop_mass_kg = 0.0\noffset_en_m = {off}"),
        )
        .parse()
        .unwrap()
    };
    let r = run(with("[300.0, -200.0]"), &mut common::NullFsw);
    let r0 = &r.telemetry.rows[0];
    assert!((r0.pos_e - 300.0).abs() < 0.5, "{}", r0.pos_e);
    assert!((r0.pos_n + 200.0).abs() < 0.5, "{}", r0.pos_n);
    assert!((r0.altitude - 1000.0).abs() < 1e-6, "{}", r0.altitude);
    let s = with("[0.0, 0.0]");
    let (lat, lon) = (s.pad_lat_deg.to_radians(), s.pad_lon_deg.to_radians());
    let sim = Simulation::new(vehicle(), s).unwrap();
    assert_eq!(
        sim.initial_state().pos_i,
        geodetic_to_ecef(lat, lon, 1000.0)
    );
}
