//! Ground contact in the simulation loop: legs, end reasons, telemetry.

use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, Simulation};
use sim_core::telemetry::{self, TelemetryRow};
use sim_models::vehicle::{LEGS, VehicleConfig};
use std::path::Path;

mod common;
use common::{BASE, GearDownFsw, NullFsw, on_legs};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(Path::new(VEHICLE)).unwrap()
}

fn base(f: impl FnOnce(&mut Scenario)) -> Scenario {
    let mut s: Scenario = BASE.parse().unwrap();
    f(&mut s);
    s
}

fn row_bits(r: &TelemetryRow) -> Vec<u64> {
    r.values().iter().map(|x| x.to_bits()).collect()
}

/// Dry vehicle on deployed, locked legs released at rest with the feet
/// 0.2 m above the ground, vacuum.
fn drop_scenario() -> Scenario {
    on_legs(&vehicle(), 0.0, 0.2, 0.0, 0.0, [0.0; 3])
}

fn drop_run() -> RunResult {
    Simulation::new(vehicle(), drop_scenario())
        .unwrap()
        .run(&mut GearDownFsw)
}

fn leg_loads(r: &TelemetryRow) -> [f64; LEGS] {
    [
        r.leg_load_n_1,
        r.leg_load_n_2,
        r.leg_load_n_3,
        r.leg_load_n_4,
    ]
}

fn leg_strokes(r: &TelemetryRow) -> [f64; LEGS] {
    [
        r.leg_stroke_m_1,
        r.leg_stroke_m_2,
        r.leg_stroke_m_3,
        r.leg_stroke_m_4,
    ]
}

#[test]
fn drop_from_0_2_m_settles_at_static_deflection() {
    let r = drop_run();
    assert_eq!(r.end, EndReason::Settled, "{:?}", r.end_state);
    assert_eq!(r.end_state.failed_legs, 0);
    assert!(r.end_state.tilt_deg < 0.05, "{:?}", r.end_state);
    let (m, g, k) = (22_200.0, 9.80, 6.0e5);
    let stroke = m * g / (4.0 * k);
    let load = m * g / 4.0;
    let last = r.telemetry.rows.last().unwrap();
    for s in leg_strokes(last) {
        assert!(
            ((s - stroke) / stroke).abs() < 0.05,
            "stroke {s} vs {stroke}"
        );
    }
    for n in leg_loads(last) {
        assert!(((n - load) / load).abs() < 0.05, "load {n} vs {load}");
    }
    assert_eq!(last.contact_count, 4);
    assert!(!last.leg_failed_1 && !last.leg_failed_4);
    let td = r.touchdown.expect("touchdown");
    assert!(td.alt.abs() < 1e-6, "{}", td.alt);
    // Free fall of 0.2 m: ~2 m/s at contact, after ~0.2 s.
    assert!(
        (td.vel_enu.z + (2.0 * g * 0.2_f64).sqrt()).abs() < 0.02,
        "{td:?}"
    );
    assert!((td.t - (2.0 * 0.2 / g).sqrt()).abs() < 0.01, "{td:?}");
    assert!(r.end_state.peak_leg_load_n > load, "{:?}", r.end_state);
    assert!(r.end_state.speed_mps < 0.05 && r.end_state.rate_deg_s < 0.5);
    assert!(r.end_state.foot_offset_m < 0.5, "{:?}", r.end_state);
}

#[test]
fn stowed_gear_contact_is_structural_impact_at_the_nozzle() {
    let r = Simulation::new(vehicle(), base(|_| {}))
        .unwrap()
        .run(&mut NullFsw);
    assert_eq!(r.end, EndReason::StructuralImpact);
    let td = r.touchdown.expect("touchdown");
    assert!(td.alt.abs() < 1e-6, "{}", td.alt);
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    let expected = (2.0 * 9.80 * (1000.0 - cg_x)).sqrt();
    let v = td.vel_enu.norm();
    assert!(
        ((v - expected) / expected).abs() < 5e-3,
        "{v} vs {expected}"
    );
    // The last row is the state at the end of the contact tick, not the
    // interpolated one: the nozzle is at or below the ground, the foot plane
    // 0.5 m lower.
    let last = r.telemetry.rows.last().unwrap();
    assert!(last.base_altitude <= -0.5 + 1e-6, "{}", last.base_altitude);
    assert!(last.t > td.t && last.t - td.t <= 1e-3 + 1e-12);
    assert_eq!(last.end_reason, EndReason::StructuralImpact.code());
    assert_eq!(last.end_reason, 5);
}

#[test]
fn contact_run_is_bit_identical() {
    let mut sim = Simulation::new(vehicle(), drop_scenario()).unwrap();
    let a = sim.run(&mut GearDownFsw);
    let b = sim.run(&mut GearDownFsw);
    let c = drop_run();
    for other in [&b, &c] {
        assert_eq!(a.telemetry.rows.len(), other.telemetry.rows.len());
        for (x, y) in a.telemetry.rows.iter().zip(&other.telemetry.rows) {
            assert_eq!(row_bits(x), row_bits(y));
        }
        assert_eq!(a.end, other.end);
        assert_eq!(a.end_state, other.end_state);
        assert_eq!(a.touchdown, other.touchdown);
    }
}

#[test]
fn gear_deploys_in_two_seconds_and_locks() {
    let s = base(|s| {
        s.rates.telemetry_hz = 1000;
        s.duration_s = 5.0;
    });
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut GearDownFsw);
    let rows = &r.telemetry.rows;
    // One row per tick: the row of tick k shows the actuator after k + 1
    // updates.
    let at1 = &rows[1000];
    assert_eq!(at1.t, 1.0);
    assert!((at1.gear_pos - 0.5).abs() < 2e-3, "{}", at1.gear_pos);
    assert!(!at1.gear_locked);
    let first = rows.iter().position(|r| r.gear_locked).expect("locked");
    assert_eq!(first, 1999);
    assert!(
        rows[first..]
            .iter()
            .all(|r| r.gear_locked && r.gear_pos == 1.0)
    );
    assert!(rows[..first].iter().all(|r| r.gear_pos < 1.0));
    assert!(rows.iter().all(|r| r.gear_cmd == 1));
}

#[test]
fn last_row_carries_the_end_reason() {
    let r = drop_run();
    let rows = &r.telemetry.rows;
    let (last, rest) = rows.split_last().unwrap();
    assert_eq!(last.end_reason, EndReason::Settled.code());
    assert!(rest.iter().all(|r| r.end_reason == 0));
}

#[test]
fn end_reason_codes_match_telemetry_names() {
    let all = [
        EndReason::Timeout,
        EndReason::Settled,
        EndReason::TippedOver,
        EndReason::LegFailure,
        EndReason::StructuralImpact,
        EndReason::SettleTimeout,
    ];
    let names = [
        "timeout",
        "settled",
        "tipped_over",
        "leg_failure",
        "structural_impact",
        "settle_timeout",
    ];
    for (r, n) in all.iter().zip(names) {
        assert_eq!(
            telemetry::END_REASONS[(r.code() - 1) as usize],
            (r.code(), n)
        );
    }
}

#[test]
fn imu_feels_the_ground_reaction_at_rest() {
    let r = drop_run();
    let rows = &r.telemetry.rows;
    let tail = &rows[rows.len() - 50..];
    assert!(tail.iter().all(|r| r.imu_valid && !r.engine_on));
    let mean = tail.iter().map(|r| r.imu_ax).sum::<f64>() / tail.len() as f64;
    assert!((mean - 9.80).abs() < 0.2, "{mean}");
}

#[test]
fn structural_probe_below_ground_at_start_ends_at_t0() {
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    let s = base(|s| s.initial.alt_m = cg_x - 0.1);
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut NullFsw);
    assert_eq!(r.end, EndReason::StructuralImpact);
    let td = r.touchdown.expect("touchdown");
    assert_eq!(td.t, 0.0);
    assert!((td.alt + 0.1).abs() < 1e-6, "{}", td.alt);
    assert_eq!(r.telemetry.rows.len(), 1);
    assert_eq!(r.telemetry.rows[0].end_reason, 5);
    assert_eq!(r.end_state.t, 0.0);
}

#[test]
fn timeout_during_contact_keeps_the_touchdown() {
    let mut s = drop_scenario();
    s.duration_s = 0.5;
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut GearDownFsw);
    assert_eq!(r.end, EndReason::Timeout);
    let td = r.touchdown.expect("touchdown");
    assert!(td.t < 0.5);
    let last = r.telemetry.rows.last().unwrap();
    assert_eq!(last.end_reason, 1);
    assert_eq!(last.t, 0.5);
    assert!(last.contact_count > 0);
    assert_eq!(r.end_state.t, 0.5);
}

#[test]
fn foot_altitudes_follow_the_gear_position() {
    let v = vehicle();
    let sim = Simulation::new(v.clone(), drop_scenario()).unwrap();
    let st = sim.initial_state();
    let down = sim.foot_altitudes(&st, 1.0);
    assert!(down.iter().all(|a| (a - 0.2).abs() < 1e-6), "{down:?}");
    // Stowed, the feet lie along the body, 11.5 m higher.
    let up = sim.foot_altitudes(&st, 0.0);
    let gear = v.landing_gear();
    let rise = gear.foot_body(0, 0.0).x - gear.foot_body(0, 1.0).x;
    assert!(up.iter().all(|a| (a - 0.2 - rise).abs() < 1e-3), "{up:?}");
}

#[test]
fn rows_report_the_foot_plane_and_lowest_foot() {
    let r = drop_run();
    let first = &r.telemetry.rows[0];
    // Upright: the feet are 0.5 m below the nozzle like the foot-plane
    // centre, which is on the axis (curvature: 9 m off axis is 6 um higher).
    assert!(
        (first.foot_altitude - 0.2).abs() < 1e-6,
        "{}",
        first.foot_altitude
    );
    assert!(
        (first.base_altitude - 0.2).abs() < 1e-4,
        "{}",
        first.base_altitude
    );
    assert!(first.gear_locked && first.gear_pos == 1.0);
    assert_eq!(first.contact_count, 0);
    assert_eq!(leg_loads(first), [0.0; LEGS]);
}
