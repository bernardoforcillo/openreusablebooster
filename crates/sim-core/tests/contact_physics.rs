//! Contact physics validation: leg failure speed, peak leg load, tip-over,
//! friction slide, structural impacts, starting on the legs, engine left on,
//! determinism and the friction damping of the roll mode.
//!
//! Common setup: vacuum, no wind, `duration_s = 30.0`. The 25 t reference
//! landing mass is the dry 22 200 kg plus 2 800 kg of propellant.

use msgs::{CommandFrame, GearCommand};
use nalgebra::{UnitQuaternion, Vector3};
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, Simulation};
use sim_core::telemetry::TelemetryRow;
use sim_models::env::earth::OMEGA_EARTH;
use sim_models::vehicle::{LEGS, VehicleConfig};
use std::path::Path;

mod common;
use common::{BASE, ConstFsw, GearDownFsw, NullFsw, on_legs};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

/// Propellant left for the 25 t reference landing mass, kg.
const PROP_25T: f64 = 2800.0;
/// Gravity used in the energy and static-stroke bookkeeping, m/s^2.
const G: f64 = 9.80;
/// Leg stiffness of `booster.toml`, N/m.
const K: f64 = 6.0e5;
/// Ground-relative roll rate below which the roll counts as stopped, rad/s.
const ROLL_STOPPED: f64 = 1e-5;

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(Path::new(VEHICLE)).unwrap()
}

fn mass(prop_kg: f64) -> f64 {
    vehicle().mass_model().properties(prop_kg).mass
}

/// Lowest-foot altitude of a vehicle standing at its static stroke, m.
fn static_foot_alt(prop_kg: f64) -> f64 {
    -mass(prop_kg) * G / (4.0 * K)
}

/// Applies the common setup (vacuum, no wind, 30 s).
fn common_setup(mut s: Scenario) -> Scenario {
    s.env.atmosphere = false;
    s.env.wind_enu_mps = [0.0; 3];
    s.duration_s = 30.0;
    s
}

fn legs(prop_kg: f64, foot_alt_m: f64, tilt: f64, az: f64, vel: [f64; 3]) -> Scenario {
    common_setup(on_legs(&vehicle(), prop_kg, foot_alt_m, tilt, az, vel))
}

fn base(f: impl FnOnce(&mut Scenario)) -> Scenario {
    let mut s = common_setup(BASE.parse().unwrap());
    f(&mut s);
    s
}

fn run_gear_down(s: Scenario) -> RunResult {
    Simulation::new(vehicle(), s).unwrap().run(&mut GearDownFsw)
}

fn vertical_touchdown(v_down: f64) -> RunResult {
    run_gear_down(legs(PROP_25T, 0.001, 0.0, 0.0, [0.0, 0.0, -v_down]))
}

fn row_bits(r: &TelemetryRow) -> Vec<u64> {
    r.values().iter().map(|x| x.to_bits()).collect()
}

/// All columns finite, except the debug channel (NaN if absent).
fn finite_except_debug(r: &TelemetryRow) -> bool {
    TelemetryRow::COLUMNS
        .iter()
        .zip(r.values())
        .all(|(n, x)| n.starts_with("dbg_") || x.is_finite())
}

fn leg_strokes(r: &TelemetryRow) -> [f64; LEGS] {
    [
        r.leg_stroke_m_1,
        r.leg_stroke_m_2,
        r.leg_stroke_m_3,
        r.leg_stroke_m_4,
    ]
}

fn any_leg_failed(r: &TelemetryRow) -> bool {
    r.leg_failed_1 || r.leg_failed_2 || r.leg_failed_3 || r.leg_failed_4
}

fn why(r: &RunResult) -> String {
    format!(
        "end {:?}, end_state {:?}, touchdown {:?}",
        r.end, r.end_state, r.touchdown
    )
}

/// Ground-relative roll rate of a row, rad/s: the inertial `omega_x` minus
/// the Earth rate projected on the body +x axis. The row quaternion rotates
/// body to pad ENU, where the Earth rate is `OMEGA_E (0, cos lat, sin lat)`.
fn roll_rel(r: &TelemetryRow, pad_lat_deg: f64) -> f64 {
    let q = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(r.q_w, r.q_x, r.q_y, r.q_z));
    let x_enu = q.transform_vector(&Vector3::x());
    let lat = pad_lat_deg.to_radians();
    let earth_enu = Vector3::new(0.0, lat.cos(), lat.sin()) * OMEGA_EARTH;
    r.omega_x - earth_enu.dot(&x_enu)
}

#[test]
fn reference_landing_mass_is_25_t() {
    assert_eq!(mass(PROP_25T), 25_000.0);
}

#[test]
fn vertical_touchdown_at_2_mps_settles() {
    let r = vertical_touchdown(2.0);
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    assert_eq!(r.end_state.failed_legs, 0, "{}", why(&r));
    assert!(r.end_state.tilt_deg < 0.1, "{}", why(&r));
}

#[test]
fn vertical_touchdown_at_5_mps_survives() {
    let r = vertical_touchdown(5.0);
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    assert_eq!(r.end_state.failed_legs, 0, "{}", why(&r));
    assert!(r.end_state.peak_leg_load_n < 3.4e5, "{}", why(&r));
}

#[test]
fn vertical_touchdown_at_6_5_mps_breaks_a_leg() {
    let r = vertical_touchdown(6.5);
    assert_eq!(r.end, EndReason::LegFailure, "{}", why(&r));
    assert_ne!(r.end_state.failed_legs, 0, "{}", why(&r));
    assert!(any_leg_failed(r.telemetry.rows.last().unwrap()));
}

#[test]
fn peak_leg_load_matches_the_one_dof_derivation() {
    // Plan, "Derived physical parameters": 1-DOF integration of the same
    // force law, 25 t, 4.0 m/s, engine off: 2.51e5 N per leg.
    let r = vertical_touchdown(4.0);
    let peak = r.end_state.peak_leg_load_n;
    let expected = 2.507e5;
    assert!(
        ((peak - expected) / expected).abs() < 0.03,
        "peak {peak} vs {expected}; {}",
        why(&r)
    );
}

#[test]
fn tilt_beyond_the_edge_limit_tips_over() {
    // Azimuth 90 deg tilts the nose towards body +y, an edge between the legs
    // at 45 and 315 deg: static limit atan(6.364 / 15.5) = 22.3 deg < 26 deg
    // (towards a leg it would be 30.1 deg > 26 deg).
    let r = run_gear_down(legs(0.0, 0.01, 26.0, 90.0, [0.0; 3]));
    assert_eq!(r.end, EndReason::TippedOver, "{}", why(&r));
}

#[test]
fn moderate_tilt_rocks_back_and_settles() {
    let r = run_gear_down(legs(0.0, 0.01, 8.0, 90.0, [0.0; 3]));
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    assert!(r.end_state.tilt_deg < 1.0, "{}", why(&r));
    assert_eq!(r.end_state.failed_legs, 0, "{}", why(&r));
}

fn slide_run() -> RunResult {
    run_gear_down(legs(0.0, static_foot_alt(0.0), 0.0, 0.0, [1.0, 0.0, 0.0]))
}

#[test]
fn lateral_slide_is_stopped_by_friction_and_energy_decreases() {
    let r = slide_run();
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    let mp = vehicle().mass_model().properties(0.0);
    let (m, i) = (mp.mass, mp.inertia_b);
    let energy = |row: &TelemetryRow| {
        let v2 = row.vel_e.powi(2) + row.vel_n.powi(2) + row.vel_u.powi(2);
        let rot = 0.5
            * (i[(0, 0)] * row.omega_x.powi(2)
                + i[(1, 1)] * row.omega_y.powi(2)
                + i[(2, 2)] * row.omega_z.powi(2));
        let spring: f64 = leg_strokes(row).iter().map(|s| 0.5 * K * s * s).sum();
        0.5 * m * v2 + rot + m * G * row.altitude + spring
    };
    let rows = &r.telemetry.rows;
    let e: Vec<f64> = rows.iter().map(energy).collect();
    for (k, w) in e.windows(2).enumerate() {
        assert!(
            w[1] <= w[0] + 5.0,
            "energy rises at t = {}: {} -> {}",
            rows[k + 1].t,
            w[0],
            w[1]
        );
    }
    let (e0, el) = (e[0], *e.last().unwrap());
    assert!(
        el <= e0 - 0.9 * 0.5 * m * 1.0_f64.powi(2),
        "E0 {e0}, E_last {el}"
    );
    let (first, last) = (&rows[0], rows.last().unwrap());
    let travel = (last.pos_e - first.pos_e).hypot(last.pos_n - first.pos_n);
    assert!(travel < 0.5, "travel {travel} m");
}

#[test]
fn body_probe_hit_is_structural_impact() {
    // Gear stowed, lying almost flat 5 m up: the lowest body point is ~1.9 m
    // above the ground and hits at ~6 m/s.
    let s = base(|s| {
        s.initial.tilt_deg = 85.0;
        s.initial.alt_m = 5.0;
    });
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut NullFsw);
    assert_eq!(r.end, EndReason::StructuralImpact, "{}", why(&r));
    let td = r.touchdown.expect("touchdown");
    assert!(td.t > 0.0, "{td:?}");
}

#[test]
fn unlocked_leg_touching_is_structural_impact() {
    let s = legs(0.0, 0.3, 0.0, 0.0, [0.0, 0.0, -1.0]);
    let mut sim = Simulation::new(vehicle(), s).unwrap();
    sim.set_gear_lock_failure(true);
    let r = sim.run(&mut GearDownFsw);
    assert_eq!(r.end, EndReason::StructuralImpact, "{}", why(&r));
    assert!(r.telemetry.rows.iter().all(|row| !row.gear_locked));
    let td = r.touchdown.expect("touchdown");
    assert!(td.t > 0.0, "{td:?}");
}

#[test]
fn half_deployed_gear_contact_is_structural_impact() {
    let cg_x = vehicle().mass_model().properties(0.0).cg_x;
    let s = base(|s| {
        s.initial.gear_pos = 0.5;
        s.initial.alt_m = cg_x + 1.0;
        s.initial.vel_enu_mps = [0.0, 0.0, -3.0];
    });
    // NullFsw commands Stow: the legs are moving at contact.
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut NullFsw);
    assert_eq!(r.end, EndReason::StructuralImpact, "{}", why(&r));
    assert!(r.telemetry.rows.iter().all(finite_except_debug));
    assert!(r.telemetry.rows.iter().all(|row| !row.gear_locked));
}

#[test]
fn start_standing_on_legs_settles() {
    let r = run_gear_down(legs(0.0, -0.05, 0.0, 0.0, [0.0; 3]));
    assert!(
        !(r.end == EndReason::StructuralImpact && r.end_state.t == 0.0),
        "{}",
        why(&r)
    );
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    assert_eq!(r.end_state.failed_legs, 0, "{}", why(&r));
}

#[test]
fn engine_on_never_settles() {
    let s = legs(PROP_25T, 0.0, 0.0, 0.0, [0.0; 3]);
    let mut fsw = ConstFsw(CommandFrame {
        engine_on: true,
        throttle: 0.4,
        gear: GearCommand::Deploy,
        ..CommandFrame::SAFE
    });
    let r = Simulation::new(vehicle(), s).unwrap().run(&mut fsw);
    assert!(
        matches!(r.end, EndReason::SettleTimeout | EndReason::Timeout),
        "{}",
        why(&r)
    );
}

#[test]
fn contact_physics_is_deterministic() {
    let (a, b) = (slide_run(), slide_run());
    assert_eq!(a.telemetry.rows.len(), b.telemetry.rows.len());
    for (x, y) in a.telemetry.rows.iter().zip(&b.telemetry.rows) {
        assert_eq!(row_bits(x), row_bits(y));
    }
    assert_eq!(a.end, b.end);
    assert_eq!(a.end_state, b.end_state);
    assert_eq!(a.touchdown, b.touchdown);
}

/// Standing on the legs at the static stroke with an inertial roll rate
/// `omega_x`, one telemetry row per tick.
fn standing_roll(prop_kg: f64, omega_x: f64) -> (RunResult, f64) {
    let mut s = legs(prop_kg, static_foot_alt(prop_kg), 0.0, 0.0, [0.0; 3]);
    s.rates.telemetry_hz = 1000;
    s.initial.omega_b = [omega_x, 0.0, 0.0];
    let lat = s.pad_lat_deg;
    (run_gear_down(s), lat)
}

fn assert_roll_damped(prop_kg: f64) {
    let (r, lat) = standing_roll(prop_kg, 0.01);
    let ctx = format!("prop {prop_kg}: {}", why(&r));
    assert_eq!(r.end, EndReason::Settled, "{ctx}");
    // The total ground-relative body rate at the end is not a roll rate: the
    // effective gravity on the sphere (J2 + centrifugal, ~0.03 m/s^2 towards
    // the equator at latitude 28.5 deg, zero at the equator and at the pole)
    // makes the vehicle released upright rock south into a ~0.01 deg lean.
    // That rocking mode (about body y, damped only by the normal dampers) still
    // carries ~2.9e-5 rad/s (1.65e-3 deg/s) when the 1 s settle hold completes
    // at t = 1.0 s; at latitude 0 or 90 deg the same run ends at < 1e-7 deg/s.
    // So the 1e-3 deg/s bound applies to the roll axis (last row below), and
    // the total rate is bounded at 1e-2 deg/s, still 7x below the spurious
    // un-sub-stepped spin (1.26e-3 rad/s = 0.072 deg/s).
    assert!(r.end_state.rate_deg_s < 1e-2, "{ctx}");
    let w: Vec<f64> = r
        .telemetry
        .rows
        .iter()
        .map(|row| roll_rel(row, lat).abs())
        .collect();
    let stop = w
        .iter()
        .position(|&x| x < ROLL_STOPPED)
        .unwrap_or_else(|| panic!("roll never stops; {ctx}"));
    let rows = &r.telemetry.rows;
    assert!(
        rows[stop].t <= 2.0,
        "roll stops at t = {}; {ctx}",
        rows[stop].t
    );
    for k in 0..stop {
        assert!(
            w[k + 1] <= w[k],
            "|w_rel| rises at t = {}: {} -> {}; {ctx}",
            rows[k + 1].t,
            w[k],
            w[k + 1]
        );
    }
    let last_roll_deg_s = w.last().unwrap().to_degrees();
    assert!(
        last_roll_deg_s < 1e-3,
        "final roll {last_roll_deg_s} deg/s; {ctx}"
    );
    for (row, x) in rows.iter().zip(&w).skip(stop) {
        assert!(
            *x < ROLL_STOPPED,
            "|w_rel| = {x} at t = {} after the stop; {ctx}",
            row.t
        );
    }
}

#[test]
fn friction_damps_roll_without_spurious_spin() {
    assert_roll_damped(0.0);
    assert_roll_damped(PROP_25T);
    // Inertial rest: only the Earth roll at latitude 28.5 deg (~3.5e-5 rad/s
    // relative to the ground).
    let (r, lat) = standing_roll(0.0, 0.0);
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    let w0 = roll_rel(&r.telemetry.rows[0], lat).abs();
    assert!(w0 > 3.0e-5, "initial ground-relative roll {w0}");
    for row in r.telemetry.rows.iter().filter(|row| row.t >= 0.1) {
        let w = roll_rel(row, lat).abs();
        assert!(w < ROLL_STOPPED, "|w_rel| = {w} at t = {}", row.t);
    }
}

#[test]
fn roll_after_hard_touchdown_is_damped() {
    let mut s = legs(PROP_25T, 0.001, 0.0, 0.0, [0.0, 0.0, -4.0]);
    s.rates.telemetry_hz = 1000;
    s.initial.omega_b = [0.01, 0.0, 0.0];
    let lat = s.pad_lat_deg;
    let r = run_gear_down(s);
    assert_eq!(r.end, EndReason::Settled, "{}", why(&r));
    let t_end = r.telemetry.rows.last().unwrap().t;
    for row in r.telemetry.rows.iter().filter(|row| row.t >= t_end - 0.5) {
        let w = roll_rel(row, lat).abs();
        assert!(w < ROLL_STOPPED, "|w_rel| = {w} at t = {}", row.t);
    }
}
