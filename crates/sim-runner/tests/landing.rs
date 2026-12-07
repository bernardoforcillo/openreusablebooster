//! Closed-loop landing with the complete flight software (Plan 2, Task 9).

use fsw::GncFsw;
use fsw::config::LateralLaw;
use msgs::TimeNs;
use msgs::{CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, NavEstimate, SensorFrame};
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::outcome::{Tolerances, first_contact_within};
use sim_runner::wiring::fsw_config;
use std::path::{Path, PathBuf};
use telemetry::{Telemetry, TelemetryRow};

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn setup(scenario: &str) -> (VehicleConfig, Simulation) {
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let s = Scenario::load(&repo(scenario)).unwrap();
    let sim = Simulation::new(v.clone(), s).unwrap();
    (v, sim)
}

fn run(scenario: &str, law: LateralLaw) -> RunResult {
    let (v, mut sim) = setup(scenario);
    let mut fsw = GncFsw::new(fsw_config(&v, &sim, law).unwrap());
    sim.run(&mut fsw)
}

/// Prints the touchdown metrics and the last rows of the FSW channels, to
/// diagnose a failed landing.
fn report(name: &str, r: &RunResult) -> String {
    let mut s = format!(
        "{name}: end {:?}, status {:?}, first abort {:?}\ntouchdown {:?}\nend state {:?}\n",
        r.end, r.final_status, r.first_abort_t, r.touchdown, r.end_state
    );
    let rows = &r.telemetry.rows;
    for row in rows.iter().rev().take(40).rev() {
        s += &format!(
            "t {:.2} mode {} h {:.2} vu {:.2} est_u {:.2} est_vu {:.2} thr {:.3} act {:.3} \
             h_stop {:.1} k_cal {:.3}\n",
            row.t,
            row.mode,
            row.altitude,
            row.vel_u,
            row.est_pos_u,
            row.est_vel_u,
            row.throttle,
            row.throttle_act,
            row.dbg_h_stop,
            row.dbg_k_cal
        );
    }
    s
}

fn assert_landed(name: &str, r: &RunResult) {
    let why = report(name, r);
    assert_eq!(r.end, EndReason::Settled, "{why}");
    let e = r.end_state;
    assert!(
        e.tilt_deg < 10.0 && e.failed_legs == 0 && e.foot_offset_m <= 10.0,
        "{why}"
    );
    // First-contact metrics.
    assert!(
        first_contact_within(r.touchdown.as_ref().expect("touchdown"), &Tolerances::M1),
        "{why}"
    );
    assert_eq!(r.final_status.mode, FswMode::Touchdown, "{why}");
    assert_eq!(r.final_status.fault_code, 0, "{why}");
}

#[test]
fn nominal_landing_within_tolerance() {
    let r = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    assert_landed("landing_nominal", &r);
}

/// Forwards to `GncFsw` and records the sensor frames of the first 2 s.
struct Recorder {
    inner: GncFsw,
    frames: Vec<(TimeNs, SensorFrame)>,
}

impl FlightComputer for Recorder {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        if t.as_secs_f64() < 2.0 {
            self.frames.push((t, *sensors));
        }
        self.inner.step(t, sensors)
    }

    fn status(&self) -> FswStatus {
        self.inner.status()
    }

    fn estimate(&self) -> Option<NavEstimate> {
        self.inner.estimate()
    }

    fn debug(&self) -> FswDebug {
        self.inner.debug()
    }
}

#[test]
fn landing_from_6km_without_initial_radar() {
    let (v, mut sim) = setup("scenarios/landing_6km.toml");
    let cfg = fsw_config(&v, &sim, LateralLaw::Cascade).unwrap();
    let mut rec = Recorder {
        inner: GncFsw::new(cfg),
        frames: Vec::new(),
    };
    let r = sim.run(&mut rec);
    assert!(rec.frames.len() >= 199, "{} frames", rec.frames.len());
    assert!(rec.frames.iter().any(|(_, f)| f.gnss.is_some()));
    assert!(
        rec.frames.iter().all(|(_, f)| f.radar.is_none()),
        "radar sample in the first 2 s"
    );
    assert_eq!(r.first_abort_t, None, "{}", report("landing_6km", &r));
    assert_landed("landing_6km", &r);
}

#[test]
fn landing_targets_foot_plane_height_zero() {
    // The guidance brings the foot plane (deployed landing gear, 0.5 m below
    // the nozzle exit) to the pad at the touchdown speed V_TD = 1 m/s: the
    // first contact is the lowest foot (9 m off axis), with the CG
    // (cg_x + 0.5)·cos(tilt) above the pad within the foot radius times
    // sin(tilt).
    let r = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    let why = report("landing_nominal", &r);
    assert_eq!(r.end, EndReason::Settled, "{why}");
    let td = r.touchdown.expect("touchdown state");
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let cg_x = v.mass_model().properties(td.prop_mass).cg_x;
    let foot = v.landing_gear.foot_below_nozzle_m;
    assert!(td.alt.abs() < 1e-6, "lowest foot altitude {}", td.alt);
    let (st, ct) = td.tilt_deg.to_radians().sin_cos();
    let want = (cg_x + foot) * ct;
    assert!(
        (td.cg_alt - want).abs() < 0.05 + v.landing_gear.foot_radius_m * st,
        "CG {} vs {want}
{why}",
        td.cg_alt
    );
    assert!(
        td.vel_enu.z < 0.0 && td.vel_enu.z > -2.0,
        "vertical speed {}
{why}",
        td.vel_enu.z
    );
    // The gear was locked before the contact.
    let before = r
        .telemetry
        .rows
        .iter()
        .rev()
        .find(|row| row.t < td.t)
        .expect("row before the touchdown");
    assert!(before.gear_locked && before.gear_pos == 1.0, "{why}");
}

#[test]
fn engine_is_cut_within_100_ms_of_first_contact() {
    let r = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    let why = report("landing_nominal", &r);
    let td = r.touchdown.expect("touchdown state");
    let row = r
        .telemetry
        .rows
        .iter()
        .find(|row| row.t >= td.t + 0.1)
        .expect("row 100 ms after the touchdown");
    assert_eq!(row.throttle_act, 0.0, "{why}");
    assert_eq!(row.mode, FswMode::Touchdown.code(), "{why}");
    assert_eq!(row.mode, 3);
}

#[test]
fn estimate_tracks_truth_during_landing() {
    let r = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    let rows = &r.telemetry.rows;
    let t_end = rows.last().unwrap().t;
    let mut checked = 0;
    for row in rows.iter().filter(|r| r.t >= 2.0) {
        assert!(row.est_valid, "t = {}", row.t);
        let d = [
            row.est_pos_e - row.pos_e,
            row.est_pos_n - row.pos_n,
            row.est_pos_u - row.pos_u,
        ];
        let err = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(err < 5.0, "t = {}: |pos err| = {err}", row.t);
        if row.t >= t_end - 1.0 {
            let eu = (row.est_pos_u - row.pos_u).abs();
            assert!(eu < 0.5, "t = {}: |pos_u err| = {eu}", row.t);
        }
        checked += 1;
    }
    assert!(checked > 100, "only {checked} rows");
}

#[test]
fn zem_zev_variant_runs() {
    let r = run("scenarios/landing_nominal.toml", LateralLaw::ZemZev);
    assert_eq!(r.end, EndReason::Settled, "{}", report("zem_zev", &r));
}

fn assert_bitwise_eq(a: &Telemetry, b: &Telemetry) {
    assert_eq!(a.rows.len(), b.rows.len());
    for (i, (x, y)) in a.rows.iter().zip(&b.rows).enumerate() {
        let (vx, vy) = (x.values(), y.values());
        for (c, name) in TelemetryRow::COLUMNS.iter().enumerate() {
            assert_eq!(vx[c].to_bits(), vy[c].to_bits(), "row {i}, column {name}");
        }
    }
}

#[test]
fn gnc_is_deterministic() {
    let a = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    let b = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    assert_bitwise_eq(&a.telemetry, &b.telemetry);
    assert_eq!(a.touchdown, b.touchdown);
    assert_eq!(a.final_status, b.final_status);
}

#[test]
fn thrust_ratio_stays_nominal_during_gear_deployment() {
    // The FSW drag model includes the deployed-gear drag (gear_pos from the
    // last gear report): the measured / expected thrust ratio must not drift
    // while the legs swing out.
    let r = run("scenarios/landing_nominal.toml", LateralLaw::Cascade);
    let why = report("landing_nominal", &r);
    let rows = &r.telemetry.rows;
    let t_cmd = rows
        .iter()
        .find(|row| row.gear_cmd == 1)
        .expect("gear deploy command")
        .t;
    let t_lock = rows
        .iter()
        .find(|row| row.gear_locked)
        .expect("gear locked")
        .t;
    assert!(t_lock > t_cmd, "{why}");
    let mut checked = 0;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for row in rows.iter().filter(|row| row.t >= t_cmd && row.t <= t_lock) {
        lo = lo.min(row.dbg_thrust_ratio);
        hi = hi.max(row.dbg_thrust_ratio);
        checked += 1;
    }
    assert!(checked > 10, "only {checked} rows");
    assert!(
        lo >= 0.98 && hi <= 1.02,
        "thrust ratio in [{lo:.4}, {hi:.4}] between gear command ({t_cmd:.2} s) \
         and lock ({t_lock:.2} s)\n{why}"
    );
}
