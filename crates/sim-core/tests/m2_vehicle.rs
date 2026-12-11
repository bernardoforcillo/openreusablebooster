//! M2 vehicle integration in the simulation loop, part 1: initial pose,
//! extended atmosphere, dispersions, load peaks and the v6 mission columns.

use msgs::{
    CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, ImuSample, SensorFrame, TimeNs,
};
use rand_chacha::ChaCha8Rng;
use sim_core::scenario::Scenario;
use sim_core::sim::{HEAT_K_SUTTON_GRAVES, HEAT_NOSE_RADIUS_M, RunResult, SimModels, Simulation};
use sim_core::telemetry::TelemetryRow;
use sim_models::env::earth::geometric_to_geopotential;
use sim_models::env::{Atmosphere, Us76Extended, UsStd1976};
use sim_models::sensors::{SensorModel, Truth};
use sim_models::vehicle::VehicleConfig;
use std::path::Path;

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(Path::new(VEHICLE)).unwrap()
}

/// Scenario text with the `[initial]` body `initial`, the atmosphere flag,
/// the telemetry rate and extra sections appended verbatim.
fn scenario(
    initial: &str,
    atmosphere: bool,
    duration_s: f64,
    tlm_hz: u32,
    extra: &str,
) -> Scenario {
    format!(
        r#"
name = "m2_vehicle"
seed = 7
duration_s = {duration_s}
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
{initial}

[env]
atmosphere = {atmosphere}
wind_enu_mps = [0.0, 0.0, 0.0]

[rates]
physics_hz = 1000
fsw_hz = 100
telemetry_hz = {tlm_hz}

{extra}
"#
    )
    .parse()
    .unwrap()
}

/// Open-loop FSW: a fixed command and a fixed debug channel.
struct OpenLoop {
    cmd: CommandFrame,
    debug: FswDebug,
}

impl OpenLoop {
    fn coast() -> Self {
        Self {
            cmd: CommandFrame::SAFE,
            debug: FswDebug::default(),
        }
    }

    fn full_thrust() -> Self {
        Self {
            cmd: CommandFrame {
                engine_on: true,
                throttle: 1.0,
                ..CommandFrame::SAFE
            },
            debug: FswDebug::default(),
        }
    }
}

impl FlightComputer for OpenLoop {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        self.cmd
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
    fn debug(&self) -> FswDebug {
        self.debug
    }
}

/// Noise-free accelerometer at the physics rate with no latency: the IMU
/// columns of a row carry the true specific force and body rate of the
/// row's tick.
struct TruthImu;

impl SensorModel for TruthImu {
    fn name(&self) -> &str {
        "imu"
    }
    fn rate_hz(&self) -> f64 {
        1000.0
    }
    fn latency_s(&self) -> f64 {
        0.0
    }
    fn seed_id(&self) -> u64 {
        0x7e57
    }
    fn reset(&mut self, _rng: &mut ChaCha8Rng) {}
    fn sample_into(&mut self, truth: &Truth, _rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        out.imu = Some(ImuSample {
            t: TimeNs((truth.t * 1e9).round() as u64),
            accel_b: truth.specific_force_b.into(),
            gyro_b: truth.omega_b.into(),
        });
    }
}

/// Runs `s` with the default models but the noise-free [`TruthImu`] as the
/// only sensor.
fn run_truth_imu(s: Scenario, fsw: &mut dyn FlightComputer) -> RunResult {
    let v = vehicle();
    let mut models = SimModels::from_config(&v, &s).unwrap();
    models.sensors = vec![Box::new(TruthImu)];
    Simulation::with_models(v, s, models).unwrap().run(fsw)
}

fn run(s: Scenario, fsw: &mut dyn FlightComputer) -> RunResult {
    Simulation::new(vehicle(), s).unwrap().run(fsw)
}

fn air_speed(r: &TelemetryRow) -> f64 {
    // No wind: the air-relative speed is the ground-relative speed.
    (r.vel_e * r.vel_e + r.vel_n * r.vel_n + r.vel_u * r.vel_u).sqrt()
}

fn density(r: &TelemetryRow) -> f64 {
    Us76Extended
        .sample(geometric_to_geopotential(r.altitude))
        .density
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

const RTLS_LIKE: &str = r#"
alt_m = 62000.0
offset_en_m = [50000.0, 0.0]
vel_enu_mps = [1100.0, 0.0, 900.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 40000.0
omega_b = [0.0, 0.0, 0.0]
frame = "local"
attitude = "retrograde"
"#;

#[test]
fn extended_atmosphere_above_86km() {
    let initial = r#"
alt_m = 95000.0
vel_enu_mps = [0.0, 0.0, 1500.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 0.0
omega_b = [0.0, 0.0, 0.0]
"#;
    let r = run(
        scenario(initial, true, 8.0, 100, ""),
        &mut OpenLoop::coast(),
    );
    let row = r
        .telemetry
        .rows
        .iter()
        .find(|r| r.altitude > 100_000.0)
        .expect("the climb passes 100 km");
    let rho = density(row);
    let v = air_speed(row);
    let q = 0.5 * rho * v * v;
    assert!(rel(row.q_dyn, q) < 1e-9, "q_dyn {} vs {}", row.q_dyn, q);
    assert!(row.q_dyn > 0.0 && row.q_dyn < 1.0, "q_dyn {}", row.q_dyn);
    // The clamped US76 holds the 86 km density there.
    let clamped = UsStd1976
        .sample(geometric_to_geopotential(row.altitude))
        .density;
    assert!(clamped > 5e-6 && rho < 1e-6, "rho {rho}, clamped {clamped}");
}

#[test]
fn retrograde_local_start_is_engine_first() {
    let r = run(
        scenario(RTLS_LIKE, true, 0.5, 100, ""),
        &mut OpenLoop::coast(),
    );
    let first = &r.telemetry.rows[0];
    assert!(
        (first.aoa_deg - 180.0).abs() <= 1e-6,
        "aoa {}",
        first.aoa_deg
    );
    // Prograde is the opposite attitude.
    let pro = RTLS_LIKE.replace("retrograde", "prograde");
    let r = run(scenario(&pro, true, 0.5, 100, ""), &mut OpenLoop::coast());
    assert!(r.telemetry.rows[0].aoa_deg.abs() <= 1e-6);
}

#[test]
fn dispersions_scale_thrust_and_aero() {
    // Vacuum burn: engine 0 thrust and mass flow x1.03.
    let initial = r#"
alt_m = 60000.0
vel_enu_mps = [0.0, 0.0, 0.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 20000.0
omega_b = [0.0, 0.0, 0.0]
"#;
    let burn = |extra: &str| {
        run_truth_imu(
            scenario(initial, false, 2.0, 1000, extra),
            &mut OpenLoop::full_thrust(),
        )
    };
    let base = burn("");
    let scaled = burn("[dispersions]\nthrust_scale = 1.03\n");
    let mass = vehicle().mass_model();
    let k = 1500; // t = 1.5 s, the engine is lit
    let (b, s) = (&base.telemetry.rows[k], &scaled.telemetry.rows[k]);
    assert!(b.thrust > 0.0);
    assert!(rel(s.thrust, 1.03 * b.thrust) < 1e-12);
    // The force along body +x (specific force times mass) scales by 1.03.
    let fx = |r: &TelemetryRow| r.imu_ax * mass.properties(r.prop_mass).mass;
    assert!(fx(b) > 0.0);
    assert!(rel(fx(s), 1.03 * fx(b)) < 1e-9, "{} vs {}", fx(s), fx(b));
    // The mass flow scales too.
    let used = |r: &RunResult| 20000.0 - r.telemetry.rows[k].prop_mass;
    assert!(rel(used(&scaled), 1.03 * used(&base)) < 1e-9);

    // Coast drag x1.2 at the first row (tail-first descent at 5 km).
    let initial = r#"
alt_m = 5000.0
vel_enu_mps = [0.0, 0.0, -200.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 5000.0
omega_b = [0.0, 0.0, 0.0]
"#;
    let coast = |extra: &str| {
        run_truth_imu(
            scenario(initial, true, 0.1, 1000, extra),
            &mut OpenLoop::coast(),
        )
    };
    let base = coast("");
    let scaled = coast("[dispersions]\naero_scale = 1.2\n");
    let (b, s) = (&base.telemetry.rows[0], &scaled.telemetry.rows[0]);
    // Tail-first: the axial drag pushes along body +x.
    assert!(b.imu_ax > 1.0, "drag {}", b.imu_ax);
    assert!(rel(s.imu_ax, 1.2 * b.imu_ax) < 1e-12);
}

#[test]
fn peaks_and_v6_columns_are_consistent() {
    let initial = r#"
alt_m = 20000.0
offset_en_m = [3000.0, 4000.0]
vel_enu_mps = [300.0, 0.0, -600.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 10000.0
omega_b = [0.0, 0.0, 0.0]
frame = "local"
attitude = "retrograde"
"#;
    let mission = "[mission]\nprofile = \"rtls\"\n";
    let debug = FswDebug {
        target_en_m: [1000.0, -5.0],
        impact_en_m: [1200.0, 3.0],
        q_peak_pred_pa: 80_000.0,
        dv_go_mps: 12.5,
        committed: true,
        ..FswDebug::default()
    };
    let fsw = || OpenLoop {
        cmd: CommandFrame::SAFE,
        debug,
    };
    // Every tick logged: the peaks are the maxima over the rows.
    let full = run_truth_imu(scenario(initial, true, 5.0, 1000, mission), &mut fsw());
    let rows = &full.telemetry.rows;
    let max_of = |f: fn(&TelemetryRow) -> f64| rows.iter().map(f).fold(0.0, f64::max);
    let p = full.peaks;
    assert!(p.max_q_pa > 1e4, "max q {}", p.max_q_pa);
    assert_eq!(p.max_q_pa, max_of(|r| r.q_dyn));
    assert_eq!(p.max_heat_w_m2, max_of(|r| r.heat_proxy));
    let max_sf =
        max_of(|r| (r.imu_ax * r.imu_ax + r.imu_ay * r.imu_ay + r.imu_az * r.imu_az).sqrt());
    assert!(max_sf > 1.0);
    assert!(p.max_specific_force_mps2 >= max_sf && rel(p.max_specific_force_mps2, max_sf) < 1e-3);

    // Sparse telemetry: same peaks (they do not depend on the rows), at
    // least the maxima over the rows.
    let sparse = run_truth_imu(scenario(initial, true, 5.0, 10, mission), &mut fsw());
    assert_eq!(sparse.peaks, p);
    let rows_s = &sparse.telemetry.rows;
    assert!(rows_s.len() < rows.len() / 50);
    assert!(rows_s.iter().all(|r| r.q_dyn <= p.max_q_pa));
    assert!(rows_s.iter().all(|r| r.heat_proxy <= p.max_heat_w_m2));

    // Column definitions at a sampled row.
    let r = &rows_s[17];
    let rho = density(r);
    let v = air_speed(r);
    let heat = HEAT_K_SUTTON_GRAVES * (rho / HEAT_NOSE_RADIUS_M).sqrt() * v.powi(3);
    assert_eq!((HEAT_K_SUTTON_GRAVES, HEAT_NOSE_RADIUS_M), (1.7415e-4, 1.0));
    assert!(rel(r.heat_proxy, 1.7415e-4 * rho.sqrt() * v.powi(3)) < 1e-9);
    assert!(rel(r.heat_proxy, heat) < 1e-9);
    assert!(rel(r.q_dyn, 0.5 * rho * v * v) < 1e-9);
    for r in rows_s {
        assert_eq!(r.downrange_m, r.pos_e.hypot(r.pos_n));
        assert_eq!(r.mission_profile, 1);
        assert_eq!((r.dbg_target_e, r.dbg_target_n), (1000.0, -5.0));
        assert_eq!((r.dbg_impact_e, r.dbg_impact_n), (1200.0, 3.0));
        assert_eq!((r.dbg_q_peak_pred, r.dbg_dv_go), (80_000.0, 12.5));
        assert!(r.dbg_committed);
        // Engine off; RCS and fins stowed until the cluster is wired.
        assert_eq!((r.engine_mask_cmd, r.engine_lit_mask), (0, 0));
        assert_eq!((r.rcs_cmd, r.rcs_gas_used_kg), (0, 0.0));
        assert!(!r.fins_deploy_cmd);
        assert_eq!(r.fins_deploy_pos, 0.0);
        assert!(r.aoa_deg > 90.0, "engine-first descent, aoa {}", r.aoa_deg);
    }
    assert!(rows_s[0].downrange_m > 4000.0);

    // A landing scenario logs profile 0; a lit engine sets bit 0.
    let r = run(
        scenario(initial, true, 1.0, 100, ""),
        &mut OpenLoop::full_thrust(),
    );
    let last = r.telemetry.rows.last().unwrap();
    assert_eq!(last.mission_profile, 0);
    assert_eq!((last.engine_mask_cmd, last.engine_lit_mask), (1, 1));
    assert_eq!(r.telemetry.rows[0].engine_lit_mask, 0);
    // Absent debug values are NaN.
    assert!(last.dbg_target_e.is_nan() && last.dbg_q_peak_pred.is_nan());
    assert!(!last.dbg_committed);
}
