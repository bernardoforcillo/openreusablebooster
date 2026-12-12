//! M2 vehicle integration in the simulation loop. Part 1: initial pose,
//! extended atmosphere, dispersions, load peaks and the v6 mission columns.
//! Part 2: engine cluster, RCS, grid fins, fin sensor and the new faults.

use msgs::{
    CommandFrame, FinReport, FlightComputer, FswDebug, FswMode, FswStatus, ImuSample, SensorFrame,
    TimeNs,
};
use nalgebra::Vector3;
use rand_chacha::ChaCha8Rng;
use sim_core::scenario::Scenario;
use sim_core::sim::{
    HEAT_K_SUTTON_GRAVES, HEAT_NOSE_RADIUS_M, RunResult, SimError, SimModels, Simulation,
};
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
        // Engine off; RCS closed and fins stowed (the FSW sends SAFE).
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

// ---------------------------------------------------------------------------
// Part 2: engine cluster, RCS, grid fins, fin sensor and the new faults.
// ---------------------------------------------------------------------------

/// FSW driven by a function of the FSW time (s); records the fin reports it
/// receives at every step.
struct Script<F: FnMut(f64) -> CommandFrame> {
    cmd: F,
    fins: Vec<(u64, Option<FinReport>)>,
}

impl<F: FnMut(f64) -> CommandFrame> Script<F> {
    fn new(cmd: F) -> Self {
        Self {
            cmd,
            fins: Vec::new(),
        }
    }
}

impl<F: FnMut(f64) -> CommandFrame> FlightComputer for Script<F> {
    fn step(&mut self, t: TimeNs, s: &SensorFrame) -> CommandFrame {
        self.fins.push((t.0, s.fins));
        (self.cmd)(t.as_secs_f64())
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

/// Engines `mask` lit at full throttle.
fn burn(mask: u16) -> CommandFrame {
    CommandFrame {
        engine_on: true,
        throttle: 1.0,
        engine_mask: mask,
        ..CommandFrame::SAFE
    }
}

/// RCS valves `mask` open.
fn rcs(mask: u8) -> CommandFrame {
    CommandFrame {
        rcs_mask: mask,
        ..CommandFrame::SAFE
    }
}

/// Grid fins deployed (if `deploy`) at the pitch-pair deflection of
/// `fin_pitch_pair_gives_pure_torque`.
fn pitch_pair(deploy: bool) -> CommandFrame {
    CommandFrame {
        fins_deploy: deploy,
        fin_deflection_rad: [-0.1, 0.0, 0.1, 0.0],
        ..CommandFrame::SAFE
    }
}

/// At rest at 70 km (no air with `atmosphere = false`), nose up.
const HIGH: &str = r#"
alt_m = 70000.0
vel_enu_mps = [0.0, 0.0, 0.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 20000.0
omega_b = [0.0, 0.0, 0.0]
"#;

/// Engine-first (nose up, falling) at 300 m/s through 5 km.
const ENGINE_FIRST: &str = r#"
alt_m = 5000.0
vel_enu_mps = [0.0, 0.0, -300.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 5000.0
omega_b = [0.0, 0.0, 0.0]
"#;

fn omega(r: &TelemetryRow) -> [f64; 3] {
    [r.omega_x, r.omega_y, r.omega_z]
}

fn fin_act(r: &TelemetryRow) -> [f64; 4] {
    [r.fin_act_1, r.fin_act_2, r.fin_act_3, r.fin_act_4]
}

/// Row at time `t` (telemetry at 1000 Hz).
fn at(r: &RunResult, t: f64) -> &TelemetryRow {
    let row = &r.telemetry.rows[(t * 1000.0).round() as usize];
    assert!((row.t - t).abs() < 1e-9, "row {} for {t}", row.t);
    row
}

#[test]
fn three_engine_set_has_no_net_rotation() {
    let r = run_truth_imu(
        scenario(HIGH, false, 5.0, 1000, ""),
        &mut Script::new(|_| burn(0x023)),
    );
    let max_w = r
        .telemetry
        .rows
        .iter()
        .map(|x| Vector3::from(omega(x)).norm())
        .fold(0.0, f64::max);
    assert!(max_w < 1e-9, "|omega| up to {max_w}");
    let row = at(&r, 3.0);
    assert_eq!(row.engine_lit_mask, 0x023);
    assert_eq!(row.engine_mask_cmd, 0x023);
    let m = vehicle().mass_model().properties(row.prop_mass).mass;
    let want = 3.0 * 914e3 / m;
    eprintln!(
        "three engines: f_x {} vs {want} (rel {:e})",
        row.imu_ax,
        rel(row.imu_ax, want)
    );
    assert!(rel(row.imu_ax, want) < 1e-6);
    assert!(rel(row.thrust, 3.0 * 914e3) < 1e-6, "{}", row.thrust);
}

#[test]
fn engine_bits_beyond_the_cluster_are_ignored() {
    let r = run(
        scenario(HIGH, false, 4.0, 100, ""),
        &mut Script::new(|_| burn(0xFFFF)),
    );
    let last = r.telemetry.rows.last().unwrap();
    assert_eq!(last.engine_mask_cmd, 0x1FF);
    assert_eq!(last.engine_lit_mask, 0x1FF);
    assert!(rel(last.thrust, 9.0 * 914e3) < 1e-6, "{}", last.thrust);
    // Before the ignition delay nothing is lit.
    assert_eq!(r.telemetry.rows[10].engine_lit_mask, 0);
}

#[test]
fn rcs_pulse_spins_up_pitch() {
    let r = run(
        scenario(HIGH, false, 1.5, 100, ""),
        &mut Script::new(|t| if t < 1.0 { rcs(0x02) } else { rcs(0) }),
    );
    let last = r.telemetry.rows.last().unwrap();
    let p = vehicle().mass_model().properties(last.prop_mass);
    assert_eq!(last.prop_mass, 20000.0);
    // Thruster 1: 2 kN along -z at (39, 0, 1.83): torque 2000 (39 - cg_x) about +y.
    let want = 2000.0 * (39.0 - p.cg_x) * 1.0 / p.inertia_b[(1, 1)];
    eprintln!(
        "rcs pulse: domega_y {} vs {want} (rel {:e}), gas {}",
        last.omega_y,
        rel(last.omega_y, want),
        last.rcs_gas_used_kg
    );
    assert!(rel(last.omega_y, want) < 0.01);
    assert!(last.omega_x.abs() < 1e-12 && last.omega_z.abs() < 1e-12);
    assert!((last.rcs_gas_used_kg - 2.91347).abs() < 1e-4);
    assert_eq!(last.rcs_cmd, 0);
    assert_eq!(r.telemetry.rows[50].rcs_cmd, 2);
}

#[test]
fn rcs_gas_exhaustion_stops_thrust() {
    let mut v = vehicle();
    v.rcs.as_mut().unwrap().gas_mass_kg = 1.0;
    let s = scenario(HIGH, false, 1.0, 1000, "");
    let r = Simulation::new(v, s)
        .unwrap()
        .run(&mut Script::new(|_| rcs(0x02)));
    let rows = &r.telemetry.rows;
    // Last tick whose step changed omega_y: the torque acts on ticks 0..=k.
    let k = (0..rows.len() - 1)
        .rfind(|&k| rows[k + 1].omega_y != rows[k].omega_y)
        .unwrap();
    let t_stop = (k + 1) as f64 / 1000.0;
    let want: f64 = 1.0 / (2000.0 / (70.0 * 9.80665));
    eprintln!("rcs exhaustion: torque stops at {t_stop} s (gas/flow {want} s)");
    assert!((want - 0.343).abs() < 1e-3);
    assert!((t_stop - 0.343).abs() <= 1e-3 + 1e-9, "{t_stop}");
    assert_eq!(rows.last().unwrap().rcs_gas_used_kg, 1.0);
    assert!(rows.last().unwrap().omega_y > 0.0);
}

#[test]
fn fins_need_deploy_and_air() {
    // Deflection without deploy: no torque, the run equals a plain coast.
    let s = || scenario(ENGINE_FIRST, true, 1.5, 1000, "");
    let coast = run(s(), &mut OpenLoop::coast());
    let stowed = run(s(), &mut Script::new(|_| pitch_pair(false)));
    let w = |r: &RunResult| r.telemetry.rows.iter().map(omega).collect::<Vec<_>>();
    assert_eq!(w(&stowed), w(&coast));
    let last = stowed.telemetry.rows.last().unwrap();
    assert_eq!(last.fins_deploy_pos, 0.0);
    assert!((last.fin_act_3 - 0.1).abs() < 1e-6, "{}", last.fin_act_3);

    // In vacuum, deployed and deflected: still no torque.
    let vac = run(
        scenario(HIGH, false, 1.5, 1000, ""),
        &mut Script::new(|_| pitch_pair(true)),
    );
    assert!(vac.telemetry.rows.iter().all(|r| omega(r) == [0.0; 3]));
    assert_eq!(vac.telemetry.rows.last().unwrap().fins_deploy_pos, 1.0);

    // In the air, deployed, engine-first: positive pitch, as in
    // `fin_pitch_pair_gives_pure_torque` (t.y > 0).
    let flying = run(s(), &mut Script::new(|_| pitch_pair(true)));
    let last = flying.telemetry.rows.last().unwrap();
    eprintln!(
        "fins in the air: omega {:?} (coast {:?})",
        omega(last),
        omega(coast.telemetry.rows.last().unwrap())
    );
    assert!(last.omega_y > 1e-3, "{}", last.omega_y);
    assert!(last.omega_x.abs() < 1e-6 * last.omega_y);
    // Small yaw from the rotating Earth; pitch dominates.
    assert!(last.omega_z.abs() < 1e-2 * last.omega_y);
    assert!(last.aoa_deg > 170.0);
}

#[test]
fn fin_report_reaches_the_fsw() {
    let cmd = |t: f64| CommandFrame {
        fins_deploy: true,
        fin_deflection_rad: [0.2 * (3.0 * t).sin(), -0.1, 0.3 * t, 0.05],
        ..CommandFrame::SAFE
    };
    let mut fsw = Script::new(cmd);
    let r = run(scenario(HIGH, false, 2.0, 1000, ""), &mut fsw);
    let rows = &r.telemetry.rows;
    // 100 Hz: every FSW step from 10 ms on carries exactly the sample taken
    // 10 ms earlier, i.e. the actuator state in effect at tick k - 10, which
    // the row of tick k - 11 logs (rows log the state after the update).
    assert_eq!(fsw.fins.len(), 200);
    assert_eq!(fsw.fins[0], (0, None));
    for (ns, rep) in &fsw.fins[1..] {
        let k = (*ns / 1_000_000) as usize;
        let rep = rep.unwrap_or_else(|| panic!("no fin report at tick {k}"));
        let (deploy, act) = if k >= 11 {
            let row = &rows[k - 11];
            (row.fins_deploy_pos, fin_act(row))
        } else {
            (0.0, [0.0; 4])
        };
        assert_eq!(rep.deploy, deploy, "tick {k}");
        assert_eq!(rep.deflection_rad, act, "tick {k}");
    }
    let last = fsw.fins.last().unwrap().1.unwrap();
    assert_eq!(last.deploy, 1.0);
    assert!(last.deflection_rad[2] > 0.3, "{:?}", last.deflection_rad);
}

#[test]
fn injected_faults_act() {
    // Engine out: bit 1 of engine_lit_mask clears from the onset.
    let fault = "[[faults]]\nkind = \"engine_out\"\nengine = 1\nonset_s = 2.0\n";
    let r = run(
        scenario(HIGH, false, 3.0, 1000, fault),
        &mut Script::new(|_| burn(0x023)),
    );
    for row in &r.telemetry.rows {
        if row.t >= 2.0 {
            assert_eq!(row.engine_lit_mask, 0x021, "t {}", row.t);
            assert_eq!(row.fault_active, 16);
        } else {
            assert_eq!(row.fault_active, 0);
            if row.t >= 1.0 {
                assert_eq!(row.engine_lit_mask, 0x023, "t {}", row.t);
            }
        }
    }
    assert!(rel(at(&r, 2.5).thrust, 2.0 * 914e3) < 1e-6);

    // RCS stuck off: no torque and no gas from the onset.
    let fault = "[[faults]]\nkind = \"rcs_stuck_off\"\nonset_s = 0.5\n";
    let r = run(
        scenario(HIGH, false, 1.0, 1000, fault),
        &mut Script::new(|_| rcs(0x02)),
    );
    let (on, last) = (at(&r, 0.5), r.telemetry.rows.last().unwrap());
    assert!(on.omega_y > 0.0);
    assert_eq!(omega(last), omega(on));
    let flow = 2000.0 / (70.0 * 9.80665);
    assert!((last.rcs_gas_used_kg - 0.5 * flow).abs() < 1e-9);
    assert_eq!(last.rcs_gas_used_kg, on.rcs_gas_used_kg);
    assert_eq!((last.rcs_cmd, last.fault_active), (2, 32));
    assert_eq!(at(&r, 0.499).fault_active, 0);

    // Fin stuck: fin 2 (column fin_act_3) holds its angle from the onset,
    // fin 0 (fin_act_1) keeps following the same ramp.
    let fault = "[[faults]]\nkind = \"fin_stuck\"\nfin = 2\nonset_s = 0.5\n";
    let ramp = |t: f64| CommandFrame {
        fins_deploy: true,
        fin_deflection_rad: [0.3 * t, 0.0, 0.3 * t, 0.0],
        ..CommandFrame::SAFE
    };
    let r = run(
        scenario(HIGH, false, 1.0, 1000, fault),
        &mut Script::new(ramp),
    );
    let held = at(&r, 0.499).fin_act_3;
    assert!(held > 0.05, "{held}");
    for row in r.telemetry.rows.iter().filter(|x| x.t >= 0.5) {
        assert_eq!(row.fin_act_3, held, "t {}", row.t);
        assert_eq!(row.fault_active, 64);
    }
    let last = r.telemetry.rows.last().unwrap();
    assert!(last.fin_act_1 > held + 0.1, "{} vs {held}", last.fin_act_1);
    assert_eq!(last.fin_cmd_3, last.fin_cmd_1);
}

#[test]
fn dispersions_scale_cluster_and_fins() {
    // Three engines with thrust_scale 1.03: thrust and force x1.03.
    let burn3 = |extra: &str| {
        run_truth_imu(
            scenario(HIGH, false, 2.0, 1000, extra),
            &mut Script::new(|_| burn(0x023)),
        )
    };
    let base = burn3("");
    let scaled = burn3("[dispersions]\nthrust_scale = 1.03\n");
    let mass = vehicle().mass_model();
    let (b, s) = (at(&base, 1.5), at(&scaled, 1.5));
    assert_eq!(b.engine_lit_mask, 0x023);
    assert!(rel(s.thrust, 1.03 * b.thrust) < 1e-12);
    let fx = |r: &TelemetryRow| r.imu_ax * mass.properties(r.prop_mass).mass;
    assert!(rel(fx(s), 1.03 * fx(b)) < 1e-9, "{} vs {}", fx(s), fx(b));

    // Grid fins with aero_scale 1.2: the fin pitch torque x1.2. The fin
    // torque is the pitch rate gained over the stowed run of the same scale
    // (engine-first at aoa 180 deg the body makes almost no pitch torque).
    let fins = |extra: &str, deploy: bool| {
        run(
            scenario(ENGINE_FIRST, true, 0.2, 1000, extra),
            &mut Script::new(move |_| pitch_pair(deploy)),
        )
    };
    let k = "[dispersions]\naero_scale = 1.2\n";
    let fin_rate = |extra: &str| {
        let (d, s) = (fins(extra, true), fins(extra, false));
        at(&d, 0.1).omega_y - at(&s, 0.1).omega_y
    };
    let (w1, w12) = (fin_rate(""), fin_rate(k));
    eprintln!(
        "fin torque scale: {w1} -> {w12}, ratio {} (rel {:e})",
        w12 / w1,
        rel(w12, 1.2 * w1)
    );
    assert!(w1 > 0.0);
    assert!(rel(w12, 1.2 * w1) < 1e-3);
}

#[test]
fn faults_on_absent_actuators_are_rejected() {
    let cases = [
        "kind = \"engine_out\"\nengine = 9\nonset_s = 1.0",
        "kind = \"rcs_stuck_off\"\nonset_s = 1.0",
        "kind = \"fin_stuck\"\nfin = 0\nonset_s = 1.0",
    ];
    for frag in cases {
        let s = scenario(HIGH, false, 2.0, 100, &format!("[[faults]]\n{frag}\n"));
        // The booster has 9 engines (0-8), an RCS and grid fins.
        let ok = Simulation::new(vehicle(), s.clone()).is_ok();
        assert_eq!(ok, !frag.contains("engine = 9"), "{frag}");
        let mut bare = vehicle();
        bare.rcs = None;
        bare.grid_fins = None;
        match Simulation::new(bare, s) {
            Err(SimError::InvalidModel(msg)) => assert!(msg.contains("absent"), "{msg}"),
            Err(e) => panic!("{frag}: {e}"),
            Ok(_) if frag.contains("engine = 9") => panic!("{frag}: accepted"),
            Ok(_) => panic!("{frag}: accepted without the actuator"),
        }
    }
}
