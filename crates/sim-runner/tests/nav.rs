//! Closed-loop check of the navigation filter against the simulator
//! (Plan 2, Task 6): sensor latencies, bias drift, the specific-force step at
//! ignition and the `set_burning` semantics.

use fsw::config::{LateralLaw, VehicleParams};
use fsw::engine::ThrottleModel;
use fsw::math::{Quat, Vec3};
use fsw::nav::Navigator;
use msgs::{
    CommandFrame, FlightComputer, FswMode, FswStatus, GearCommand, NavEstimate, SensorFrame, TimeNs,
};
use sim_core::scenario::Scenario;
use sim_core::sim::Simulation;
use sim_models::vehicle::VehicleConfig;
use sim_runner::wiring::{fsw_config, vehicle_params};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

const SCENARIO: &str = r#"
name = "nav"
seed = 42
duration_s = 60.0
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
alt_m = 4500.0
vel_enu_mps = [0.0, 0.0, -270.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 4720.0
omega_b = [0.0, 0.0, 0.0]

[env]
atmosphere = true
wind_enu_mps = [0.0, 0.0, 0.0]
"#;

/// Test FSW: navigation only. Commands SAFE or, if `burn_from_s` is set, the
/// engine at throttle 0.7 from that time on.
struct NavOnly {
    nav: Navigator,
    model: ThrottleModel,
    params: VehicleParams,
    /// Propellant estimate, kg (for the base point offset of the radar).
    prop: f64,
    burn_from_s: Option<f64>,
    cmd_prev: CommandFrame,
    level: f64,
    last_t: Option<TimeNs>,
    est: Option<NavEstimate>,
}

impl NavOnly {
    fn new(sim: &Simulation, vehicle: &VehicleConfig, burn_from_s: Option<f64>) -> Self {
        let cfg = fsw_config(vehicle, sim, LateralLaw::Cascade).unwrap();
        let params = vehicle_params(vehicle).unwrap();
        NavOnly {
            nav: Navigator::new(&cfg),
            model: ThrottleModel::new(&params),
            params,
            prop: cfg.init.prop_mass_kg,
            burn_from_s,
            cmd_prev: CommandFrame::SAFE,
            level: 0.0,
            last_t: None,
            est: None,
        }
    }
}

impl FlightComputer for NavOnly {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        let dt = self
            .last_t
            .map_or(0.0, |p| (t.as_secs_f64() - p.as_secs_f64()).max(0.0));
        self.last_t = Some(t);
        let level_prev = self.level;
        self.level = self
            .model
            .update(self.cmd_prev.engine_on, self.cmd_prev.throttle, dt);
        self.nav.set_burning(level_prev > 0.0);
        self.nav
            .set_cg_x(self.params.mass_props(self.prop.max(0.0)).cg_x);
        self.prop -= self.params.mdot(self.level) * dt;
        if let Some(s) = &sensors.imu {
            self.nav.on_imu(s);
        }
        if let Some(g) = &sensors.gnss {
            self.nav.on_gnss(g);
        }
        if let Some(r) = &sensors.radar {
            self.nav.on_radar(r);
        }
        self.est = Some(self.nav.estimate_at(t));
        let cmd = match self.burn_from_s {
            Some(tb) if t.as_secs_f64() >= tb => CommandFrame {
                engine_on: true,
                throttle: 0.7,
                gimbal_pitch_rad: 0.0,
                gimbal_yaw_rad: 0.0,
                gear: GearCommand::Stow,
                ..CommandFrame::SAFE
            },
            _ => CommandFrame::SAFE,
        };
        self.cmd_prev = cmd;
        cmd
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

/// Runs the scenario and checks the estimate against the truth on every row
/// with `t >= 1 s` and positive base altitude. Returns the largest tilt error, deg.
fn run_and_check(burn_from_s: Option<f64>) -> f64 {
    let vehicle = VehicleConfig::load(std::path::Path::new(VEHICLE)).unwrap();
    let scenario: Scenario = SCENARIO.parse().unwrap();
    let mut sim = Simulation::new(vehicle.clone(), scenario).unwrap();
    let mut fsw = NavOnly::new(&sim, &vehicle, burn_from_s);
    let result = sim.run(&mut fsw);
    let mut checked = 0;
    let mut max_tilt = 0.0f64;
    for r in &result.telemetry.rows {
        // The contact row (base altitude 0) holds the state interpolated
        // inside the tick and the estimate of the previous FSW step: skipped.
        if r.t < 1.0 || r.base_altitude <= 0.0 {
            continue;
        }
        assert!(r.est_valid, "t = {}", r.t);
        let dp = Vec3::new(
            r.est_pos_e - r.pos_e,
            r.est_pos_n - r.pos_n,
            r.est_pos_u - r.pos_u,
        );
        let dv = Vec3::new(
            r.est_vel_e - r.vel_e,
            r.est_vel_n - r.vel_n,
            r.est_vel_u - r.vel_u,
        );
        assert!(dp.norm() < 5.0, "t = {}: |pos err| = {}", r.t, dp.norm());
        assert!(dv.norm() < 0.5, "t = {}: |vel err| = {}", r.t, dv.norm());
        if r.altitude < 500.0 {
            assert!(
                (r.est_pos_u - r.pos_u).abs() < 1.0,
                "t = {}: |pos_u err| = {}",
                r.t,
                (r.est_pos_u - r.pos_u).abs()
            );
        }
        let q_true = Quat {
            w: r.q_w,
            x: r.q_x,
            y: r.q_y,
            z: r.q_z,
        };
        let q_est = Quat {
            w: r.est_q_w,
            x: r.est_q_x,
            y: r.est_q_y,
            z: r.est_q_z,
        };
        let x = Vec3::new(1.0, 0.0, 0.0);
        let cos = q_true.rotate(x).dot(q_est.rotate(x)).clamp(-1.0, 1.0);
        max_tilt = max_tilt.max(cos.acos().to_degrees());
        checked += 1;
    }
    assert!(checked > 1000, "only {checked} rows checked");
    let burned = result.telemetry.rows.iter().any(|r| r.throttle_act > 0.0);
    assert_eq!(burned, burn_from_s.is_some(), "engine burn mismatch");
    max_tilt
}

#[test]
fn nav_tracks_truth_in_coast() {
    run_and_check(None);
}

#[test]
fn nav_tracks_truth_under_thrust() {
    let tilt = run_and_check(Some(8.0));
    assert!(tilt < 1.0, "max tilt error {tilt} deg");
}
