//! Cross-check of the FSW attitude controller against the simulator's own
//! thrust force and torque model (`sim_core::sim::thrust_loads`).

use fsw::control::AttitudeController;
use fsw::math::{Quat, Vec3};
use sim_core::sim::thrust_loads;

const T: f64 = 5e5;
const X: f64 = 14.0;
const IT: f64 = 3e6;

fn max_angle() -> f64 {
    5f64.to_radians()
}

fn up() -> Vec3 {
    Vec3::new(0.0, 0.0, 1.0)
}

/// Quaternion taking body +x onto +U.
fn up_q() -> Quat {
    Quat::from_rotvec(Vec3::new(0.0, -core::f64::consts::FRAC_PI_2, 0.0))
}

fn sim_torque(cmd: [f64; 2]) -> Vec3 {
    let (_, tau) = thrust_loads(T, cmd, X);
    Vec3::new(tau.x, tau.y, tau.z)
}

#[test]
fn gimbal_torque_opposes_rate() {
    for omega in [
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, -0.1, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
        Vec3::new(0.0, 0.0, -0.1),
    ] {
        let mut c = AttitudeController::new();
        let cmd = c.command(up_q(), omega, up(), T, X, IT, max_angle());
        assert!(cmd[0] != 0.0 || cmd[1] != 0.0, "no command for {omega:?}");
        let tau = sim_torque(cmd);
        assert!(
            tau.dot(omega) < 0.0,
            "torque {tau:?} does not oppose {omega:?}"
        );
    }
}

#[test]
fn gimbal_torque_restores_tilt() {
    // Body +x tilted 3 degrees towards East from the vertical.
    let tilt = Quat::from_rotvec(Vec3::new(0.0, 3f64.to_radians(), 0.0)).mul(&up_q());
    let b_x = tilt.rotate(Vec3::new(1.0, 0.0, 0.0));
    assert!(b_x.x > 0.0);
    let mut c = AttitudeController::new();
    let mut cmd = [0.0; 2];
    for _ in 0..30 {
        cmd = c.command(tilt, Vec3::ZERO, up(), T, X, IT, max_angle());
    }
    let tau_n = tilt.rotate(sim_torque(cmd));
    assert!(tau_n.dot(b_x.cross(up())) > 0.0);
}

// --- RTLS attitude actuators against the simulator (Task 12) ---------------

mod rtls {
    use fsw::config::{LateralLaw, VehicleParams};
    use fsw::env::atmosphere;
    use fsw::fins::{FinLawInputs, fin_command};
    use fsw::guidance::drag::fin_drag_area;
    use fsw::guidance::lateral::{BlendInputs, blended_gain};
    use fsw::math::Vec3;
    use fsw::nav::Navigator;
    use fsw::rcs::{RcsController, RcsLimits, axis_map, pointing_error_b};
    use fsw::rtls::roll_inertia;
    use fsw::rtls_consts::{HOLD_DEADBAND_RAD, HOLD_OMEGA_MAX};
    use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, SensorFrame, TimeNs};
    use sim_core::scenario::Scenario;
    use sim_core::sim::{RunResult, Simulation};
    use sim_models::vehicle::VehicleConfig;
    use sim_runner::wiring::{fsw_config, vehicle_params};
    use std::path::Path;
    use telemetry::TelemetryRow;

    const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    fn vehicle() -> VehicleConfig {
        VehicleConfig::load(Path::new(VEHICLE)).unwrap()
    }

    fn params() -> VehicleParams {
        vehicle_params(&vehicle()).unwrap()
    }

    /// Scenario with the `[initial]` body `initial` at 1000 Hz telemetry.
    fn scenario(initial: &str, atmosphere: bool, duration_s: f64) -> Scenario {
        format!(
            r#"
name = "control_signs"
seed = 11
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
telemetry_hz = 1000
"#
        )
        .parse()
        .unwrap()
    }

    /// Open-loop flight computer: the command is a function of time.
    struct Script<F: FnMut(f64) -> CommandFrame>(F);

    impl<F: FnMut(f64) -> CommandFrame> FlightComputer for Script<F> {
        fn step(&mut self, t: TimeNs, _s: &SensorFrame) -> CommandFrame {
            (self.0)(t.as_secs_f64())
        }
        fn status(&self) -> FswStatus {
            FswStatus {
                mode: FswMode::Coast,
                fault_code: 0,
            }
        }
    }

    fn run_with(v: VehicleConfig, s: Scenario, fsw: &mut dyn FlightComputer) -> RunResult {
        Simulation::new(v, s).unwrap().run(fsw)
    }

    /// Row at time `t` (telemetry at 1000 Hz).
    fn at(r: &RunResult, t: f64) -> &TelemetryRow {
        let row = &r.telemetry.rows[(t * 1000.0).round() as usize];
        assert!((row.t - t).abs() < 1e-9, "row {} for {t}", row.t);
        row
    }

    #[test]
    fn rcs_command_sign_matches_sim() {
        let p = params();
        let prop = 20_000.0;
        let mp = p.mass_props(prop);
        let rcs = p.rcs.unwrap();
        let map = axis_map(&rcs, mp.cg_x);
        let lim = RcsLimits {
            omega_max: HOLD_OMEGA_MAX,
            deadband_rad: HOLD_DEADBAND_RAD,
            alpha_b: Vec3::new(0.06, 0.013, 0.013),
        };
        let mut c = RcsController::new();
        // +10 deg pitch error about body y, at rest.
        let e = Vec3::new(0.0, 10f64.to_radians(), 0.0);
        let mask = c.command(e, Vec3::ZERO, &lim, &map);
        assert_eq!(mask, 0x02, "mask {mask:#x}");

        // At rest at 70 km without air, the valves of `mask` for 1 s.
        let initial = format!(
            "alt_m = 70000.0\nvel_enu_mps = [0.0, 0.0, 0.0]\ntilt_deg = 0.0\n\
             tilt_azimuth_deg = 0.0\nprop_mass_kg = {prop}\nomega_b = [0.0, 0.0, 0.0]\n"
        );
        let cmd = CommandFrame {
            rcs_mask: mask,
            ..CommandFrame::SAFE
        };
        let r = run_with(
            vehicle(),
            scenario(&initial, false, 1.0),
            &mut Script(|_| cmd),
        );
        let w = [0.25, 0.5, 0.75, 1.0].map(|t| at(&r, t).omega_y);
        eprintln!("rcs: omega_y at 0.25/0.5/0.75/1.0 s = {w:?}");
        assert!(w[0] > 0.0);
        assert!(w.windows(2).all(|p| p[1] > p[0]), "{w:?}");
    }

    /// Engine-first (nose up, falling at `v` m/s) at `alt` m.
    fn engine_first(alt: f64, v: f64, tilt_deg: f64, prop: f64) -> String {
        format!(
            "alt_m = {alt}\nvel_enu_mps = [0.0, 0.0, {}]\ntilt_deg = {tilt_deg}\n\
             tilt_azimuth_deg = 90.0\nprop_mass_kg = {prop}\nomega_b = [0.0, 0.0, 0.0]\n",
            -v
        )
    }

    #[test]
    fn fin_command_sign_matches_sim() {
        let p = params();
        let fins = p.fins.unwrap();
        let (alt, v, prop) = (5000.0, 250.0, 5000.0);
        let mp = p.mass_props(prop);
        let atmo = atmosphere(alt);
        // FSW fin law for a positive torque about body y.
        let d = fin_command(
            &fins,
            &FinLawInputs {
                e_b: Vec3::new(0.0, 0.05, 0.0),
                omega_b: Vec3::ZERO,
                inertia: Vec3::new(roll_inertia(&p, prop), mp.inertia_t, mp.inertia_t),
                m_aero_ff_b: Vec3::ZERO,
                q_pa: 0.5 * atmo.density * v * v,
                mach: v / atmo.speed_of_sound,
                sigma: 1.0,
                cg_x: mp.cg_x,
            },
        );
        eprintln!("fin command for +tau_y: {d:?}");
        assert!(d.iter().any(|x| *x != 0.0));
        // Deploy for 1 s at zero deflection, then the FSW deflections for
        // 0.5 s; the baseline keeps zero deflection.
        let s = || scenario(&engine_first(alt, v, 0.0, prop), true, 1.5);
        let deployed = CommandFrame {
            fins_deploy: true,
            ..CommandFrame::SAFE
        };
        let base = run_with(vehicle(), s(), &mut Script(|_| deployed));
        let cmd = |t: f64| CommandFrame {
            fin_deflection_rad: if t >= 1.0 { d } else { [0.0; 4] },
            ..deployed
        };
        let fin = run_with(vehicle(), s(), &mut Script(cmd));
        assert_eq!(at(&fin, 1.0).fins_deploy_pos, 1.0);
        let dw = |t: f64| at(&fin, t).omega_y - at(&base, t).omega_y;
        let w = [1.1, 1.2, 1.3, 1.4, 1.5].map(dw);
        eprintln!("fins: omega_y - baseline at 1.1..1.5 s = {w:?}");
        assert!(w[0] > 0.0);
        assert!(w.windows(2).all(|p| p[1] > p[0]), "{w:?}");
    }

    /// Closed-loop fin attitude hold on the FSW navigator (no truth): the
    /// fins track `-v_hat` with the FSW fin law.
    struct FinHold {
        nav: Navigator,
        p: VehicleParams,
        prop: f64,
    }

    impl FlightComputer for FinHold {
        fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
            if let Some(s) = &sensors.imu {
                self.nav.on_imu(s);
            }
            if let Some(g) = &sensors.gnss {
                self.nav.on_gnss(g);
            }
            if let Some(r) = &sensors.radar {
                self.nav.on_radar(r);
            }
            let s = self.nav.state_at(t);
            let fins = self.p.fins.unwrap();
            let mp = self.p.mass_props(self.prop);
            let atmo = atmosphere(s.altitude);
            let speed = s.vel.norm();
            let v_b = s.q_nb.conj().rotate(s.vel);
            let d = fin_command(
                &fins,
                &FinLawInputs {
                    e_b: pointing_error_b(s.q_nb, -s.vel),
                    omega_b: s.omega_body,
                    inertia: Vec3::new(
                        roll_inertia(&self.p, self.prop),
                        mp.inertia_t,
                        mp.inertia_t,
                    ),
                    m_aero_ff_b: Vec3::ZERO,
                    q_pa: 0.5 * atmo.density * speed * speed,
                    mach: speed / atmo.speed_of_sound,
                    sigma: -v_b.x / speed,
                    cg_x: mp.cg_x,
                },
            );
            CommandFrame {
                fins_deploy: true,
                fin_deflection_rad: d,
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

    #[test]
    fn fins_hold_engine_first_against_aero() {
        let v = vehicle();
        let prop = 5830.0;
        // Engine-first at 3 km, 150 m/s down, nose 10 deg off the vertical.
        let s = scenario(&engine_first(3000.0, 150.0, 10.0, prop), true, 16.0);
        let sim = Simulation::new(v.clone(), s).unwrap();
        let cfg = fsw_config(&v, &sim, LateralLaw::Cascade).unwrap();
        let mut fc = FinHold {
            nav: Navigator::new(&cfg),
            p: cfg.vehicle,
            prop,
        };
        let mut sim = sim;
        let r = sim.run(&mut fc);
        let rows = &r.telemetry.rows;
        assert!(
            (rows[0].aoa_deg - 170.0).abs() < 1e-6,
            "{}",
            rows[0].aoa_deg
        );
        let ok = |row: &TelemetryRow| (row.aoa_deg - 180.0).abs() < 3.0;
        let first = rows.iter().position(ok).expect("never within 3 deg");
        let t1 = rows[first].t;
        let end = rows.last().unwrap().t;
        let worst = rows[first..]
            .iter()
            .take_while(|row| row.t <= t1 + 5.0)
            .map(|row| (row.aoa_deg - 180.0).abs())
            .fold(0.0, f64::max);
        let trace: Vec<String> = rows
            .iter()
            .filter(|row| ((row.t * 1000.0).round() as u64).is_multiple_of(1000))
            .map(|row| format!("{:.0}s {:.2}", row.t, row.aoa_deg))
            .collect();
        eprintln!(
            "fin hold: within 3 deg at {t1:.2} s, worst {worst:.3} deg over 5 s, \
             end {end:.2} s ({:?})\naoa {trace:?}",
            r.end
        );
        assert!(t1 <= 10.0, "{t1}");
        assert!(end >= t1 + 5.0, "run ends at {end}");
        assert!(worst < 3.0, "{worst}");
    }

    /// Mean east acceleration over the first 0.5 s, m/s^2.
    fn east_accel(r: &RunResult) -> f64 {
        (at(r, 0.5).vel_e - at(r, 0.0).vel_e) / 0.5
    }

    #[test]
    fn blended_gain_sign_matches_sim() {
        let p = params();
        let (alt, v, prop) = (2000.0, 280.0, 5000.0);
        // The force balance at the stated state is measured from t = 0: the
        // actuator timing (ignition delay, throttle lag, fin deploy time) is
        // made instantaneous in this test vehicle only. Thrust, mass and
        // aerodynamics are the booster's.
        let mut veh = vehicle();
        veh.engine.ignition_delay = 0.0;
        veh.engine.throttle_tau = 0.0;
        veh.grid_fins.as_mut().unwrap().deploy_s = 1e-3;
        let atmo = atmosphere(alt);
        let q = 0.5 * atmo.density * v * v;
        let mach = v / atmo.speed_of_sound;
        let mass = p.mass_props(prop).mass;
        let ca_total = p.ca0_at(mach) + fin_drag_area(&p, 1.0) / p.ref_area;
        for (throttle, want) in [(0.4, -1.0), (1.0, 1.0)] {
            let g = blended_gain(&BlendInputs {
                thrust: p.thrust(throttle, atmo.pressure),
                q_pa: q,
                ref_area: p.ref_area,
                ca_total,
                mass,
                h: alt,
                cn_slope: p.cn_slope_180,
                trim_eta: 1.0,
            });
            let cmd = CommandFrame {
                engine_on: true,
                throttle,
                fins_deploy: true,
                ..CommandFrame::SAFE
            };
            let run = |tilt: f64| {
                run_with(
                    veh.clone(),
                    scenario(&engine_first(alt, v, tilt, prop), true, 0.5),
                    &mut Script(|_| cmd),
                )
            };
            let (tilted, straight) = (run(5.0), run(0.0));
            assert!((at(&tilted, 0.0).q_dyn - q).abs() < 0.02 * q);
            let da = east_accel(&tilted) - east_accel(&straight);
            eprintln!(
                "blended gain at throttle {throttle}: G = {g:.3} m/s^2/rad, \
                 east accel (tilted - straight) = {da:.4} m/s^2"
            );
            assert_eq!(g.signum(), want, "G {g}");
            assert_eq!(da.signum(), g.signum(), "accel {da}, G {g}");
        }
    }
}
