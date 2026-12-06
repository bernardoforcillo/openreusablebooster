//! Complete flight software: navigation, guidance, control and modes.
//!
//! Every step (`FlightComputer::step`) runs, in order:
//!
//! 1. the expected throttle: `level_prev = level`, then `level` advances the
//!    on-board engine model with the previous command. `level` is the
//!    throttle expected at the step instant, `level_prev` the one at the
//!    instant of this step's IMU samples (one cycle old);
//! 2. navigation (IMU, GNSS, radar), then the state extrapolated to the step
//!    instant (Decision 14), used by everything that follows;
//! 3. propellant and mass estimate from the expected throttle;
//! 4. drag every cycle, calibrated in flight only while coasting;
//! 5. the design stop prediction that decides the ignition;
//! 6. thrust detection from the measured axial specific force minus drag;
//! 7. the mode update;
//! 8. the command of the new mode (a mode change acts in the same cycle).
//!
//! Navigation keeps running in every mode, Abort included. No allocation.

use crate::config::{FswConfig, LateralLaw, VehicleParams};
use crate::control::AttitudeController;
use crate::engine::ThrottleModel;
use crate::env::atmosphere;
use crate::guidance::drag::{DragCalibrator, drag_accel};
use crate::guidance::lateral::{CascadeLateral, LateralGuidance, ZemZevLateral, thrust_direction};
use crate::guidance::predictor::{THROTTLE_DESIGN, ignition_prediction};
use crate::guidance::vertical::{throttle_for, vertical_accel};
use crate::math::Vec3;
use crate::modes::{ModeInputs, ModeManager};
use crate::nav::{NavState, Navigator};
use msgs::{
    CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, NavEstimate, SensorFrame, TimeNs,
};

/// Thrust is detected when the measured axial specific force, minus drag,
/// exceeds this fraction of the minimum-throttle thrust acceleration.
const THRUST_DETECT_FRACTION: f64 = 0.5;

/// Flight software of the booster landing.
#[derive(Clone, Debug)]
pub struct GncFsw {
    params: VehicleParams,
    lateral: LateralLaw,
    nav: Navigator,
    engine: ThrottleModel,
    controller: AttitudeController,
    drag_cal: DragCalibrator,
    modes: ModeManager,
    /// Propellant estimate, kg (may go negative: the mass uses `max(0)`).
    prop_est: f64,
    /// Fault bitmask (latched). No monitor sets it yet.
    fault_code: u16,
    /// Command of the previous step.
    cmd_prev: CommandFrame,
    /// Expected throttle at the last step instant.
    level: f64,
    last_t: Option<TimeNs>,
    est: Option<NavEstimate>,
    debug: FswDebug,
}

impl GncFsw {
    pub fn new(cfg: FswConfig) -> Self {
        GncFsw {
            params: cfg.vehicle,
            lateral: cfg.lateral,
            nav: Navigator::new(&cfg),
            engine: ThrottleModel::new(&cfg.vehicle),
            controller: AttitudeController::new(),
            drag_cal: DragCalibrator::new(),
            modes: ModeManager::new(),
            prop_est: cfg.init.prop_mass_kg,
            fault_code: 0,
            cmd_prev: CommandFrame::SAFE,
            level: 0.0,
            last_t: None,
            est: None,
            debug: FswDebug::default(),
        }
    }

    /// Propellant estimate, kg.
    pub fn prop_estimate(&self) -> f64 {
        self.prop_est
    }

    /// Landing-burn command from the navigation state `s`.
    fn burn_command(&mut self, s: &NavState, mass: f64, drag: f64, p_a: f64) -> CommandFrame {
        let p = &self.params;
        let up = Vec3::new(0.0, 0.0, 1.0);
        let (h, v_d) = (s.altitude, -s.vel.z);
        let g_up = libm::fabs(self.nav.pad().gravity_enu(s.pos).dot(up));
        let f_up = vertical_accel(h, v_d) + g_up - drag;
        let (r_h, v_h) = ([s.pos.x, s.pos.y], [s.vel.x, s.vel.y]);
        let a_h = match self.lateral {
            LateralLaw::Cascade => CascadeLateral.accel(r_h, v_h, h, v_d),
            LateralLaw::ZemZev => ZemZevLateral.accel(r_h, v_h, h, v_d),
        };
        let t_max = p.thrust(p.max_throttle, p_a);
        let speed = s.vel.norm();
        let q_dyn = 0.5 * atmosphere(h).density * speed * speed;
        let d = thrust_direction(a_h, f_up, q_dyn, p.ref_area, t_max, mass, h);
        let cos_tilt = s.q_nb.rotate(Vec3::new(1.0, 0.0, 0.0)).dot(up);
        let throttle = throttle_for(p, mass, f_up, cos_tilt, p_a);
        let mp = p.mass_props(self.prop_est.max(0.0));
        let gimbal = self.controller.command(
            s.q_nb,
            s.omega_body,
            d,
            p.thrust(self.level, p_a),
            mp.cg_x,
            mp.inertia_t,
            p.gimbal_max_rad,
        );
        CommandFrame {
            engine_on: true,
            throttle,
            gimbal_pitch_rad: gimbal[0],
            gimbal_yaw_rad: gimbal[1],
        }
    }
}

impl FlightComputer for GncFsw {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        let p = self.params;
        let dt = self.last_t.map_or(0.0, |prev| t.secs_since(prev).max(0.0));
        self.last_t = Some(t);

        // 1. Expected throttle.
        let level_prev = self.level;
        self.level = self
            .engine
            .update(self.cmd_prev.engine_on, self.cmd_prev.throttle, dt);
        self.nav.set_burning(level_prev > 0.0);

        // 2. Navigation, then the state at the step instant.
        let imu_used = sensors.imu.is_some_and(|s| self.nav.on_imu(&s).used);
        if let Some(g) = &sensors.gnss {
            self.nav.on_gnss(g);
        }
        if let Some(r) = &sensors.radar {
            self.nav.on_radar(r);
        }
        let s = self.nav.state_at(t);
        let (h, v_d) = (s.altitude, -s.vel.z);
        let atmo = atmosphere(h);
        let p_a = atmo.pressure;

        // 3. Propellant and mass.
        self.prop_est -= p.mdot(self.level) * dt;
        let prop = self.prop_est.max(0.0);
        let mass = p.mass_props(prop).mass;

        // 4. Drag. The calibrator compares the measurement with the model at
        //    k_cal = 1, and only learns from a fresh IMU sample while coasting.
        let speed = s.vel.norm();
        let drag = drag_accel(&p, &atmo, speed, mass, self.drag_cal.k_cal);
        if self.modes.mode() == FswMode::Coast && imu_used {
            let drag_model = drag_accel(&p, &atmo, speed, mass, 1.0);
            self.drag_cal.update(s.f_body.x, drag_model);
        }

        // 5. Ignition prediction.
        let h_stop = ignition_prediction(&p, h, v_d, mass, prop, self.drag_cal.k_cal).h_stop;

        // 6. Thrust detection: drag also pushes along +x in the engine-first
        //    descent, and alone exceeds the threshold at high speed.
        let thrust_acc = s.f_body.x - drag;
        let min_thrust = p.thrust(p.min_throttle, p_a);
        let thrust_detected = thrust_acc > THRUST_DETECT_FRACTION * min_thrust / mass;

        // 7. Modes.
        let mode = self.modes.update(&ModeInputs {
            nav_healthy: self.nav.healthy(),
            fault_code: self.fault_code,
            h,
            v_d,
            h_stop_design: h_stop,
            thrust_detected,
        });

        // 8. Command.
        let cmd = match mode {
            FswMode::Coast | FswMode::Touchdown | FswMode::Abort => CommandFrame::SAFE,
            FswMode::Ignition => CommandFrame {
                engine_on: true,
                throttle: THROTTLE_DESIGN,
                gimbal_pitch_rad: 0.0,
                gimbal_yaw_rad: 0.0,
            },
            FswMode::LandingBurn => self.burn_command(&s, mass, drag, p_a),
        };
        self.cmd_prev = cmd;

        let expected = p.thrust(level_prev, p_a);
        self.est = Some(self.nav.estimate_at(t));
        self.debug = FswDebug {
            pos_sigma_m: s.pos_sigma,
            vel_sigma_mps: s.vel_sigma,
            att_sigma_rad: s.att_sigma,
            h_stop_m: h_stop,
            k_cal: self.drag_cal.k_cal,
            thrust_ratio: if expected > 0.0 {
                thrust_acc * mass / expected
            } else {
                f64::NAN
            },
            nav_rejects: self.nav.rejects(),
        };
        cmd
    }

    fn status(&self) -> FswStatus {
        FswStatus {
            mode: self.modes.mode(),
            fault_code: self.fault_code,
        }
    }

    fn estimate(&self) -> Option<NavEstimate> {
        self.est
    }

    fn debug(&self) -> FswDebug {
        self.debug
    }
}
