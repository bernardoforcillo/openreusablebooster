//! Complete flight software: navigation, guidance, control and modes.
//!
//! With the `Rtls` mission profile, `step` hands the whole cycle to
//! `step_rtls` (module `rtls`) as its first statement; the pipeline below is
//! the `Landing` (M1) one, unchanged.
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
//! 4. drag every cycle (body, calibrated in flight only while coasting,
//!    plus the landing gear at the position of the last gear report);
//! 5. the design stop prediction that decides the ignition;
//! 6. thrust detection from the measured axial specific force minus drag,
//!    the filtered measured / expected thrust ratio and, in `LandingBurn`
//!    only, the touchdown detector on the excess of the measured axial
//!    specific force over drag plus expected thrust (`touchdown`);
//! 7. the fault monitors (`fdir`), with the mode in force during the step;
//! 8. the mode update with the latched fault code and the contact flag; on
//!    entering `Touchdown` the fault monitor is frozen (no new bit);
//! 9. the command of the new mode (a mode change acts in the same cycle, so
//!    a fault detected in a step already gets the safe command), with the
//!    landing gear command of the latched deploy logic (`gear`) in every
//!    mode.
//!
//! Navigation and fault monitors keep running in every mode, Abort included.
//! No allocation.
//!
//! Height reference: the vehicle lands on its base point, the foot plane,
//! `foot_offset_m` below the nozzle exit; the radar stays at the nozzle.
//! The foot plane is `cg_x + foot_offset_m` behind the CG. Guidance, the
//! ignition predictor, the gear deploy logic, the touchdown detector, the
//! mode transitions and the fault monitors use the base height
//! `h = h_cg − (cg_x(prop_est) + foot_offset_m)·(x_b · up)`
//! (`NavState::base_altitude`), so the landing target `h = 0` stops the CG
//! at `(cg_x + foot_offset_m)·cos(tilt)` above the pad. The atmosphere is
//! sampled at the CG.

use crate::config::{FswConfig, LateralLaw, VehicleParams};
use crate::control::AttitudeController;
use crate::engine::ThrottleModel;
use crate::env::atmosphere;
use crate::fdir::{CycleCheck, FaultMonitor, THRUST_TRANSITION_BLANK_S, ThrustRatioFilter};
use crate::gear::GearLogic;
use crate::guidance::drag::{DragCalibrator, drag_accel, gear_drag_accel};
use crate::guidance::lateral::{CascadeLateral, LateralGuidance, ZemZevLateral, thrust_direction};
use crate::guidance::predictor::{THROTTLE_DESIGN, ignition_prediction, predict_stop};
use crate::guidance::vertical::{throttle_for, vertical_accel};
use crate::math::Vec3;
use crate::modes::{ModeInputs, ModeManager};
use crate::nav::{NavState, Navigator};
use crate::rtls::RtlsState;
use crate::touchdown::TouchdownDetector;
use msgs::{
    CommandFrame, FlightComputer, FswDebug, FswMode, FswStatus, GearCommand, GearReport,
    MissionProfile, NavEstimate, SensorFrame, TimeNs,
};

/// Thrust is detected when the measured axial specific force, minus drag,
/// exceeds this fraction of the minimum-throttle thrust acceleration.
const THRUST_DETECT_FRACTION: f64 = 0.5;

/// Sigmas of propellant uncertainty added to the estimate in the
/// full-throttle stop prediction (same as `fdir::PROP_SIGMA_LIMIT`).
const PROP_MARGIN_SIGMAS: f64 = crate::fdir::PROP_SIGMA_LIMIT;

/// Flight software of the booster landing.
#[derive(Clone, Debug)]
pub struct GncFsw {
    pub(crate) params: VehicleParams,
    pub(crate) lateral: LateralLaw,
    pub(crate) nav: Navigator,
    pub(crate) engine: ThrottleModel,
    pub(crate) controller: AttitudeController,
    pub(crate) drag_cal: DragCalibrator,
    pub(crate) modes: ModeManager,
    /// Propellant estimate, kg (may go negative: the mass uses `max(0)`).
    pub(crate) prop_est: f64,
    pub(crate) monitor: FaultMonitor,
    pub(crate) thrust_ratio: ThrustRatioFilter,
    /// Propellant estimate sigma at handover, kg.
    pub(crate) sigma_prop: f64,
    /// Thrust expected at the IMU samples of the previous step.
    pub(crate) burning_prev: bool,
    /// Step at which the expected thrust state last changed.
    pub(crate) burn_change_t: Option<TimeNs>,
    /// Step of the ignition command (first step in Ignition).
    pub(crate) ignition_t: Option<TimeNs>,
    /// Landing gear deploy decision (latched).
    pub(crate) gear_logic: GearLogic,
    /// Last gear report received (`SensorFrame::gear`).
    pub(crate) gear_report: Option<GearReport>,
    /// Touchdown detector, run only in `LandingBurn`.
    pub(crate) touchdown: TouchdownDetector,
    /// Command of the previous step.
    pub(crate) cmd_prev: CommandFrame,
    /// Expected throttle at the last step instant.
    pub(crate) level: f64,
    pub(crate) last_t: Option<TimeNs>,
    pub(crate) est: Option<NavEstimate>,
    pub(crate) debug: FswDebug,
    /// RTLS pipeline state (`Rtls` profile only; `None` in `Landing`).
    pub(crate) rtls: Option<RtlsState>,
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
            monitor: FaultMonitor::new(&cfg),
            thrust_ratio: ThrustRatioFilter::new(),
            sigma_prop: cfg.init.sigma_prop_kg,
            burning_prev: false,
            burn_change_t: None,
            ignition_t: None,
            gear_logic: GearLogic::new(),
            gear_report: None,
            touchdown: TouchdownDetector::new(),
            cmd_prev: CommandFrame::SAFE,
            level: 0.0,
            last_t: None,
            est: None,
            debug: FswDebug::default(),
            rtls: (cfg.mission.profile == MissionProfile::Rtls).then(|| RtlsState::new(&cfg)),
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
        // Base height: guidance brings the base point to the pad.
        let (h, v_d) = (s.base_altitude, -s.vel.z);
        let g_up = libm::fabs(self.nav.pad().gravity_enu(s.pos).dot(up));
        let f_up = vertical_accel(h, v_d) + g_up - drag;
        let (r_h, v_h) = ([s.pos.x, s.pos.y], [s.vel.x, s.vel.y]);
        let a_h = match self.lateral {
            LateralLaw::Cascade => CascadeLateral.accel(r_h, v_h, h, v_d),
            LateralLaw::ZemZev => ZemZevLateral.accel(r_h, v_h, h, v_d),
        };
        let t_max = p.thrust(p.max_throttle, p_a);
        let speed = s.vel.norm();
        let q_dyn = 0.5 * atmosphere(s.altitude).density * speed * speed;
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
            // Set by `step` from the gear logic.
            gear: GearCommand::Stow,
            ..CommandFrame::SAFE
        }
    }
}

impl FlightComputer for GncFsw {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        if self.rtls.is_some() {
            return self.step_rtls(t, sensors);
        }
        let p = self.params;
        let dt = self.last_t.map_or(0.0, |prev| t.secs_since(prev).max(0.0));
        self.last_t = Some(t);

        // 1. Expected throttle.
        let level_prev = self.level;
        self.level = self
            .engine
            .update(self.cmd_prev.engine_on, self.cmd_prev.throttle, dt);
        // The IMU samples of this step are one cycle old: thrust is expected
        // at them with `level_prev`. Its transitions (ignition at minimum
        // throttle, shutdown) blank the IMU noise test.
        let burning = level_prev > 0.0;
        if burning != self.burning_prev {
            self.burning_prev = burning;
            self.burn_change_t = Some(t);
        }
        let blank = self
            .burn_change_t
            .is_some_and(|tc| t.secs_since(tc) < THRUST_TRANSITION_BLANK_S);
        self.nav.set_burning(burning);
        // CG offset for the radar model and the base height, from the
        // propellant estimate of the previous step.
        self.nav.set_cg_x(p.mass_props(self.prop_est.max(0.0)).cg_x);

        // 2. Navigation (every sample also goes to the monitors), then the
        //    state at the step instant.
        let mut imu_used = false;
        if let Some(s) = &sensors.imu {
            let r = self.nav.on_imu(s);
            self.monitor.on_imu(s, &r, blank, burning);
            imu_used = r.used;
        }
        if let Some(g) = &sensors.gnss {
            let r = self.nav.on_gnss(g);
            self.monitor.on_gnss(g, &r);
        }
        if let Some(r) = &sensors.radar {
            let rep = self.nav.on_radar(r);
            self.monitor.on_radar(r, &rep);
        }
        if let Some(g) = sensors.gear {
            self.gear_report = Some(g);
        }
        let s = self.nav.state_at(t);
        // Base height above the pad: the landing target is h = 0.
        let (h, v_d) = (s.base_altitude, -s.vel.z);
        let atmo = atmosphere(s.altitude);
        let p_a = atmo.pressure;

        // 3. Propellant and mass.
        self.prop_est -= p.mdot(self.level) * dt;
        let prop = self.prop_est.max(0.0);
        let mass = p.mass_props(prop).mass;

        // 4. Drag: body (calibrated) plus the landing gear at the reported
        //    position, so the thrust estimate stays unbiased while the legs
        //    deploy. The calibrator compares the measurement, minus the gear
        //    drag, with the body model at k_cal = 1, and only learns from a
        //    fresh IMU sample while coasting.
        let speed = s.vel.norm();
        let gear_pos = self.gear_report.map_or(0.0, |g| g.position);
        let drag_gear = gear_drag_accel(&p, &atmo, speed, mass, gear_pos);
        let drag = drag_accel(&p, &atmo, speed, mass, self.drag_cal.k_cal) + drag_gear;
        if self.modes.mode() == FswMode::Coast && imu_used {
            let drag_model = drag_accel(&p, &atmo, speed, mass, 1.0);
            self.drag_cal
                .update(libm::fabs(s.f_body.x) - drag_gear, drag_model);
        }

        // 5. Ignition prediction.
        let h_stop = ignition_prediction(&p, h, v_d, mass, prop, self.drag_cal.k_cal).h_stop;

        // 6. Thrust detection: drag also pushes along +x in the engine-first
        //    descent, and alone exceeds the threshold at high speed.
        let thrust_acc = s.f_body.x - drag;
        let min_thrust = p.thrust(p.min_throttle, p_a);
        let thrust_detected = thrust_acc > THRUST_DETECT_FRACTION * min_thrust / mass;
        let expected = p.thrust(level_prev, p_a);
        let thrust_ratio = self.thrust_ratio.update(thrust_acc * mass, expected, dt);
        // Touchdown: the legs push on top of drag and the expected thrust.
        let mode_now = self.modes.mode();
        let excess = thrust_acc - expected / mass;
        let contact = if mode_now == FswMode::LandingBurn {
            self.touchdown.update(h, excess, imu_used)
        } else {
            self.touchdown = TouchdownDetector::new();
            false
        };

        // 7. Fault monitors, with the mode in force during this step.
        let burn_mode = matches!(mode_now, FswMode::Ignition | FswMode::LandingBurn);
        // Full-throttle stop prediction, only where it is checked. The
        // propellant is the estimate plus its 3σ uncertainty: an estimate at
        // zero alone must not abort (the propellant monitor covers it).
        let h_stop_full = if burn_mode {
            let prop_hi = prop + PROP_MARGIN_SIGMAS * self.sigma_prop;
            predict_stop(
                &p,
                h,
                v_d,
                mass,
                prop_hi,
                p.max_throttle,
                self.drag_cal.k_cal,
                false,
            )
            .h_stop
        } else {
            f64::NAN
        };
        let nav_healthy = self.nav.healthy();
        self.monitor.on_cycle(&CycleCheck {
            now: t,
            mode: mode_now,
            since_ignition_s: self.ignition_t.map(|ti| t.secs_since(ti)),
            thrust_ratio,
            thrust_detected,
            h_stop_full,
            prop_est: self.prop_est,
            nav_healthy,
            altitude: h,
        });

        // 8. Modes.
        let mode = self.modes.update(&ModeInputs {
            nav_healthy,
            fault_code: self.monitor.code(),
            h,
            v_d,
            h_stop_design: h_stop,
            thrust_detected,
            contact,
        });

        if mode == FswMode::Ignition && self.ignition_t.is_none() {
            self.ignition_t = Some(t);
        }
        if mode == FswMode::Touchdown {
            self.monitor.freeze();
        }

        // 9. Command.
        let gear = self.gear_logic.update(mode, h, v_d, self.gear_report);
        let cmd = match mode {
            FswMode::Coast | FswMode::Touchdown | FswMode::Abort => CommandFrame {
                gear,
                ..CommandFrame::SAFE
            },
            FswMode::Ignition => CommandFrame {
                engine_on: true,
                throttle: THROTTLE_DESIGN,
                gimbal_pitch_rad: 0.0,
                gimbal_yaw_rad: 0.0,
                gear,
                ..CommandFrame::SAFE
            },
            FswMode::LandingBurn => CommandFrame {
                gear,
                ..self.burn_command(&s, mass, drag, p_a)
            },
            // RTLS modes: unreachable in the `Landing` profile, whose mode
            // manager never leaves the M1 modes.
            FswMode::Separation
            | FswMode::Flip
            | FswMode::Boostback
            | FswMode::BallisticCoast
            | FswMode::EntryBurn
            | FswMode::AeroDescent => CommandFrame {
                gear,
                ..CommandFrame::SAFE
            },
        };
        self.cmd_prev = cmd;

        self.est = Some(self.nav.estimate_at(t));
        self.debug = FswDebug {
            pos_sigma_m: s.pos_sigma,
            vel_sigma_mps: s.vel_sigma,
            att_sigma_rad: s.att_sigma,
            h_stop_m: h_stop,
            k_cal: self.drag_cal.k_cal,
            thrust_ratio,
            nav_rejects: self.nav.rejects(),
            ..FswDebug::default()
        };
        cmd
    }

    fn status(&self) -> FswStatus {
        FswStatus {
            mode: self
                .rtls
                .as_ref()
                .map_or(self.modes.mode(), RtlsState::mode),
            fault_code: self.monitor.code(),
        }
    }

    fn estimate(&self) -> Option<NavEstimate> {
        self.est
    }

    fn debug(&self) -> FswDebug {
        self.debug
    }
}
