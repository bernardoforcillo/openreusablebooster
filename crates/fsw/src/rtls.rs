//! RTLS pipeline of the GNC FSW: `GncFsw::step_rtls`.
//!
//! `GncFsw::step` hands every cycle to `GncFsw::step_rtls` when the mission
//! profile is `Rtls`. One cycle runs, in order:
//!
//! 1. the engine cluster model ([`ClusterModel`]) advances with the previous
//!    command; the levels of the previous step instant are the thrust
//!    expected at this step's IMU samples (one cycle old, as M1). A change of
//!    burning state or of the lit engine count blanks the IMU noise test, and
//!    a change of the lit count while burning marks a specific-force step in
//!    the navigation filter;
//! 2. navigation and the sensor monitors, as M1; the fin reports are kept;
//! 3. propellant (`mdot_set` of the lit engines) and the RCS gas estimate
//!    (the previous valve mask);
//! 4. air data from the navigation state (no wind estimate: `v_air = vel`):
//!    dynamic pressure, Mach, angle of attack (180 deg engine-first) and the
//!    total axial drag `k_cal (ca0 S + deploy 4 A_fin) q cos(aoa)`; `k_cal`
//!    learns only with the engines off, `q >= 1 kPa`, a quiet RCS and
//!    `aoa >= 170 deg`, against the total model;
//! 5. the branch latch (aero or vacuum) at the first healthy Separation
//!    cycle;
//! 6. every `PRED_PERIOD_CYCLES` cycles, the predictions: unpowered (entry
//!    start rule), targeting (the flown entry burn while it is ahead or
//!    running) and, inside the commit window or for the aero-branch
//!    Separation decision, reach;
//! 7. the commit and divert latches and the target, the last healthy
//!    attitude for the abort trim, and the guidance of the mode in force
//!    (attitude target, boostback cutoff);
//! 8. thrust detection and the thrust ratio of the expected engine set, with
//!    the aoa-aware drag;
//! 9. the fault monitors (`set_quiet`, `on_rtls_cycle`, and `on_cycle` for
//!    the landing-burn monitors);
//! 10. the RTLS mode update;
//! 11. the command of the new mode (at the first Ignition cycle the landing
//!     target is latched, [`landing_target`]; in BallisticCoast below
//!     `Q_AERO_PA` the fins fly the check pattern [`fin_check`]);
//! 12. the debug channel.
//!
//! Attitude actuators: the grid fins are commanded deployed in every mode;
//! they track the mode's attitude target whenever `q >= Q_AERO_PA` (with the
//! aerodynamic moment at the target attitude fed forward, `aero_moment_ff`),
//! and the RCS tracks it whenever `q < Q_AERO_PA`. In the burns the gimbal
//! (on the centre engine only) points the thrust and the RCS only holds roll. An
//! `ENGINE_OUT` drops the engine set to `ENGINES_CENTRE` for the rest of the
//! flight.

use crate::config::{
    ENGINES_CENTRE, ENGINES_THREE, FinParams, FswConfig, MissionConfig, RcsParams, VehicleParams,
};
use crate::engine::{ClusterLevels, ClusterModel};
use crate::env::{G0, atmosphere};
use crate::fdir::{CycleCheck, PROP_SIGMA_LIMIT, RtlsCycleCheck, THRUST_TRANSITION_BLANK_S};
use crate::fins::{FinLawInputs, abort_trim, fin_command};
use crate::gnc::GncFsw;
use crate::guidance::boostback::{boostback_command, retro_boostback_command};
use crate::guidance::drag::{fin_drag_area, gear_drag_accel};
use crate::guidance::entry::{EntrySteerInputs, entry_steer_direction};
use crate::guidance::glide::{GlideInputs, glide_attitude};
use crate::guidance::impact::{
    ArcOptions, ArcPrediction, ArcState, EntryModel, GlideModel, predict_arc, reach_m,
};
use crate::guidance::lateral::{
    BlendInputs, CascadeLateral, LateralGuidance, thrust_direction_blended,
};
use crate::guidance::predictor::{
    StopQuery, THROTTLE_DESIGN, ignition_prediction_q, predict_stop_q,
};
use crate::guidance::vertical::{throttle_for, vertical_accel};
use crate::math::{Quat, Vec3};
use crate::modes_rtls::{
    CommitInputs, RtlsModeInputs, RtlsModeManager, aero_branch, commit_ok, divert_on_fault,
    is_nav_class, land_need_kg, select_target,
};
use crate::nav::{NavState, UpdateReport};
use crate::rcs::{AxisMap, RcsController, RcsLimits, axis_map, mask_torque, pointing_error_b};
use crate::rtls_consts::{
    ABORT_FIN_TRIM_RAD, COAST_DEADBAND_RAD, ENTRY_MIN_ALT_M, ENTRY_STEER_MAX_RAD, ENTRY_THROTTLE,
    FIN_CHECK_HALF_PERIOD_CYCLES, FIN_CHECK_RAD, FLIP_OMEGA_MAX, GLIDE_DELTA_MAX_RAD,
    HEAT_ENTRY_START_W_M2, HOLD_DEADBAND_RAD, HOLD_OMEGA_MAX, IMU_NOISE_MAX_Q_PA, LAND_LAT_REACH_M,
    NAV_CLASS, PRED_PERIOD_CYCLES, Q_AERO_PA, Q_ENTRY_START_PA, Q_FLIP_MAX_PA, QUIET_RCS_S,
    REACH_GLIDE_MIN_ALT_M, V_ATT_MIN_MPS,
};
use crate::touchdown::TouchdownDetector;
use msgs::{CommandFrame, FinReport, FswDebug, FswMode, GearCommand, SensorFrame, TimeNs, fault};

/// Thrust is detected when the measured axial specific force, minus drag,
/// exceeds this fraction of one engine's minimum-throttle thrust
/// acceleration (as M1).
const THRUST_DETECT_FRACTION: f64 = 0.5;

/// `k_cal` learns only at or above this dynamic pressure, Pa.
const CAL_MIN_Q_PA: f64 = 1000.0;

/// `k_cal` learns only at or above this angle of attack, rad (170 deg).
const CAL_MIN_AOA_RAD: f64 = 170.0 * core::f64::consts::PI / 180.0;

/// Number of grid fins.
const N_FINS: usize = msgs::N_GRID_FINS;

/// Roll (xx) moment of inertia estimate about the body axis, kg m^2: the dry
/// mass as a thin shell at the tank radius plus the propellant as a solid
/// cylinder, `(dry + prop/2) r^2`. The FSW vehicle data have no roll
/// inertia; this estimate only scales the roll rate damping of the fins and
/// the expected RCS roll response (`vehicles/booster.toml` has 60 000 kg m^2
/// dry, against 74 300 here).
pub fn roll_inertia(p: &VehicleParams, prop: f64) -> f64 {
    let r2 = p.tank_radius * p.tank_radius;
    (p.dry_mass + 0.5 * prop.max(0.0)) * r2
}

/// Horizontal input of the landing-burn lateral law: the position relative
/// to the selected target, `pos_en - target` (pad ENU, m), not to the pad
/// origin.
pub fn landing_lateral_input(pos: Vec3, target: [f64; 2]) -> [f64; 2] {
    [pos.x - target[0], pos.y - target[1]]
}

/// On-board model of the grid-fin actuators driven by the FSW commands: the
/// simulator's law (exact first-order step, then the rate limit, then the
/// angle limit; a non-finite command holds the fin). `FIN_FAULT` compares it
/// with the fin reports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinModel {
    max_rad: f64,
    rate_rad_s: f64,
    tau_s: f64,
    angle: [f64; N_FINS],
}

impl FinModel {
    pub fn new(f: &FinParams) -> Self {
        FinModel {
            max_rad: f.max_rad.max(0.0),
            rate_rad_s: f.rate_rad_s.max(0.0),
            tau_s: f.tau_s,
            angle: [0.0; N_FINS],
        }
    }

    /// Modelled deflections, rad.
    pub fn angles(&self) -> [f64; N_FINS] {
        self.angle
    }

    /// Advances by `dt` seconds towards `cmd` (rad) and returns the
    /// deflections.
    pub fn update(&mut self, cmd: [f64; N_FINS], dt: f64) -> [f64; N_FINS] {
        let dt = dt.max(0.0);
        let k = if self.tau_s > 0.0 {
            1.0 - libm::exp(-dt / self.tau_s)
        } else {
            1.0
        };
        let max_step = self.rate_rad_s * dt;
        for (a, c) in self.angle.iter_mut().zip(cmd) {
            if !c.is_finite() {
                continue;
            }
            let step = ((c - *a) * k).clamp(-max_step, max_step);
            *a = (*a + step).clamp(-self.max_rad, self.max_rad);
        }
        self.angle
    }
}

/// State of the RTLS pipeline (one per `GncFsw` flying the `Rtls` profile).
#[derive(Clone, Debug)]
pub struct RtlsState {
    mission: MissionConfig,
    cluster: ClusterModel,
    /// Cluster levels at the last step instant.
    levels: ClusterLevels,
    /// Cluster levels at the previous step instant (this step's IMU samples).
    levels_imu: ClusterLevels,
    /// Ambient pressure of the last cycle, Pa.
    p_amb: f64,
    /// Mass estimate of the last cycle, kg.
    mass: f64,
    modes: RtlsModeManager,
    /// Instant of the last mode change (or of the first cycle).
    mode_since: Option<TimeNs>,
    /// Branch latched at the first healthy Separation cycle (true: aero).
    aero_branch: Option<bool>,
    rcs: RcsController,
    /// RCS gas estimate, kg.
    rcs_gas_kg: f64,
    /// Last cycle with an RCS valve commanded open.
    last_rcs_t: Option<TimeNs>,
    fin_model: Option<FinModel>,
    /// Last fin report received.
    fin_report: Option<FinReport>,
    /// FSW cycle counter (predictions every `PRED_PERIOD_CYCLES`).
    cycle: u32,
    unpowered: Option<ArcPrediction>,
    targeting: Option<ArcPrediction>,
    /// The targeting prediction includes the flown entry burn.
    entry_in_targeting: bool,
    /// Reach of the last reach prediction, m (NaN when none or failed).
    reach: f64,
    committed: bool,
    diverted: bool,
    /// `ENGINE_OUT` latched: only the centre engine from then on.
    centre_only: bool,
    /// Body x at the first cycle: the vacuum-branch Separation hold.
    hold_x: Option<Vec3>,
    /// Attitude of the last cycle with healthy navigation and no NAV-class
    /// fault.
    q_healthy: Option<Quat>,
    /// Fin deflections held in Abort.
    abort_fins: [f64; N_FINS],
    /// Direction of the first miss of the boostback.
    bb_along0: Option<[f64; 2]>,
    /// Landing-burn target latched at Ignition (see [`landing_target`]).
    land_target: Option<[f64; 2]>,
    /// Body rate and instant of the last used IMU sample.
    omega_prev: Option<(TimeNs, Vec3)>,
}

impl RtlsState {
    pub fn new(cfg: &FswConfig) -> Self {
        let p = &cfg.vehicle;
        RtlsState {
            mission: cfg.mission,
            cluster: ClusterModel::new(p),
            levels: IDLE,
            levels_imu: IDLE,
            p_amb: 0.0,
            mass: p.mass_props(cfg.init.prop_mass_kg).mass,
            modes: RtlsModeManager::new(),
            mode_since: None,
            aero_branch: None,
            rcs: RcsController::new(),
            rcs_gas_kg: p.rcs.map_or(0.0, |r| r.gas_kg),
            last_rcs_t: None,
            fin_model: p.fins.as_ref().map(FinModel::new),
            fin_report: None,
            cycle: 0,
            unpowered: None,
            targeting: None,
            entry_in_targeting: false,
            reach: f64::NAN,
            committed: false,
            diverted: false,
            centre_only: false,
            hold_x: None,
            q_healthy: None,
            abort_fins: [0.0; N_FINS],
            bb_along0: None,
            land_target: None,
            omega_prev: None,
        }
    }

    /// RTLS mode in force.
    pub fn mode(&self) -> FswMode {
        self.modes.mode()
    }
}

/// No engine lit.
const IDLE: ClusterLevels = ClusterLevels {
    sum_level: 0.0,
    lit_mask: 0,
    n_lit: 0,
    centre_level: 0.0,
};

/// Thrust of the lit engines of `l` at the ambient pressure `p_amb`, N (the
/// thrust is linear in the level, so the mean level gives the sum).
fn set_thrust(p: &VehicleParams, l: &ClusterLevels, p_amb: f64) -> f64 {
    if l.n_lit == 0 {
        return 0.0;
    }
    p.thrust_set(l.sum_level / f64::from(l.n_lit), p_amb, l.n_lit)
}

/// Propellant flow of the lit engines of `l`, kg/s.
fn set_mdot(p: &VehicleParams, l: &ClusterLevels) -> f64 {
    if l.n_lit == 0 {
        return 0.0;
    }
    p.mdot_set(l.sum_level / f64::from(l.n_lit), l.n_lit)
}

/// Gas flow of the RCS valves open in `mask`, kg/s.
fn rcs_flow(p: &VehicleParams, mask: u8) -> f64 {
    let Some(r) = &p.rcs else {
        return 0.0;
    };
    let n = r.count.min(msgs::MAX_RCS_THRUSTERS);
    let thrust: f64 = (0..n)
        .filter(|j| mask & (1u8 << j) != 0)
        .map(|j| r.thrusters[j].thrust_n)
        .sum();
    thrust / (r.isp_s * G0)
}

/// Target of the landing burn, latched at Ignition, pad ENU m. `here` is the
/// predicted impact (or, without a finite one, the position) and `target`
/// the selected target ([`select_target`]):
/// - diverted: the sea point, always: after a fault the burn spends its
///   authority moving away from the pad, even when `here` is near it;
/// - `here` within the landing burn's lateral authority `LAND_LAT_REACH_M`
///   of `target`: `target`;
/// - committed (target: the pad) and out of reach: `here` (chasing the pad
///   out of reach would only tilt the burn and the engine-first attitude);
/// - uncommitted (target: the sea point) and out of reach: `here` only when
///   it is farther than `LAND_LAT_REACH_M` from the pad, otherwise the sea
///   point (an uncommitted flight never settles for a point near the pad).
pub fn landing_target(
    committed: bool,
    diverted: bool,
    sea_en: [f64; 2],
    impact: [f64; 2],
    pos: Vec3,
) -> [f64; 2] {
    let target = select_target(committed, diverted, sea_en);
    if diverted {
        return target;
    }
    let here = if impact[0].is_finite() && impact[1].is_finite() {
        impact
    } else {
        [pos.x, pos.y]
    };
    let off = libm::hypot(here[0] - target[0], here[1] - target[1]);
    if off <= LAND_LAT_REACH_M || !off.is_finite() {
        return target;
    }
    if committed || libm::hypot(here[0], here[1]) > LAND_LAT_REACH_M {
        here
    } else {
        target
    }
}

/// Coast fin check: the torque- and force-free pattern `s·(d, -d, d, -d)`,
/// `d = FIN_CHECK_RAD`, with `s` alternating every
/// `FIN_CHECK_HALF_PERIOD_CYCLES` FSW cycles.
pub fn fin_check(cycle: u32) -> [f64; N_FINS] {
    let s = if (cycle / FIN_CHECK_HALF_PERIOD_CYCLES).is_multiple_of(2) {
        FIN_CHECK_RAD
    } else {
        -FIN_CHECK_RAD
    };
    [s, -s, s, -s]
}

/// Pre-ignition RTLS modes: the predictions run and a fault diverts.
fn pre_ignition(mode: FswMode) -> bool {
    use FswMode::{AeroDescent, BallisticCoast, Boostback, EntryBurn, Flip, Separation};
    matches!(
        mode,
        Separation | Flip | Boostback | BallisticCoast | EntryBurn | AeroDescent
    )
}

/// The prediction exceeds an entry-burn start threshold.
fn peak_high(p: &ArcPrediction) -> bool {
    p.q_peak_pa > Q_ENTRY_START_PA || p.heat_peak_w_m2 > HEAT_ENTRY_START_W_M2
}

/// Angle between two directions, rad (NaN for a null or non-finite one).
fn angle_between(a: Vec3, b: Vec3) -> f64 {
    let n = a.norm() * b.norm();
    if !(n > 0.0 && n.is_finite()) {
        return f64::NAN;
    }
    libm::acos((a.dot(b) / n).clamp(-1.0, 1.0))
}

/// Unit horizontal direction from `from` to `to` (E, N); zeros when they
/// coincide or a value is not finite.
fn direction_en(from: [f64; 2], to: [f64; 2]) -> [f64; 2] {
    let d = [to[0] - from[0], to[1] - from[1]];
    let n = libm::hypot(d[0], d[1]);
    if n > 0.0 && n.is_finite() {
        [d[0] / n, d[1] / n]
    } else {
        [0.0, 0.0]
    }
}

/// Angular acceleration of one firing about each body axis (the smaller of
/// the two signs), rad/s^2.
fn axis_alpha(rp: &RcsParams, map: &AxisMap, cg_x: f64, inertia: Vec3) -> Vec3 {
    let inertia = inertia.to_array();
    let mut a = [0.0; 3];
    for (k, out) in a.iter_mut().enumerate() {
        let pos = libm::fabs(mask_torque(rp, map.pos[k], cg_x).to_array()[k]);
        let neg = libm::fabs(mask_torque(rp, map.neg[k], cg_x).to_array()[k]);
        *out = pos.min(neg) / inertia[k];
    }
    Vec3::from_array(a)
}

/// Largest commanded tilt from `-v_hat` that the fin feed-forward models (the
/// linear normal-force slope), rad (20 deg).
const FF_TILT_MAX_RAD: f64 = 20.0 * core::f64::consts::PI / 180.0;

/// Aerodynamic moment about the CG at the commanded attitude `x_cmd` (ENU), in
/// the body axes of the current attitude, N m: the engine-first restoring
/// moment `q S cn_slope_180 (xcp_180 - cg_x) (x_cmd × -v̂)`, which turns the
/// nose back to `-v̂`. The fin law cancels it, so the fins hold a commanded
/// tilt (the glide angle, a landing-burn tilt) instead of only a share of it.
/// Zero unless the flow is engine-first (`sigma > 0`) and `x_cmd` is within
/// `FF_TILT_MAX_RAD` of `-v̂`, or for a bad input.
fn aero_moment_ff(p: &VehicleParams, c: &Cycle, x_cmd: Vec3) -> Vec3 {
    let s = &c.s;
    if !(c.speed > 0.0 && c.speed.is_finite() && c.sigma > 0.0 && c.q.is_finite()) {
        return Vec3::ZERO;
    }
    let retro = -s.vel.scale(1.0 / c.speed);
    let x = x_cmd.normalized();
    let tilt = x.cross(retro);
    let modelled = x.dot(retro) >= libm::cos(FF_TILT_MAX_RAD);
    if !modelled {
        return Vec3::ZERO;
    }
    let k = c.q * p.ref_area * p.cn_slope_180 * (p.xcp_180_m - c.cg_x);
    let m = s.q_nb.conj().rotate(tilt.scale(k));
    if m.x.is_finite() && m.y.is_finite() && m.z.is_finite() {
        m
    } else {
        Vec3::ZERO
    }
}

/// Per-cycle flight data shared by the guidance and the commands.
#[derive(Clone, Copy, Debug)]
struct Cycle {
    s: NavState,
    /// Base height and descent speed (M1 rules), m and m/s.
    h: f64,
    v_d: f64,
    p_amb: f64,
    mass: f64,
    cg_x: f64,
    /// Moments of inertia about the body axes, kg m^2.
    inertia: Vec3,
    speed: f64,
    q: f64,
    mach: f64,
    sigma: f64,
    /// `k_cal`-scaled total axial coefficient (body plus fins).
    ca_total: f64,
    /// Total axial drag deceleration (magnitude), m/s^2.
    drag: f64,
    /// Coast and descent attitude target: `-v_hat_air`, or local up below
    /// `V_ATT_MIN_MPS`.
    coast_x: Vec3,
    target: [f64; 2],
    /// Targeting impact minus the target (E, N), m.
    miss: [f64; 2],
    /// Time to the targeting impact, s.
    t_impact: f64,
    /// Velocity change left in the entry burn of the targeting prediction.
    entry_dv: f64,
}

/// Guidance of one mode: the attitude target and, in a burn, the engines.
#[derive(Clone, Copy, Debug)]
struct Guide {
    /// Body +x (and thrust) target in pad ENU.
    x_cmd: Vec3,
    /// Engine set and throttle of a burn.
    burn: Option<(u16, f64)>,
    /// RCS limits of the attitude target (`None`: roll hold only).
    rcs: Option<RcsLimits>,
    /// The boostback must stop.
    cutoff: bool,
    /// Velocity change still to be gained, m/s (NaN outside the burns).
    dv_go: f64,
}

impl GncFsw {
    /// One RTLS cycle (see the module documentation).
    pub(crate) fn step_rtls(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        let Some(mut r) = self.rtls.take() else {
            return CommandFrame::SAFE;
        };
        let cmd = self.rtls_cycle(&mut r, t, sensors);
        self.rtls = Some(r);
        cmd
    }

    fn rtls_cycle(&mut self, r: &mut RtlsState, t: TimeNs, sensors: &SensorFrame) -> CommandFrame {
        let p = self.params;
        let dt = self.last_t.map_or(0.0, |prev| t.secs_since(prev).max(0.0));
        self.last_t = Some(t);
        let mode_now = r.modes.mode();
        let since = *r.mode_since.get_or_insert(t);
        let prev = self.cmd_prev;

        // 1. Cluster model; the levels of the previous step instant are the
        //    thrust expected at this step's IMU samples.
        let lv_imu = r.levels;
        let lv_imu_prev = r.levels_imu;
        r.levels_imu = lv_imu;
        let lv = r
            .cluster
            .update(prev.engine_on, prev.engine_mask, prev.throttle, dt);
        r.levels = lv;
        let burning = lv_imu.n_lit > 0;
        let set_changed = lv_imu.n_lit != lv_imu_prev.n_lit;
        if burning != self.burning_prev || set_changed {
            self.burning_prev = burning;
            self.burn_change_t = Some(t);
        }
        if burning && lv_imu_prev.n_lit > 0 && set_changed {
            let df =
                (set_thrust(&p, &lv_imu, r.p_amb) - set_thrust(&p, &lv_imu_prev, r.p_amb)) / r.mass;
            self.nav.mark_thrust_step(df);
        }
        let blank = self
            .burn_change_t
            .is_some_and(|tc| t.secs_since(tc) < THRUST_TRANSITION_BLANK_S);
        self.nav.set_burning(burning);
        self.nav.set_cg_x(p.mass_props(self.prop_est.max(0.0)).cg_x);

        // 2. Navigation and sensor monitors.
        let mut imu_used = false;
        if let Some(smp) = &sensors.imu {
            let rep = self.nav.on_imu(smp);
            self.monitor.on_imu(smp, &rep, blank, burning);
            imu_used = rep.used;
        }
        if let Some(g) = &sensors.gnss {
            // The filter brings a fix back to its measurement instant with
            // the current acceleration. A fix measured before the last thrust
            // step (ignition, cutoff, engine-set change) and received after
            // it would be brought back across the step: with three engines
            // that is a 1.6 m/s velocity error at the 50 ms GNSS latency (a
            // GNSS NIS of about 1000 at the entry-burn ignition). Such a fix
            // is left out of the filter; the monitors still count it as
            // received (timeout and stuck checks), without a NIS.
            let across_step = self.burn_change_t.is_some_and(|tc| g.t < tc);
            let rep = if across_step {
                UpdateReport::default()
            } else {
                self.nav.on_gnss(g)
            };
            self.monitor.on_gnss(g, &rep);
        }
        if let Some(rad) = &sensors.radar {
            let rep = self.nav.on_radar(rad);
            self.monitor.on_radar(rad, &rep);
        }
        if let Some(g) = sensors.gear {
            self.gear_report = Some(g);
        }
        if let Some(f) = sensors.fins {
            r.fin_report = Some(f);
        }
        let s = self.nav.state_at(t);
        let (h, v_d) = (s.base_altitude, -s.vel.z);
        let atmo = atmosphere(s.altitude);
        let p_amb = atmo.pressure;
        r.p_amb = p_amb;

        // 3. Propellant, mass and RCS gas.
        self.prop_est -= set_mdot(&p, &lv) * dt;
        r.rcs_gas_kg -= rcs_flow(&p, prev.rcs_mask) * dt;
        let prop = self.prop_est.max(0.0);
        let mp = p.mass_props(prop);
        let mass = mp.mass;
        r.mass = mass;

        // 4. Air data (no wind estimate).
        let v_air = s.vel;
        let speed = v_air.norm();
        let q = 0.5 * atmo.density * speed * speed;
        let mach = speed / atmo.speed_of_sound;
        let cos_aoa = if speed > 0.0 && speed.is_finite() {
            (s.q_nb.conj().rotate(v_air).x / speed).clamp(-1.0, 1.0)
        } else {
            f64::NAN
        };
        let aoa = libm::acos(cos_aoa);
        let sigma = -cos_aoa;
        let deploy = r.fin_report.map_or(0.0, |f| f.deploy);
        let fin_area = fin_drag_area(&p, deploy);
        let area = p.ca0_at(mach) * p.ref_area + fin_area;
        let gear_pos = self.gear_report.map_or(0.0, |g| g.position);
        let drag_gear = gear_drag_accel(&p, &atmo, speed, mass, gear_pos);
        let quiet_rcs = prev.rcs_mask == 0
            && r.last_rcs_t
                .is_none_or(|t0| t.secs_since(t0) >= QUIET_RCS_S);
        let engines_off = lv.n_lit == 0 && lv_imu.n_lit == 0;
        if engines_off && imu_used && q >= CAL_MIN_Q_PA && quiet_rcs && aoa >= CAL_MIN_AOA_RAD {
            // One k_cal for the total model (body plus fins).
            let model = area * q * libm::fabs(cos_aoa) / mass;
            self.drag_cal.update(s.f_body.x - drag_gear * sigma, model);
        }
        let k_cal = self.drag_cal.k_cal;
        let ca_total = k_cal * area / p.ref_area;
        let drag = k_cal * area * q / mass + drag_gear;
        // Axial component along +x (positive engine-first).
        let drag_x = drag * sigma;

        // 5. Branch latch.
        let nav_healthy = self.nav.healthy();
        if r.aero_branch.is_none() && mode_now == FswMode::Separation && nav_healthy {
            r.aero_branch = Some(aero_branch(s.altitude, q));
        }
        let aero = r.aero_branch == Some(true);
        let body_x = s.q_nb.rotate(Vec3::new(1.0, 0.0, 0.0));
        let hold_x = *r.hold_x.get_or_insert(body_x);

        // 6. Predictions.
        let code_prev = self.monitor.code();
        let sea = r.mission.target_sea_en_m;
        let mut pred_ok = None;
        if pre_ignition(mode_now) && r.cycle.is_multiple_of(PRED_PERIOD_CYCLES) {
            let target = select_target(r.committed, r.diverted, sea);
            pred_ok = Some(self.rtls_predict(r, &s, mode_now, mass, target));
        }
        r.cycle = r.cycle.wrapping_add(1);

        // 7. Commit, divert, target, guidance of the mode in force.
        let tg = r.targeting;
        let sigma_lo = PROP_SIGMA_LIMIT * self.sigma_prop;
        let entry_prop = match (&tg, r.entry_in_targeting) {
            (Some(p), true) => p.entry_prop_kg,
            _ => 0.0,
        };
        let need = land_need_kg(mass, speed) + entry_prop;
        let impact = tg.map_or([f64::NAN; 2], |p| p.impact_en);
        if !r.committed
            && commit_ok(&CommitInputs {
                mode: mode_now,
                v_up: s.vel.z,
                altitude_m: s.altitude,
                commit_alt_m: r.mission.commit_alt_m,
                nav_healthy,
                fault_code: code_prev,
                pred_ok: tg.is_some_and(|p| p.ok),
                prop_lo_kg: self.prop_est - sigma_lo,
                need_kg: need,
                pad_miss_m: libm::hypot(impact[0], impact[1]),
                reach_m: r.reach,
            })
        {
            r.committed = true;
        }
        if code_prev & !NAV_CLASS != 0 && divert_on_fault(mode_now) {
            r.diverted = true;
        }
        let target = r
            .land_target
            .unwrap_or_else(|| select_target(r.committed, r.diverted, sea));
        if nav_healthy && !is_nav_class(code_prev) {
            r.q_healthy = Some(s.q_nb);
        }
        let pad = self.nav.pad();
        let local_up = pad.vec_to_enu(pad.to_ecef(s.pos)).normalized();
        let coast_x = if speed.is_finite() && speed >= V_ATT_MIN_MPS {
            -v_air.scale(1.0 / speed)
        } else {
            local_up
        };
        let cy = Cycle {
            s,
            h,
            v_d,
            p_amb,
            mass,
            cg_x: mp.cg_x,
            inertia: Vec3::new(roll_inertia(&p, prop), mp.inertia_t, mp.inertia_t),
            speed,
            q,
            mach,
            sigma,
            ca_total,
            drag,
            coast_x,
            target,
            miss: [impact[0] - target[0], impact[1] - target[1]],
            t_impact: tg.map_or(f64::NAN, |p| p.t_impact),
            entry_dv: tg.map_or(f64::NAN, |p| p.entry_dv_mps),
        };
        let guide_now = self.rtls_guide(r, &cy, mode_now, aero, hold_x);
        let att_err = angle_between(body_x, guide_now.x_cmd);

        // 8. Thrust detection and ratio of the expected engine set.
        let expected = set_thrust(&p, &lv_imu, p_amb);
        let thrust_acc = s.f_body.x - drag_x;
        let min_thrust = p.thrust(p.min_throttle, p_amb);
        let thrust_detected = thrust_acc > THRUST_DETECT_FRACTION * min_thrust / mass;
        let thrust_ratio = self.thrust_ratio.update(thrust_acc * mass, expected, dt);
        let contact = if mode_now == FswMode::LandingBurn {
            self.touchdown
                .update(h, thrust_acc - expected / mass, imu_used)
        } else {
            self.touchdown = TouchdownDetector::new();
            false
        };

        // 9. Fault monitors.
        let omega = s.omega_body;
        let imu_t = self.nav.state().t;
        let alpha_meas = match (imu_used, r.omega_prev) {
            (true, Some((t0, w0))) if imu_t.secs_since(t0) > 0.0 => {
                (omega - w0).scale(1.0 / imu_t.secs_since(t0)).to_array()
            }
            _ => [f64::NAN; 3],
        };
        if imu_used {
            r.omega_prev = Some((imu_t, omega));
        }
        // The RCS response is checked only where the RCS beats any
        // aerodynamic moment (q <= Q_FLIP_MAX_PA, Global Constraints).
        let alpha_exp = match &p.rcs {
            Some(rp) if prev.rcs_mask != 0 && q <= Q_FLIP_MAX_PA => {
                let tau = mask_torque(rp, prev.rcs_mask, mp.cg_x);
                [
                    tau.x / cy.inertia.x,
                    tau.y / cy.inertia.y,
                    tau.z / cy.inertia.z,
                ]
            }
            _ => [0.0; 3],
        };
        let fin_cmd_model = match &mut r.fin_model {
            Some(m) => {
                // The fin report of this step is the actuator one cycle ago.
                let at_report = m.angles();
                m.update(prev.fin_deflection_rad, dt);
                at_report
            }
            None => [0.0; N_FINS],
        };
        let bb_cutoff = mode_now == FswMode::Boostback && guide_now.cutoff;
        let bb_cutoff_prop = bb_cutoff.then_some((self.prop_est - sigma_lo, need));
        self.monitor.set_quiet(quiet_rcs && q <= IMU_NOISE_MAX_Q_PA);
        self.monitor.on_rtls_cycle(&RtlsCycleCheck {
            now: t,
            mode: mode_now,
            n_expected: lv_imu.n_lit,
            thrust_ratio,
            thrust_detected,
            rcs_mask: prev.rcs_mask,
            alpha_meas_b: alpha_meas,
            alpha_exp_b: alpha_exp,
            fin_cmd_model,
            fin_report: sensors.fins,
            pred_ok,
            bb_cutoff_prop,
            prop_est: self.prop_est,
            nav_healthy,
            altitude: h,
        });
        let stop_query = |throttle: f64, prop: f64| StopQuery {
            h,
            v_d,
            mass,
            prop,
            throttle,
            k_cal,
            from_ignition: false,
            extra_drag_area_m2: fin_area,
        };
        let burn_mode = matches!(mode_now, FswMode::Ignition | FswMode::LandingBurn);
        let h_stop_full = if burn_mode {
            predict_stop_q(&p, &stop_query(p.max_throttle, prop + sigma_lo)).h_stop
        } else {
            f64::NAN
        };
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
        let code = self.monitor.code();
        if code & fault::ENGINE_OUT != 0 {
            r.centre_only = true;
        }

        // 10. Modes.
        let h_stop = if matches!(
            mode_now,
            FswMode::AeroDescent | FswMode::Ignition | FswMode::LandingBurn
        ) {
            ignition_prediction_q(&p, &stop_query(THROTTLE_DESIGN, prop)).h_stop
        } else {
            f64::NAN
        };
        let un = r.unpowered;
        let mode = r.modes.update(&RtlsModeInputs {
            time_in_mode_s: t.secs_since(since),
            nav_healthy,
            fault_code: code,
            aero_branch: aero,
            altitude_m: s.altitude,
            v_up: s.vel.z,
            h,
            v_d,
            h_stop_design: h_stop,
            thrust_detected,
            contact,
            att_err_rad: att_err,
            omega_rad_s: omega.norm(),
            bb_cutoff,
            q_pa: q,
            q_peak_unpowered_pa: un.map_or(f64::NAN, |p| p.q_peak_pa),
            heat_peak_unpowered: un.map_or(f64::NAN, |p| p.heat_peak_w_m2),
            speed_air: speed,
            aoa_rad: aoa,
            miss_m: libm::hypot(cy.miss[0], cy.miss[1]),
            reach_m: r.reach,
        });
        if mode != mode_now {
            r.mode_since = Some(t);
            if mode == FswMode::Abort {
                r.abort_fins = self.abort_fins(r, code, mode_now);
            }
        }
        // A diverted flight never latches: it flies to the sea point.
        if mode == FswMode::Ignition && r.land_target.is_none() && !r.diverted {
            r.land_target = Some(landing_target(r.committed, r.diverted, sea, impact, s.pos));
        }
        if mode == FswMode::Ignition && self.ignition_t.is_none() {
            self.ignition_t = Some(t);
        }
        if mode == FswMode::Touchdown {
            self.monitor.freeze();
        }

        // 11. Command of the new mode.
        let guide = if mode == mode_now {
            guide_now
        } else {
            self.rtls_guide(r, &cy, mode, aero, hold_x)
        };
        let gear = self.gear_logic.update(mode, h, v_d, self.gear_report);
        let mut cmd = match mode {
            FswMode::Touchdown => CommandFrame {
                gear,
                fins_deploy: true,
                ..CommandFrame::SAFE
            },
            FswMode::Abort => CommandFrame {
                gear,
                fins_deploy: true,
                fin_deflection_rad: r.abort_fins,
                ..CommandFrame::SAFE
            },
            FswMode::Ignition | FswMode::LandingBurn => {
                let cy = Cycle {
                    target: r.land_target.unwrap_or(target),
                    ..cy
                };
                self.landing_command(r, &cy, mode, &lv, gear)
            }
            _ => self.flight_command(r, &cy, &guide, &lv, gear),
        };
        let fins_steer = q >= Q_AERO_PA;
        if mode == FswMode::BallisticCoast && !fins_steer {
            cmd.fin_deflection_rad = fin_check(r.cycle);
        }
        if r.centre_only {
            cmd.engine_mask = ENGINES_CENTRE;
        }
        if cmd.rcs_mask != 0 {
            r.last_rcs_t = Some(t);
        }
        self.cmd_prev = cmd;

        // 12. Debug.
        self.est = Some(self.nav.estimate_at(t));
        self.debug = FswDebug {
            pos_sigma_m: s.pos_sigma,
            vel_sigma_mps: s.vel_sigma,
            att_sigma_rad: s.att_sigma,
            h_stop_m: h_stop,
            k_cal,
            thrust_ratio,
            nav_rejects: self.nav.rejects(),
            target_en_m: r.land_target.unwrap_or(target),
            impact_en_m: impact,
            q_peak_pred_pa: tg.map_or(f64::NAN, |p| p.q_peak_pa),
            dv_go_mps: guide.dv_go,
            committed: r.committed,
        };
        cmd
    }

    /// Runs the predictions of one period from the state `s` and returns
    /// whether every prediction run succeeded.
    fn rtls_predict(
        &self,
        r: &mut RtlsState,
        s: &NavState,
        mode: FswMode,
        mass: f64,
        target: [f64; 2],
    ) -> bool {
        let p = &self.params;
        let pad = self.nav.pad();
        let st = ArcState {
            pos: s.pos,
            vel: s.vel,
            mass,
        };
        // The fins are commanded deployed throughout: the arc flies them.
        let base = ArcOptions {
            atmosphere: true,
            k_cal: self.drag_cal.k_cal,
            fin_deploy: 1.0,
            entry: None,
            glide: None,
        };
        let un = predict_arc(p, pad, &st, &base);
        // The flown entry burn while it is ahead (before EntryBurn, when the
        // unpowered peak asks for it and the burn can still start) or
        // running.
        let entry_ahead = match mode {
            FswMode::Separation | FswMode::Flip | FswMode::Boostback | FswMode::BallisticCoast => {
                peak_high(&un) && (s.altitude >= ENTRY_MIN_ALT_M || s.vel.z > 0.0)
            }
            FswMode::EntryBurn => true,
            _ => false,
        };
        // After ENGINE_OUT the entry burn flies the centre engine alone.
        let n_engines = if r.centre_only {
            1
        } else {
            EntryModel::flown().n_engines
        };
        let entry = entry_ahead.then(|| EntryModel {
            n_engines,
            ..EntryModel::flown()
        });
        let targeting = ArcOptions { entry, ..base };
        let tg = predict_arc(p, pad, &st, &targeting);
        let mut ok = un.ok && tg.ok;
        // Reach: inside the commit window towards the pad, and for the
        // aero-branch Separation decision towards the target.
        let window = !r.committed
            && matches!(
                mode,
                FswMode::BallisticCoast | FswMode::EntryBurn | FswMode::AeroDescent
            )
            && s.vel.z < 0.0
            && s.altitude <= r.mission.commit_alt_m;
        let aero_sep = mode == FswMode::Separation && r.aero_branch == Some(true);
        if (window || aero_sep) && tg.ok {
            let aim = if aero_sep { target } else { [0.0, 0.0] };
            let dir = direction_en(tg.impact_en, aim);
            let reach_opts = ArcOptions {
                entry: entry.map(|e| e.steered(ENTRY_STEER_MAX_RAD, dir)),
                glide: Some(GlideModel {
                    delta_rad: GLIDE_DELTA_MAX_RAD,
                    dir_en: dir,
                    min_alt_m: REACH_GLIDE_MIN_ALT_M,
                }),
                ..targeting
            };
            let rp = predict_arc(p, pad, &st, &reach_opts);
            ok &= rp.ok;
            r.reach = if rp.ok {
                reach_m(libm::hypot(
                    rp.impact_en[0] - tg.impact_en[0],
                    rp.impact_en[1] - tg.impact_en[1],
                ))
            } else {
                f64::NAN
            };
        }
        r.unpowered = Some(un);
        r.targeting = Some(tg);
        r.entry_in_targeting = entry_ahead;
        ok
    }

    /// Guidance of `mode`: attitude target, burn and boostback cutoff.
    fn rtls_guide(
        &self,
        r: &mut RtlsState,
        c: &Cycle,
        mode: FswMode,
        aero: bool,
        hold_x: Vec3,
    ) -> Guide {
        let p = &self.params;
        let hold = RcsLimits {
            omega_max: HOLD_OMEGA_MAX,
            deadband_rad: HOLD_DEADBAND_RAD,
            alpha_b: Vec3::ZERO,
        };
        // The flip and the coast tracking slew at the flip rate.
        let slew = RcsLimits {
            omega_max: FLIP_OMEGA_MAX,
            ..hold
        };
        let coast = RcsLimits {
            deadband_rad: COAST_DEADBAND_RAD,
            ..slew
        };
        let attitude = |x_cmd: Vec3, lim: RcsLimits| Guide {
            x_cmd,
            burn: None,
            rcs: Some(lim),
            cutoff: false,
            dv_go: f64::NAN,
        };
        let miss_hat = direction_en([0.0, 0.0], c.miss);
        match mode {
            FswMode::Separation if aero => attitude(c.coast_x, hold),
            FswMode::Separation => attitude(hold_x, hold),
            FswMode::Flip => {
                let bb = boostback_command(c.miss, miss_hat, c.t_impact, p.min_throttle);
                attitude(bb.dir_enu, slew)
            }
            FswMode::Boostback => {
                if r.bb_along0.is_none() && miss_hat != [0.0, 0.0] {
                    r.bb_along0 = Some(miss_hat);
                }
                let along0 = r.bb_along0.unwrap_or(miss_hat);
                let bb = if aero {
                    retro_boostback_command(c.s.vel, c.miss, along0)
                } else {
                    boostback_command(c.miss, along0, c.t_impact, p.min_throttle)
                };
                Guide {
                    x_cmd: bb.dir_enu,
                    burn: Some((bb.engine_mask, bb.throttle)),
                    rcs: None,
                    cutoff: bb.cutoff,
                    dv_go: bb.dv_go_mps,
                }
            }
            FswMode::BallisticCoast => attitude(c.coast_x, coast),
            FswMode::EntryBurn => {
                let n = if r.centre_only { 1 } else { 3 };
                // The predictor's entry-burn lift takes the fin-trim factor;
                // the steering sign uses the same gain.
                let gain = BlendInputs {
                    thrust: p.thrust_set(ENTRY_THROTTLE, c.p_amb, n),
                    q_pa: c.q,
                    ref_area: p.ref_area,
                    ca_total: c.ca_total,
                    mass: c.mass,
                    h: c.s.altitude,
                    cn_slope: p.cn_slope_180,
                    trim_eta: p.fin_trim_eta(c.cg_x),
                };
                let dir = entry_steer_direction(&EntrySteerInputs {
                    miss_en: c.miss,
                    t_impact: c.t_impact,
                    dv_left_mps: c.entry_dv,
                    v_air: c.s.vel,
                    gain,
                });
                Guide {
                    x_cmd: dir,
                    burn: Some((ENGINES_THREE, ENTRY_THROTTLE)),
                    rcs: None,
                    cutoff: false,
                    dv_go: c.entry_dv,
                }
            }
            FswMode::AeroDescent => {
                let x = if c.speed >= V_ATT_MIN_MPS {
                    glide_attitude(&GlideInputs {
                        miss_en: c.miss,
                        t_go: c.t_impact,
                        v_air: c.s.vel,
                        q_pa: c.q,
                        ref_area: p.ref_area,
                        ca_total: c.ca_total,
                        mass: c.mass,
                        cn_slope: p.cn_slope_180,
                        trim_eta: p.fin_trim_eta(c.cg_x),
                    })
                } else {
                    c.coast_x
                };
                attitude(x, coast)
            }
            // The landing burn has its own command; Touchdown and Abort hold
            // no attitude.
            _ => attitude(c.coast_x, hold),
        }
    }

    /// Fins and RCS tracking `x_cmd`: the fins at `q >= Q_AERO_PA`, the RCS
    /// below (only the roll rate when `rcs` is `None`).
    fn attitude_actuators(
        &self,
        r: &mut RtlsState,
        c: &Cycle,
        x_cmd: Vec3,
        rcs: Option<RcsLimits>,
    ) -> (u8, [f64; N_FINS]) {
        let p = &self.params;
        let s = &c.s;
        let e_b = pointing_error_b(s.q_nb, x_cmd);
        if c.q >= Q_AERO_PA {
            r.rcs = RcsController::new();
            let fins = p.fins.as_ref().map_or([0.0; N_FINS], |f| {
                fin_command(
                    f,
                    &FinLawInputs {
                        e_b,
                        omega_b: s.omega_body,
                        inertia: c.inertia,
                        m_aero_ff_b: aero_moment_ff(p, c, x_cmd),
                        q_pa: c.q,
                        mach: c.mach,
                        sigma: c.sigma,
                        cg_x: c.cg_x,
                    },
                )
            });
            return (0, fins);
        }
        let Some(rp) = &p.rcs else {
            return (0, [0.0; N_FINS]);
        };
        if r.rcs_gas_kg <= 0.0 {
            return (0, [0.0; N_FINS]);
        }
        let map = axis_map(rp, c.cg_x);
        let alpha_b = axis_alpha(rp, &map, c.cg_x, c.inertia);
        let (e, w, lim) = match rcs {
            Some(lim) => (e_b, s.omega_body, RcsLimits { alpha_b, ..lim }),
            None => (
                Vec3::ZERO,
                Vec3::new(s.omega_body.x, 0.0, 0.0),
                RcsLimits {
                    omega_max: HOLD_OMEGA_MAX,
                    deadband_rad: HOLD_DEADBAND_RAD,
                    alpha_b,
                },
            ),
        };
        (r.rcs.command(e, w, &lim, &map), [0.0; N_FINS])
    }

    /// Command of the pre-landing modes: attitude actuators and, in a burn,
    /// the engines and the gimbal on the centre engine.
    fn flight_command(
        &mut self,
        r: &mut RtlsState,
        c: &Cycle,
        g: &Guide,
        lv: &ClusterLevels,
        gear: GearCommand,
    ) -> CommandFrame {
        let p = self.params;
        let (rcs_mask, fins) = self.attitude_actuators(r, c, g.x_cmd, g.rcs);
        let base = CommandFrame {
            gear,
            rcs_mask,
            fins_deploy: true,
            fin_deflection_rad: fins,
            ..CommandFrame::SAFE
        };
        let Some((mask, throttle)) = g.burn.filter(|_| !g.cutoff) else {
            self.controller.reset();
            return base;
        };
        let gimbal = self.controller.command(
            c.s.q_nb,
            c.s.omega_body,
            g.x_cmd,
            p.thrust(lv.centre_level, c.p_amb),
            c.cg_x,
            c.inertia.y,
            p.gimbal_max_rad,
        );
        CommandFrame {
            engine_on: true,
            throttle,
            engine_mask: mask,
            gimbal_pitch_rad: gimbal[0],
            gimbal_yaw_rad: gimbal[1],
            ..base
        }
    }

    /// Ignition and landing burn: the M1 vertical law and cascade lateral law
    /// towards the selected target, the blended thrust tilt (no fin-trim
    /// credit), the centre engine, and the fins tracking the same attitude.
    fn landing_command(
        &mut self,
        r: &mut RtlsState,
        c: &Cycle,
        mode: FswMode,
        lv: &ClusterLevels,
        gear: GearCommand,
    ) -> CommandFrame {
        let p = self.params;
        let s = &c.s;
        let up = Vec3::new(0.0, 0.0, 1.0);
        let g_up = libm::fabs(self.nav.pad().gravity_enu(s.pos).dot(up));
        let f_up = vertical_accel(c.h, c.v_d) + g_up - c.drag;
        let r_h = landing_lateral_input(s.pos, c.target);
        let a_h = CascadeLateral.accel(r_h, [s.vel.x, s.vel.y], c.h, c.v_d);
        // As the M1 law, the tilt limit uses the maximum thrust; so does the
        // net lateral gain (Decision 7; `blended_gain_sign_matches_sim`
        // checks the sign against the simulator).
        let d = thrust_direction_blended(
            a_h,
            f_up,
            &BlendInputs {
                thrust: p.thrust(p.max_throttle, c.p_amb),
                q_pa: c.q,
                ref_area: p.ref_area,
                ca_total: c.ca_total,
                mass: c.mass,
                h: c.h,
                cn_slope: p.cn_slope_180,
                trim_eta: 1.0,
            },
        );
        let (rcs_mask, fins) = self.attitude_actuators(r, c, d, None);
        let base = CommandFrame {
            engine_on: true,
            engine_mask: ENGINES_CENTRE,
            gear,
            rcs_mask,
            fins_deploy: true,
            fin_deflection_rad: fins,
            ..CommandFrame::SAFE
        };
        if mode == FswMode::Ignition {
            return CommandFrame {
                throttle: THROTTLE_DESIGN,
                ..base
            };
        }
        let cos_tilt = s.q_nb.rotate(Vec3::new(1.0, 0.0, 0.0)).dot(up);
        let throttle = throttle_for(&p, c.mass, f_up, cos_tilt, c.p_amb);
        let gimbal = self.controller.command(
            s.q_nb,
            s.omega_body,
            d,
            p.thrust(lv.centre_level, c.p_amb),
            c.cg_x,
            c.inertia.y,
            p.gimbal_max_rad,
        );
        CommandFrame {
            throttle,
            gimbal_pitch_rad: gimbal[0],
            gimbal_yaw_rad: gimbal[1],
            ..base
        }
    }

    /// Fins held in Abort: the open-loop divert trim after a NAV-class fault
    /// after commit and before Ignition, zero otherwise. The trim pushes away
    /// from the pad along the pad-to-impact direction of the last prediction
    /// (the pad-to-sea direction without one), in the body axes of the last
    /// healthy cycle.
    fn abort_fins(&self, r: &RtlsState, code: u32, from: FswMode) -> [f64; N_FINS] {
        let (Some(q_nb), Some(f)) = (r.q_healthy, &self.params.fins) else {
            return [0.0; N_FINS];
        };
        if !(is_nav_class(code) && r.committed && pre_ignition(from)) {
            return [0.0; N_FINS];
        }
        let impact = r.targeting.map_or([f64::NAN; 2], |p| p.impact_en);
        let mut away = direction_en([0.0, 0.0], impact);
        if away == [0.0, 0.0] {
            away = direction_en([0.0, 0.0], r.mission.target_sea_en_m);
        }
        let away_b = q_nb.conj().rotate(Vec3::new(away[0], away[1], 0.0));
        abort_trim(away_b, ABORT_FIN_TRIM_RAD.min(f.max_rad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LateralLaw, booster, booster_fins};
    use msgs::{FlightComputer, MissionProfile, NavInit};

    fn cfg(profile: MissionProfile) -> FswConfig {
        FswConfig {
            vehicle: booster(),
            pad_lat_rad: 28.5f64.to_radians(),
            pad_lon_rad: -80.6f64.to_radians(),
            init: NavInit {
                t: TimeNs(0),
                pos_ecef: [0.0; 3],
                vel_ecef: [0.0; 3],
                q_ecef_b: [1.0, 0.0, 0.0, 0.0],
                prop_mass_kg: 4000.0,
                sigma_pos_m: 3.0,
                sigma_vel_mps: 0.3,
                sigma_att_rad: 0.5f64.to_radians(),
                sigma_prop_kg: 50.0,
            },
            lateral: LateralLaw::Cascade,
            mission: MissionConfig {
                profile,
                ..MissionConfig::LANDING
            },
        }
    }

    #[test]
    fn landing_lateral_uses_the_selected_target() {
        let pos = Vec3::new(1030.0, -12.0, 800.0);
        for target in [[1000.0, 0.0], [0.0, 0.0]] {
            let r_h = landing_lateral_input(pos, target);
            assert_eq!(r_h, [pos.x - target[0], pos.y - target[1]]);
        }
        assert_eq!(landing_lateral_input(pos, [1000.0, 0.0]), [30.0, -12.0]);
        assert_eq!(landing_lateral_input(pos, [0.0, 0.0]), [1030.0, -12.0]);
        // The cascade law then steers towards the target: the acceleration
        // opposes the offset from it.
        let a = CascadeLateral.accel(
            landing_lateral_input(pos, [1000.0, 0.0]),
            [0.0; 2],
            800.0,
            50.0,
        );
        assert!(a[0] < 0.0 && a[1] > 0.0, "{a:?}");
    }

    #[test]
    fn rtls_state_only_for_the_rtls_profile() {
        let m1 = GncFsw::new(cfg(MissionProfile::Landing));
        assert!(m1.rtls.is_none());
        assert_eq!(m1.status().mode, FswMode::Coast);
        let rtls = GncFsw::new(cfg(MissionProfile::Rtls));
        assert!(rtls.rtls.is_some());
        assert_eq!(rtls.status().mode, FswMode::Separation);
    }

    #[test]
    fn fin_model_mirrors_the_actuator_law() {
        let f = booster_fins();
        let mut m = FinModel::new(&f);
        // Rate limited: 35 deg/s over 10 ms; a NaN command holds the fin.
        let a = m.update([0.3, -0.3, 0.0, f64::NAN], 0.01);
        let step = f.rate_rad_s * 0.01;
        assert!((a[0] - step).abs() < 1e-15 && (a[1] + step).abs() < 1e-15);
        assert_eq!((a[2], a[3]), (0.0, 0.0));
        // Small step: exact first order.
        let mut m = FinModel::new(&f);
        let a = m.update([1e-3, 0.0, 0.0, 0.0], 0.01);
        let want = 1e-3 * (1.0 - (-0.01 / f.tau_s).exp());
        assert!((a[0] - want).abs() < 1e-15, "{} vs {want}", a[0]);
        // Angle limit.
        let mut m = FinModel::new(&f);
        for _ in 0..200 {
            m.update([1.0; 4], 0.01);
        }
        assert_eq!(m.angles(), [f.max_rad; 4]);
    }

    #[test]
    fn roll_inertia_estimate() {
        let p = booster();
        let r2 = 1.83 * 1.83;
        assert!((roll_inertia(&p, 0.0) - 22200.0 * r2).abs() < 1e-6);
        assert!((roll_inertia(&p, 4000.0) - 24200.0 * r2).abs() < 1e-6);
        assert_eq!(roll_inertia(&p, -5.0), roll_inertia(&p, 0.0));
    }

    #[test]
    fn set_thrust_and_flow_of_the_lit_engines() {
        let p = booster();
        let l = ClusterLevels {
            sum_level: 0.8 + 0.4 + 0.4,
            lit_mask: ENGINES_THREE,
            n_lit: 3,
            centre_level: 0.8,
        };
        let each = p.thrust(0.8, 0.0) + 2.0 * p.thrust(0.4, 0.0);
        assert!((set_thrust(&p, &l, 0.0) - each).abs() < 1e-6);
        let flow = p.mdot(0.8) + 2.0 * p.mdot(0.4);
        assert!((set_mdot(&p, &l) - flow).abs() < 1e-9);
        assert_eq!(
            (set_thrust(&p, &IDLE, 0.0), set_mdot(&p, &IDLE)),
            (0.0, 0.0)
        );
    }

    const SEA: [f64; 2] = [1000.0, 0.0];
    const POS: Vec3 = Vec3 {
        x: 5.0,
        y: 5.0,
        z: 900.0,
    };

    #[test]
    fn landing_target_committed_near_the_pad_keeps_the_pad() {
        for impact in [[0.0, 0.0], [120.0, -80.0], [-250.0, 100.0]] {
            assert_eq!(landing_target(true, false, SEA, impact, POS), [0.0, 0.0]);
        }
        // Without a finite impact the position decides.
        assert_eq!(
            landing_target(true, false, SEA, [f64::NAN; 2], POS),
            [0.0, 0.0]
        );
        // Out of reach of the pad: the burn lands where it is heading.
        assert_eq!(
            landing_target(true, false, SEA, [600.0, 50.0], POS),
            [600.0, 50.0]
        );
    }

    #[test]
    fn landing_target_diverted_keeps_the_sea_point_even_near_the_pad() {
        // A fault after commit late in AeroDescent: the impact is still near
        // the pad, the burn must move away from it.
        for committed in [true, false] {
            for impact in [[50.0, 0.0], [150.0, -100.0], [0.0, 0.0], [-3000.0, 0.0]] {
                assert_eq!(landing_target(committed, true, SEA, impact, POS), SEA);
            }
            assert_eq!(
                landing_target(committed, true, SEA, [f64::NAN; 2], POS),
                SEA
            );
        }
    }

    #[test]
    fn landing_target_uncommitted_takes_a_far_impact_but_never_one_near_the_pad() {
        // User demo: uncommitted, impact far from both pad and sea point.
        let far = [-2400.0, 1800.0];
        assert_eq!(landing_target(false, false, SEA, far, POS), far);
        // Within reach of the sea point: the sea point.
        assert_eq!(landing_target(false, false, SEA, [1150.0, 90.0], POS), SEA);
        // Near the pad (commit refused, e.g. on propellant need): the sea
        // point, never the impact.
        for impact in [[0.0, 0.0], [200.0, 0.0], [-150.0, 250.0]] {
            assert_eq!(landing_target(false, false, SEA, impact, POS), SEA);
        }
        // Without a finite impact, a position near the pad: the sea point.
        assert_eq!(landing_target(false, false, SEA, [f64::NAN; 2], POS), SEA);
    }
}
