//! Mission constants of the RTLS profile, in one place.
//!
//! SI units; angles in radians, with the degree value in the doc comment.
//! These are Claude's starting values (plan "Global Constraints", Mission):
//! this is the only file the RTLS tuning may change, and only against the
//! three regression scenarios and the fault tests, never against the campaign
//! seed. The `Landing` (M1) profile reads none of them.

use core::f64::consts::PI;

/// One degree in radians.
const DEG: f64 = PI / 180.0;

// --- Branch and separation -------------------------------------------------

/// Aero branch when the altitude at the first healthy Separation cycle is
/// below this, m.
pub const AERO_BRANCH_ALT_M: f64 = 25_000.0;
/// Dynamic pressure from which the grid fins track the attitude command (in
/// every RTLS mode), the aero branch is chosen at separation, and below which
/// the RCS is active (gas budget), Pa.
pub const Q_AERO_PA: f64 = 2000.0;
/// Coast after separation before any manoeuvre, s.
pub const SEP_COAST_S: f64 = 0.5;
/// Vacuum branch: the RCS flip waits for the dynamic pressure to drop to this,
/// Pa. The largest aero moment is `275.6 q` N m at cg 7.9 m, so the 62.2 kN m
/// of one RCS thruster beats it below 226 Pa; 150 Pa keeps a 1.5x margin.
pub const Q_FLIP_MAX_PA: f64 = 150.0;

// --- RCS phase-plane law ---------------------------------------------------

/// Rate limit of the RCS flip, rad/s (5 deg/s).
pub const FLIP_OMEGA_MAX: f64 = 5.0 * DEG;
/// Rate limit of the RCS attitude holds, rad/s (1 deg/s).
pub const HOLD_OMEGA_MAX: f64 = 1.0 * DEG;
/// Attitude deadband of the RCS holds, rad (1 deg).
pub const HOLD_DEADBAND_RAD: f64 = 1.0 * DEG;
/// Attitude deadband of the RCS in BallisticCoast, rad (2 deg).
pub const COAST_DEADBAND_RAD: f64 = 2.0 * DEG;
/// Rate error that switches a thruster on, rad/s.
pub const EPS_ON: f64 = 2e-3;
/// Rate error below which a firing thruster switches off, rad/s.
pub const EPS_OFF: f64 = 5e-4;
/// Minimum on time of a thruster, FSW cycles.
pub const MIN_ON_CYCLES: u32 = 4;
/// Minimum off time of a thruster, FSW cycles.
pub const MIN_OFF_CYCLES: u32 = 2;

// --- Grid-fin attitude law -------------------------------------------------

/// Proportional gain of the fin attitude law, s^-2.
pub const KP_FIN: f64 = 0.5;
/// Derivative gain of the fin attitude law, s^-1.
pub const KD_FIN: f64 = 3.0;
/// Below this air speed the coast and descent attitude target is local up
/// (engine-first) instead of `-v_hat`, m/s.
pub const V_ATT_MIN_MPS: f64 = 50.0;

// --- Arc predictor ---------------------------------------------------------

/// Predictor step above `PRED_HIGH_ALT_M`, s.
pub const PRED_DT_HIGH_S: f64 = 2.0;
/// Predictor step between `PRED_LOW_ALT_M` and `PRED_HIGH_ALT_M`, s.
pub const PRED_DT_MID_S: f64 = 0.5;
/// Predictor step below `PRED_LOW_ALT_M`, s.
pub const PRED_DT_LOW_S: f64 = 0.25;
/// Upper band edge of the predictor step, m.
pub const PRED_HIGH_ALT_M: f64 = 90_000.0;
/// Lower band edge of the predictor step, m.
pub const PRED_LOW_ALT_M: f64 = 30_000.0;
/// Step cap of one prediction.
pub const MAX_PRED_STEPS: u32 = 2000;
/// Time cap of one prediction, s.
pub const T_PRED_MAX_S: f64 = 900.0;
/// The predictor runs every this many FSW cycles (integer count).
pub const PRED_PERIOD_CYCLES: u32 = 10;
/// The reach prediction glides down to this altitude, m.
pub const REACH_GLIDE_MIN_ALT_M: f64 = 1000.0;

// --- Boostback ---------------------------------------------------------------

/// Vacuum boostback: flight-path angle of the thrust above the horizontal,
/// rad (10 deg).
pub const BB_GAMMA_RAD: f64 = 10.0 * DEG;
/// Boostback (and aero-branch retro burn) ignites only within this attitude
/// error, rad (15 deg).
pub const BB_IGNITE_ERR_RAD: f64 = 15.0 * DEG;
/// Above this remaining velocity change the boostback flies `ENGINES_THREE`
/// at `BB_THROTTLE`, below it `ENGINES_CENTRE` at the minimum throttle, m/s.
pub const BB_DV_SWITCH_MPS: f64 = 20.0;
/// Boostback throttle with three engines, and of the aero-branch retro burn.
pub const BB_THROTTLE: f64 = 1.0;
/// Boostback cutoff when the along-track miss is below this (or changes
/// sign), m.
pub const BB_CUTOFF_MISS_M: f64 = 50.0;
/// Aero-branch retro burn ignites only below this body rate, rad/s
/// (3 deg/s).
pub const RETRO_OMEGA_MAX: f64 = 3.0 * DEG;
/// Lead of the aero-branch retro burn thrust ahead of `−v̂_air` towards the
/// target, rad (14 deg; the angle of attack stays at 166-170 deg while the
/// air speed is above 25 m/s).
pub const RETRO_LEAD_RAD: f64 = 14.0 * DEG;

// --- Entry burn --------------------------------------------------------------

/// Lowest altitude at which the entry burn may start, m.
pub const ENTRY_MIN_ALT_M: f64 = 25_000.0;
/// Highest altitude at which the entry burn may start, m.
pub const ENTRY_START_ALT_M: f64 = 55_000.0;
/// Entry burn starts when the unpowered predicted peak dynamic pressure
/// exceeds this, Pa.
pub const Q_ENTRY_START_PA: f64 = 80_000.0;
/// ... or when the unpowered predicted peak heating exceeds this, W/m^2.
pub const HEAT_ENTRY_START_W_M2: f64 = 150_000.0;
/// Entry burn throttle (`ENGINES_THREE`).
pub const ENTRY_THROTTLE: f64 = 0.7;
/// Entry burn ignites only within this angle-of-attack error, rad (10 deg).
pub const ENTRY_IGNITE_AOA_ERR_RAD: f64 = 10.0 * DEG;
/// Largest steering of the entry-burn thrust away from `-v_hat_air`, rad
/// (6 deg).
pub const ENTRY_STEER_MAX_RAD: f64 = 6.0 * DEG;
/// The entry burn stops when the air speed drops to this, m/s (the only stop
/// rule).
pub const ENTRY_V_FLOOR_MPS: f64 = 700.0;

/// Sutton-Graves heating constant for a 1 m nose radius:
/// `q_dot = HEAT_K_SG * sqrt(rho / 1.0) * v^3` W/m^2 (same value in the
/// simulator).
pub const HEAT_K_SG: f64 = 1.7415e-4;

// --- Aero descent and landing -----------------------------------------------

/// Largest glide angle of the aero descent, rad (10 deg: the angle of attack
/// stays at or above 170 deg).
pub const GLIDE_DELTA_MAX_RAD: f64 = 10.0 * DEG;
/// The glide (and the reach prediction's glide) flies only when the net
/// lateral aero coefficient per radian of tilt,
/// `trim_eta·cn_slope − ca_total`, exceeds this in magnitude (near zero the
/// tilt moves nothing; the sign flips around Mach 0.75 and Mach 2).
pub const GLIDE_COEFF_MIN: f64 = 0.05;
/// Landing ignition needs an angle of attack of at least this, rad
/// (165 deg: engine-first).
pub const IGN_MIN_AOA_RAD: f64 = 165.0 * DEG;
/// Lateral authority of the landing burn, m.
pub const LAND_LAT_REACH_M: f64 = 300.0;

// --- Commit ------------------------------------------------------------------

/// Share of the one-way lateral authority counted as reach (the velocity
/// must also be nulled).
pub const REACH_MARGIN: f64 = 0.5;
/// Landing propellant need `m (1 - exp(-(min(|v|, CAP) + MARGIN) / VE))`:
/// speed cap, m/s.
pub const LAND_NEED_V_CAP_MPS: f64 = 300.0;
/// Landing propellant need: velocity margin, m/s.
pub const LAND_NEED_DV_MARGIN_MPS: f64 = 40.0;
/// Landing propellant need: effective exhaust velocity, m/s.
pub const LAND_NEED_VE_MPS: f64 = 2746.0;

// --- Faults ------------------------------------------------------------------

/// Navigation-class faults (IMU_ACCEL_STUCK, IMU_GYRO_STUCK, IMU_NOISY,
/// NAV_DIVERGENCE, SENSOR_TIMEOUT): `Abort`, engines off.
pub const NAV_CLASS: u32 = msgs::fault::IMU_ACCEL_STUCK
    | msgs::fault::IMU_GYRO_STUCK
    | msgs::fault::IMU_NOISY
    | msgs::fault::NAV_DIVERGENCE
    | msgs::fault::SENSOR_TIMEOUT;
/// Fin trim frozen after a NAV-class fault after commit (open-loop aero
/// divert), rad (20 deg).
pub const ABORT_FIN_TRIM_RAD: f64 = 20.0 * DEG;

// --- RTLS FDIR ---------------------------------------------------------------

/// GNSS NIS block limit of the RTLS profile (120 dof, 5.8e-7 per block).
pub const GNSS_NIS_MAX_RTLS: f64 = 212.0;
/// The IMU noise test runs only without an RCS firing in the last this
/// many seconds, s.
pub const QUIET_RCS_S: f64 = 0.5;
/// ... and only at an estimated dynamic pressure up to this, Pa.
pub const IMU_NOISE_MAX_Q_PA: f64 = 500.0;
/// `ENGINE_OUT` when a 3-engine burn has a filtered thrust ratio below this
/// (one engine out gives 0.667).
pub const ENGINE_OUT_RATIO_MIN: f64 = 0.85;
/// `RCS_FAULT` when an axis has fired continuously this long ...
pub const RCS_CHECK_S: f64 = 2.0;
/// ... with a measured angular acceleration below this share of the
/// expected one.
pub const RCS_MIN_RESPONSE: f64 = 0.3;
/// `FIN_FAULT` when a fin report differs from the expected actuator state by
/// more than this, rad (3 deg) ...
pub const FIN_TRACK_ERR_RAD: f64 = 3.0 * DEG;
/// ... for this long, s.
pub const FIN_TRACK_PERSIST_S: f64 = 0.5;
/// Grid-fin check of the ballistic coast: below `Q_AERO_PA` (no aero
/// authority, the fins are not needed) the fins fly the torque- and force-free
/// pattern `±(d, -d, d, -d)`, its sign alternating every
/// `FIN_CHECK_HALF_PERIOD_CYCLES`, so that `FIN_FAULT` sees a stuck fin
/// before the commit window instead of only once the fins steer, rad (5 deg).
pub const FIN_CHECK_RAD: f64 = 5.0 * DEG;
/// Half period of the coast fin check, FSW cycles (1 s at 100 Hz).
pub const FIN_CHECK_HALF_PERIOD_CYCLES: u32 = 100;
/// `PREDICTOR_DIVERGENCE` after this many consecutive failed predictions.
pub const PRED_FAIL_MAX: u32 = 3;

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::FRAC_PI_2;

    #[test]
    fn mission_constants_are_consistent() {
        // Checked at compile time (the constants are constants).
        const {
            assert!(ENTRY_MIN_ALT_M < ENTRY_START_ALT_M);
            assert!(Q_FLIP_MAX_PA < Q_AERO_PA);
            assert!(REACH_MARGIN > 0.0 && REACH_MARGIN <= 1.0);
            assert!(EPS_OFF < EPS_ON);
            assert!(HOLD_OMEGA_MAX < FLIP_OMEGA_MAX);
            assert!(HOLD_DEADBAND_RAD < COAST_DEADBAND_RAD);
            assert!(PRED_DT_LOW_S < PRED_DT_MID_S && PRED_DT_MID_S < PRED_DT_HIGH_S);
            assert!(PRED_LOW_ALT_M < PRED_HIGH_ALT_M);
            assert!(ENTRY_THROTTLE > 0.0 && ENTRY_THROTTLE <= 1.0);
            assert!(BB_THROTTLE > 0.0 && BB_THROTTLE <= 1.0);
            assert!(IMU_NOISE_MAX_Q_PA < Q_AERO_PA);
            // A fin check error is above the FIN_FAULT threshold.
            assert!(2.0 * FIN_CHECK_RAD > FIN_TRACK_ERR_RAD);
            assert!(FIN_CHECK_HALF_PERIOD_CYCLES > 0);
            assert!(RCS_MIN_RESPONSE > 0.0 && RCS_MIN_RESPONSE < 1.0);
            // The landing gate is an angle of attack near 180 deg
            // (engine-first), hence the only angle above pi/2.
            assert!(IGN_MIN_AOA_RAD > FRAC_PI_2 && IGN_MIN_AOA_RAD < PI);
            // The largest glide angle keeps the aoa above the landing gate.
            assert!(PI - GLIDE_DELTA_MAX_RAD > IGN_MIN_AOA_RAD);
            // The led retro burn stays engine-first above the landing gate.
            assert!(PI - RETRO_LEAD_RAD > IGN_MIN_AOA_RAD);
        }
        assert_eq!(NAV_CLASS, 0x0613);
        // Angle and rate constants are in radians (each is its degree value
        // times pi/180) and below pi/2.
        let angles = [
            (FLIP_OMEGA_MAX, 5.0),
            (HOLD_OMEGA_MAX, 1.0),
            (HOLD_DEADBAND_RAD, 1.0),
            (COAST_DEADBAND_RAD, 2.0),
            (BB_GAMMA_RAD, 10.0),
            (BB_IGNITE_ERR_RAD, 15.0),
            (RETRO_OMEGA_MAX, 3.0),
            (RETRO_LEAD_RAD, 14.0),
            (ENTRY_IGNITE_AOA_ERR_RAD, 10.0),
            (ENTRY_STEER_MAX_RAD, 6.0),
            (GLIDE_DELTA_MAX_RAD, 10.0),
            (ABORT_FIN_TRIM_RAD, 20.0),
            (FIN_CHECK_RAD, 5.0),
            (FIN_TRACK_ERR_RAD, 3.0),
        ];
        for (rad, deg) in angles {
            assert!((rad - deg * PI / 180.0).abs() < 1e-15, "{deg} deg");
            assert!(rad > 0.0 && rad < FRAC_PI_2, "{deg} deg");
        }
        assert!((IGN_MIN_AOA_RAD - 165.0 * PI / 180.0).abs() < 1e-15);
    }
}
