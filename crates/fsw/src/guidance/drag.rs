//! Aerodynamic drag and its in-flight calibration.
//!
//! The vehicle descends engine-first at roughly zero incidence: the drag is
//! `k_cal·ca0(M)·½ρv²·S`, with `k_cal` estimated in flight by comparing the
//! measured axial specific force (engine off) with the model one.

use crate::config::VehicleParams;
use crate::env::Atmo;

/// Gain of the calibration filter per update.
const CAL_GAIN: f64 = 0.05;
/// Below this model deceleration (m/s^2) the measurement is not informative.
const CAL_MIN_ACCEL: f64 = 0.5;
/// Limits of the accepted measurement/model ratio.
const CAL_RATIO_MIN: f64 = 0.7;
const CAL_RATIO_MAX: f64 = 1.3;

/// In-flight estimate of the drag correction factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragCalibrator {
    pub k_cal: f64,
}

impl Default for DragCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl DragCalibrator {
    /// Neutral calibrator (`k_cal = 1`).
    pub fn new() -> Self {
        DragCalibrator { k_cal: 1.0 }
    }

    /// Updates with the measured axial specific force `f_meas_axial` (m/s^2,
    /// the magnitude counts) and the model drag deceleration with
    /// `k_cal = 1`. If the model exceeds 0.5 m/s^2:
    /// `k_cal += 0.05·(clamp(|f_meas|/drag_model, 0.7, 1.3) − k_cal)`.
    /// Non-finite values are ignored.
    pub fn update(&mut self, f_meas_axial: f64, drag_model_accel: f64) {
        if !drag_model_accel.is_finite() || drag_model_accel <= CAL_MIN_ACCEL {
            return;
        }
        let ratio = libm::fabs(f_meas_axial) / drag_model_accel;
        if !ratio.is_finite() {
            return;
        }
        let r = ratio.clamp(CAL_RATIO_MIN, CAL_RATIO_MAX);
        self.k_cal += CAL_GAIN * (r - self.k_cal);
    }
}

/// Drag deceleration (magnitude, m/s^2) at air speed `speed`
/// (the magnitude counts) with mass `mass`: `k_cal·ca0(M)·½ρv²·S/m`.
pub fn drag_accel(p: &VehicleParams, atmo: &Atmo, speed: f64, mass: f64, k_cal: f64) -> f64 {
    let v = libm::fabs(speed);
    let mach = v / atmo.speed_of_sound;
    k_cal * p.ca0_at(mach) * 0.5 * atmo.density * v * v * p.ref_area / mass
}

/// Drag deceleration (magnitude, m/s^2) of the landing gear at position
/// `gear_pos` (0 stowed, 1 down; clamped to [0, 1], non-finite counts as
/// stowed): `gear_pos·gear_drag_area_m2·½ρv²/m`. Not scaled by `k_cal`,
/// which corrects the body aero only.
pub fn gear_drag_accel(
    p: &VehicleParams,
    atmo: &Atmo,
    speed: f64,
    mass: f64,
    gear_pos: f64,
) -> f64 {
    let pos = if gear_pos.is_finite() {
        gear_pos.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let v = libm::fabs(speed);
    pos * p.gear_drag_area_m2 * 0.5 * atmo.density * v * v / mass
}

/// Number of grid fins of the FSW fin model.
pub const GRID_FIN_COUNT: f64 = 4.0;

/// Total axial drag area of the grid fins at the deploy fraction `deploy`
/// (0 stowed, 1 deployed; clamped to [0, 1], non-finite counts as stowed):
/// `deploy·4·drag_area_m2`, m^2. 0 without fins.
pub fn fin_drag_area(p: &VehicleParams, deploy: f64) -> f64 {
    let Some(f) = &p.fins else {
        return 0.0;
    };
    let d = if deploy.is_finite() {
        deploy.clamp(0.0, 1.0)
    } else {
        0.0
    };
    d * GRID_FIN_COUNT * f.drag_area_m2
}

/// Drag deceleration (magnitude, m/s^2) of the grid fins at the deploy
/// fraction `deploy`: `fin_drag_area(deploy)·½ρv²/m`. Not scaled by `k_cal`:
/// the RTLS callers apply one `k_cal` to the total drag model themselves.
pub fn fin_drag_accel(p: &VehicleParams, atmo: &Atmo, speed: f64, mass: f64, deploy: f64) -> f64 {
    let v = libm::fabs(speed);
    fin_drag_area(p, deploy) * 0.5 * atmo.density * v * v / mass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;
    use crate::env::atmosphere;

    #[test]
    fn drag_calibration_converges_and_clamps() {
        let mut c = DragCalibrator::new();
        assert_eq!(c.k_cal, 1.0);
        for _ in 0..200 {
            c.update(-1.2 * 2.0, 2.0);
        }
        assert!((c.k_cal - 1.2).abs() < 1e-3, "{}", c.k_cal);

        let mut c = DragCalibrator::new();
        for _ in 0..200 {
            c.update(2.0 * 2.0, 2.0);
        }
        assert!((c.k_cal - 1.3).abs() < 1e-3, "{}", c.k_cal);

        let mut c = DragCalibrator::new();
        for _ in 0..200 {
            c.update(1.2 * 0.4, 0.4);
        }
        assert_eq!(c.k_cal, 1.0);
    }

    #[test]
    fn drag_calibration_ignores_non_finite() {
        let mut c = DragCalibrator::new();
        c.update(f64::NAN, 2.0);
        c.update(1.0, f64::NAN);
        c.update(f64::INFINITY, 2.0);
        assert_eq!(c.k_cal, 1.0);
    }

    #[test]
    fn drag_accel_formula() {
        let p = booster();
        let a = atmosphere(1000.0);
        let v = 250.0;
        let expect =
            1.1 * p.ca0_at(v / a.speed_of_sound) * 0.5 * a.density * v * v * p.ref_area / 27000.0;
        assert!((drag_accel(&p, &a, v, 27000.0, 1.1) - expect).abs() < 1e-12);
        assert_eq!(
            drag_accel(&p, &a, -v, 27000.0, 1.1),
            drag_accel(&p, &a, v, 27000.0, 1.1)
        );
    }

    #[test]
    fn gear_drag_accel_formula() {
        let p = booster();
        let a = atmosphere(500.0);
        let v = 80.0;
        let q = 0.5 * a.density * v * v;
        let full = p.gear_drag_area_m2 * q / 25000.0;
        assert!((gear_drag_accel(&p, &a, v, 25000.0, 1.0) - full).abs() < 1e-12);
        assert!((gear_drag_accel(&p, &a, -v, 25000.0, 0.5) - 0.5 * full).abs() < 1e-12);
        assert_eq!(gear_drag_accel(&p, &a, v, 25000.0, 0.0), 0.0);
        assert_eq!(gear_drag_accel(&p, &a, v, 25000.0, f64::NAN), 0.0);
        assert_eq!(gear_drag_accel(&p, &a, v, 25000.0, 2.0), full);
    }

    #[test]
    fn fin_drag_adds_like_gear() {
        let p = booster();
        let a = atmosphere(0.0);
        // Air speed that gives q = 1e4 Pa.
        let v = libm::sqrt(2.0e4 / a.density);
        let full = fin_drag_accel(&p, &a, v, 3.0e4, 1.0);
        assert!((full - 4.0 * 1.58 * 1.0e4 / 3.0e4).abs() < 1e-9, "{full}");
        assert!((full - 2.1067).abs() < 1e-4, "{full}");
        assert!((fin_drag_area(&p, 1.0) - 6.32).abs() < 1e-12);
        assert!((fin_drag_accel(&p, &a, -v, 3.0e4, 0.5) - 0.5 * full).abs() < 1e-12);
        assert_eq!(fin_drag_accel(&p, &a, v, 3.0e4, 0.0), 0.0);
        assert_eq!(fin_drag_accel(&p, &a, v, 3.0e4, f64::NAN), 0.0);
        assert_eq!(fin_drag_accel(&p, &a, v, 3.0e4, 2.0), full);
        let mut bare = p;
        bare.fins = None;
        assert_eq!(fin_drag_accel(&bare, &a, v, 3.0e4, 1.0), 0.0);
    }
}
