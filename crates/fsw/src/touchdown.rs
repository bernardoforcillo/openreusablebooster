//! Touchdown detection from the IMU.
//!
//! When the feet touch the pad the legs push the vehicle up with a force
//! far above the residual thrust: the measured axial specific force exceeds
//! what drag and the expected thrust explain. The detector is armed only
//! near the ground (estimated foot-plane height below [`TD_ARM_H_M`], which
//! covers the navigation error of the radar-aided estimate) and needs
//! [`TD_CONFIRM_STEPS`] consecutive fresh IMU samples with an excess above
//! [`TD_EXCESS_ACCEL_MPS2`], so a single noisy sample cannot cut the
//! engine.
//!
//! Threshold rationale (Claude's call): 1.5 m/s^2 is 0.15 g, 150 times the
//! accelerometer noise (0.01 m/s^2, `vehicles/booster.toml`) and above a
//! thrust error of 10 % near hover (~1 m/s^2), while the legs at contact
//! push far harder: the leg dampers alone give
//! `4 * 6.0e4 N*s/m * 1.0 m/s / 25 000 kg = 9.6 m/s^2` at a 1 m/s
//! touchdown, and the weight on the legs adds up to 9.8 m/s^2 once the
//! thrust is gone.

/// The detector is armed below this estimated foot-plane height, m.
pub const TD_ARM_H_M: f64 = 2.0;
/// Axial specific force not explained by drag and expected thrust that
/// counts as ground contact, m/s^2.
pub const TD_EXCESS_ACCEL_MPS2: f64 = 1.5;
/// Consecutive fresh IMU steps above the threshold that confirm contact.
pub const TD_CONFIRM_STEPS: u32 = 2;

/// Consecutive-sample touchdown detector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TouchdownDetector {
    count: u32,
}

impl TouchdownDetector {
    /// Nothing counted.
    pub const fn new() -> Self {
        TouchdownDetector { count: 0 }
    }

    /// `excess_accel`: measured axial specific force minus drag minus
    /// expected thrust / mass, m/s^2. Counts consecutive fresh-IMU steps with
    /// `h < TD_ARM_H_M` and `excess > TD_EXCESS_ACCEL_MPS2`; any other fresh
    /// step resets; a step without a fresh IMU sample keeps the count.
    /// Returns true once `count >= TD_CONFIRM_STEPS`. NaN never counts.
    pub fn update(&mut self, h: f64, excess_accel: f64, fresh_imu: bool) -> bool {
        if fresh_imu {
            if h < TD_ARM_H_M && excess_accel > TD_EXCESS_ACCEL_MPS2 {
                self.count = self.count.saturating_add(1);
            } else {
                self.count = 0;
            }
        }
        self.count >= TD_CONFIRM_STEPS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spike_near_ground_confirms_after_two_steps() {
        let mut d = TouchdownDetector::new();
        assert!(!d.update(0.5, 4.0, true));
        assert!(d.update(0.5, 4.0, true));
    }

    #[test]
    fn spike_above_arm_height_is_ignored() {
        let mut d = TouchdownDetector::new();
        for _ in 0..3 {
            assert!(!d.update(2.5, 10.0, true));
        }
    }

    #[test]
    fn a_quiet_step_resets() {
        let mut d = TouchdownDetector::new();
        assert!(!d.update(0.5, 4.0, true));
        assert!(!d.update(0.5, 0.2, true));
        assert!(!d.update(0.5, 4.0, true));
    }

    #[test]
    fn steps_without_imu_keep_the_count() {
        let mut d = TouchdownDetector::new();
        assert!(!d.update(0.5, 4.0, true));
        assert!(!d.update(0.5, 0.0, false));
        assert!(d.update(0.5, 4.0, true));
    }

    #[test]
    fn nan_never_detects() {
        let mut d = TouchdownDetector::new();
        for _ in 0..3 {
            assert!(!d.update(f64::NAN, 5.0, true));
        }
        for _ in 0..3 {
            assert!(!d.update(0.5, f64::NAN, true));
        }
    }

    #[test]
    fn excess_exactly_at_threshold_does_not_count() {
        let mut d = TouchdownDetector::new();
        for _ in 0..3 {
            assert!(!d.update(0.5, TD_EXCESS_ACCEL_MPS2, true));
        }
    }
}
