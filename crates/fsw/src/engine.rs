//! On-board model of the engine response to the command.

use crate::config::VehicleParams;

/// Estimate of the actual throttle from the command, with the same semantics as
/// the simulator's `ThrottleActuator`:
///
/// - ignition: with `engine_on` and throttle > 0 the engine stays off for
///   `ignition_delay_s`, then ignites at the minimum throttle;
/// - on: first order towards the command, exact step `1 − exp(−dt/τ)`
///   (`τ <= 0` = instantaneous);
/// - shutdown (`engine_on = false`, throttle <= 0 or NaN): immediate; a new
///   ignition pays the delay again.
///
/// Lets the FSW estimate the actual throttle, hence the expected mass and thrust.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleModel {
    tau: f64,
    ignition_delay: f64,
    start_level: f64,
    /// Time elapsed since the ignition command, s.
    on_time: f64,
    lit: bool,
    level: f64,
}

impl ThrottleModel {
    pub fn new(v: &VehicleParams) -> Self {
        ThrottleModel {
            tau: v.throttle_tau_s,
            ignition_delay: v.ignition_delay_s.max(0.0),
            start_level: v.min_throttle.clamp(0.0, 1.0),
            on_time: 0.0,
            lit: false,
            level: 0.0,
        }
    }

    /// Estimated actual throttle (0 = off).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Advances by `dt` seconds with the command and returns the actual throttle.
    pub fn update(&mut self, engine_on: bool, throttle: f64, dt: f64) -> f64 {
        let dt = dt.max(0.0);
        if !engine_on || throttle.is_nan() || throttle <= 0.0 {
            self.on_time = 0.0;
            self.lit = false;
            self.level = 0.0;
            return 0.0;
        }
        let cmd = throttle.min(1.0);
        self.on_time += dt;
        if !self.lit {
            // Tolerance against the rounding of the sum of dt.
            if self.on_time + 1e-9 < self.ignition_delay {
                return 0.0;
            }
            self.lit = true;
            self.level = self.start_level;
            return self.level;
        }
        let k = if self.tau > 0.0 {
            1.0 - libm::exp(-dt / self.tau)
        } else {
            1.0
        };
        self.level += (cmd - self.level) * k;
        self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;

    #[test]
    fn throttle_model_delay_and_lag() {
        let mut v = booster();
        v.ignition_delay_s = 0.2;
        v.throttle_tau_s = 0.1;
        v.min_throttle = 0.4;
        let dt = 0.01;
        let mut t = ThrottleModel::new(&v);
        for i in 1..=19 {
            assert_eq!(t.update(true, 0.8, dt), 0.0, "step {i}");
        }
        assert!(t.update(true, 0.8, dt) >= 0.4);
        for _ in 0..100 {
            assert!(t.update(true, 0.8, dt) >= 0.4);
        }
        assert!((t.level() - 0.8).abs() < 1e-4, "{}", t.level());
        assert_eq!(t.update(false, 0.8, dt), 0.0);
        assert_eq!(t.level(), 0.0);
    }
}
