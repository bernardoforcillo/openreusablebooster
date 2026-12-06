//! Engine response to the command: ignition delay and a first-order lag on the
//! throttle.

/// Dynamics between the commanded and the actual engine throttle.
///
/// - Ignition: with `engine_on` and throttle > 0 the engine stays off for
///   `ignition_delay` seconds, then lights at `start_level` (the engine's
///   minimum throttle).
/// - On: the actual throttle follows the command with a first order of
///   time constant `tau` (exact step `1 - exp(-dt/tau)`; `tau <= 0` = instantaneous).
/// - Shutdown (`engine_on = false` or throttle 0): immediate, with no thrust
///   tail-off; a new ignition pays the delay again.
#[derive(Debug, Clone, PartialEq)]
pub struct ThrottleActuator {
    /// First-order time constant, s.
    pub tau: f64,
    /// Delay between the ignition command and thrust, s.
    pub ignition_delay: f64,
    /// Throttle at the moment of ignition (fraction).
    pub start_level: f64,
    /// Time elapsed since the ignition command, s.
    on_time: f64,
    lit: bool,
    level: f64,
}

impl ThrottleActuator {
    pub fn new(tau: f64, ignition_delay: f64, start_level: f64) -> Self {
        Self {
            tau,
            ignition_delay: ignition_delay.max(0.0),
            start_level: start_level.clamp(0.0, 1.0),
            on_time: 0.0,
            lit: false,
            level: 0.0,
        }
    }

    /// Current actual throttle (0 = off).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Advances by `dt` with the command (`engine_on`, `throttle` in [0, 1]) and
    /// returns the actual throttle.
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
            // Tolerance against rounding of the dt sum.
            if self.on_time + 1e-9 < self.ignition_delay {
                return 0.0;
            }
            self.lit = true;
            self.level = self.start_level;
            return self.level;
        }
        let k = if self.tau > 0.0 {
            1.0 - (-dt / self.tau).exp()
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

    #[test]
    fn ignition_delay_is_exact_in_ticks() {
        let dt = 1e-3;
        let mut a = ThrottleActuator::new(0.1, 0.2, 0.4);
        let first_on = (1..=1000).find(|_| a.update(true, 1.0, dt) > 0.0).unwrap();
        // Thrust from the tick in which 0.2 s have elapsed.
        assert_eq!(first_on, 200);
        assert_eq!(a.level(), 0.4);
    }

    #[test]
    fn first_order_step_response_matches_analytic() {
        // After ignition: level(t) = 1 - (1 - s0) exp(-t / tau).
        let (dt, tau, s0) = (1e-3, 0.1, 0.4);
        let mut a = ThrottleActuator::new(tau, 0.0, s0);
        assert_eq!(a.update(true, 1.0, dt), s0);
        for k in 1..=500 {
            let l = a.update(true, 1.0, dt);
            let t = k as f64 * dt;
            let exact = 1.0 - (1.0 - s0) * (-t / tau).exp();
            assert!((l - exact).abs() < 1e-12, "t = {t}: {l} vs {exact}");
        }
        // One tau at 63.2%: after tau the distance from the command is e^-1.
        let mut a = ThrottleActuator::new(tau, 0.0, 1.0);
        a.update(true, 1.0, dt);
        for _ in 0..100 {
            a.update(true, 0.5, dt);
        }
        assert!((a.level() - (0.5 + 0.5 * (-1.0_f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn shutdown_is_immediate_and_reignition_pays_delay() {
        let dt = 1e-3;
        let mut a = ThrottleActuator::new(0.1, 0.05, 0.4);
        for _ in 0..100 {
            a.update(true, 0.8, dt);
        }
        assert!(a.level() > 0.4);
        assert_eq!(a.update(false, 0.8, dt), 0.0);
        assert_eq!(a.update(true, 0.0, dt), 0.0);
        let n = (1..=1000).find(|_| a.update(true, 0.8, dt) > 0.0).unwrap();
        assert_eq!(n, 50);
    }

    #[test]
    fn zero_tau_and_delay_is_instant() {
        let mut a = ThrottleActuator::new(0.0, 0.0, 0.4);
        assert_eq!(a.update(true, 0.7, 1e-3), 0.4);
        assert_eq!(a.update(true, 0.7, 1e-3), 0.7);
        assert_eq!(a.update(true, f64::NAN, 1e-3), 0.0);
        assert_eq!(a.update(true, 0.7, -1.0), 0.4);
    }
}
