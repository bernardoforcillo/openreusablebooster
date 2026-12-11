//! On-board model of the engine response to the command.

use crate::config::{MAX_ENGINES, VehicleParams};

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

/// Cluster levels after one [`ClusterModel::update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterLevels {
    /// Sum of the estimated actual throttles of every engine.
    pub sum_level: f64,
    /// Bit `i` set when engine `i` is estimated lit (level > 0).
    pub lit_mask: u16,
    /// Number of lit engines.
    pub n_lit: u32,
    /// Estimated actual throttle of the centre engine (engine 0).
    pub centre_level: f64,
}

/// Per-engine expected throttle of the cluster: one [`ThrottleModel`] per
/// engine (same ignition delay, minimum-throttle start and first-order lag),
/// mirroring the simulator, where each engine has its own throttle actuator
/// and the throttle command is shared by the engines of the mask. An engine
/// whose mask bit is cleared shuts down at once; setting it again pays the
/// ignition delay. Used by the RTLS pipeline only; the M1 path keeps the
/// single [`ThrottleModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterModel {
    engines: [ThrottleModel; MAX_ENGINES],
    count: usize,
}

impl ClusterModel {
    pub fn new(p: &VehicleParams) -> Self {
        ClusterModel {
            engines: [ThrottleModel::new(p); MAX_ENGINES],
            count: p.cluster.count.min(MAX_ENGINES),
        }
    }

    /// Advances every engine by `dt` seconds: engine `i` is commanded on when
    /// `engine_on` and bit `i` of `mask` are set, at the shared `throttle`.
    pub fn update(&mut self, engine_on: bool, mask: u16, throttle: f64, dt: f64) -> ClusterLevels {
        let mut out = ClusterLevels {
            sum_level: 0.0,
            lit_mask: 0,
            n_lit: 0,
            centre_level: 0.0,
        };
        for (i, e) in self.engines.iter_mut().enumerate().take(self.count) {
            let on = engine_on && (mask >> i) & 1 == 1;
            let level = e.update(on, throttle, dt);
            if level > 0.0 {
                out.sum_level += level;
                out.lit_mask |= 1 << i;
                out.n_lit += 1;
            }
            if i == 0 {
                out.centre_level = level;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ENGINES_ALL, ENGINES_CENTRE, ENGINES_THREE, booster};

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

    #[test]
    fn cluster_model_tracks_per_engine_ignition() {
        let v = booster();
        assert_eq!(v.cluster.count, 9);
        let dt = 0.01;
        let mut c = ClusterModel::new(&v);
        let mut single = ThrottleModel::new(&v);
        // 0 to 1 s: centre engine only.
        for _ in 0..100 {
            let l = c.update(true, ENGINES_CENTRE, 0.8, dt);
            let s = single.update(true, 0.8, dt);
            assert_eq!(l.centre_level, s);
            assert_eq!(l.sum_level, s);
            assert_eq!(l.n_lit, u32::from(s > 0.0));
            assert_eq!(l.lit_mask, if s > 0.0 { 0x001 } else { 0 });
        }
        // From 1 s: the outer pair (engines 1 and 5) joins after its delay.
        let mut lit_at = None;
        for k in 1..=40 {
            let l = c.update(true, ENGINES_THREE, 0.8, dt);
            let s = single.update(true, 0.8, dt);
            assert_eq!(l.centre_level, s);
            if k < 20 {
                assert_eq!(l.n_lit, 1, "step {k}");
                assert_eq!(l.lit_mask, 0x001);
                assert_eq!(l.sum_level, s);
            } else {
                assert_eq!(l.n_lit, 3, "step {k}");
                assert_eq!(l.lit_mask, ENGINES_THREE);
                lit_at.get_or_insert((k, l.sum_level - s));
            }
        }
        // Lit at t = 1.2 s at the minimum throttle (0.4 per outer engine).
        let (k, outer) = lit_at.unwrap();
        assert_eq!(k, 20);
        assert!((outer - 2.0 * 0.4).abs() < 1e-12, "{outer}");
        // Back to the centre engine: the outer engines stop at once.
        let l = c.update(true, ENGINES_CENTRE, 0.8, dt);
        let s = single.update(true, 0.8, dt);
        assert_eq!(l.n_lit, 1);
        assert_eq!(l.lit_mask, 0x001);
        assert_eq!(l.sum_level, s);
        // Engine off: everything stops.
        let l = c.update(false, ENGINES_THREE, 0.8, dt);
        assert_eq!(
            (l.n_lit, l.lit_mask, l.sum_level, l.centre_level),
            (0, 0, 0.0, 0.0)
        );
        // Bits beyond the cluster are ignored.
        let mut one = v;
        one.cluster.count = 1;
        let mut c1 = ClusterModel::new(&one);
        for _ in 0..30 {
            c1.update(true, ENGINES_ALL, 1.0, dt);
        }
        assert_eq!(c1.update(true, ENGINES_ALL, 1.0, dt).lit_mask, 0x001);
    }
}
