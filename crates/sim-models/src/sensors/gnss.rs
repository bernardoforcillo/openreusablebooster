//! GNSS: posizione e velocita' ECEF, 10 Hz.

use super::{Sensor, Truth, gauss3};
use msgs::{GnssFix, TimeNs};
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, PartialEq)]
pub struct Gnss {
    pub pos_noise: f64,
    pub vel_noise: f64,
}

impl Gnss {
    pub const RATE_HZ: f64 = 10.0;
    /// Rumore di posizione 1 sigma per asse, m.
    pub const POS_NOISE: f64 = 2.0;
    /// Rumore di velocita' 1 sigma per asse, m/s.
    pub const VEL_NOISE: f64 = 0.1;

    pub fn new() -> Self {
        Self {
            pos_noise: Self::POS_NOISE,
            vel_noise: Self::VEL_NOISE,
        }
    }
}

impl Default for Gnss {
    fn default() -> Self {
        Self::new()
    }
}

impl Sensor for Gnss {
    type Out = GnssFix;

    fn rate_hz(&self) -> f64 {
        Self::RATE_HZ
    }

    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<GnssFix> {
        let p = truth.pos_ecef + gauss3(rng, self.pos_noise);
        let v = truth.vel_ecef + gauss3(rng, self.vel_noise);
        Some(GnssFix {
            t: TimeNs::from_secs_f64(truth.t),
            pos_ecef: p.into(),
            vel_ecef: v.into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::{stats, truth};
    use rand::SeedableRng;

    #[test]
    fn gnss_noise_statistics() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let mut g = Gnss::new();
        assert_eq!(g.rate_hz(), 10.0);
        let tr = truth(100.0);
        let n = 20_000;
        let (mut py, mut vz) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let s = g.sample(&tr, &mut rng).unwrap();
            py.push(s.pos_ecef[1]);
            vz.push(s.vel_ecef[2]);
        }
        let (m, sd) = stats(&py);
        assert!((m - 1.0e3).abs() < 4.0 * 2.0 / (n as f64).sqrt());
        assert!((sd - 2.0).abs() < 2.0 * 0.03, "{sd}");
        let (m, sd) = stats(&vz);
        assert!((m - 3.0).abs() < 4.0 * 0.1 / (n as f64).sqrt());
        assert!((sd - 0.1).abs() < 0.1 * 0.03, "{sd}");
    }
}
