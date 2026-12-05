//! Radar altimetro: distanza verticale dal suolo, 20 Hz, portata 5000 m.

use super::{Sensor, Truth, gauss};
use msgs::{RadarAltSample, TimeNs};
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, PartialEq)]
pub struct RadarAltimeter {
    /// Rumore costante 1 sigma, m.
    pub noise_const: f64,
    /// Rumore proporzionale alla distanza (frazione), 1 sigma.
    pub noise_frac: f64,
    /// Portata massima, m.
    pub max_range: f64,
}

impl RadarAltimeter {
    pub const RATE_HZ: f64 = 20.0;
    pub const NOISE_CONST: f64 = 0.5;
    pub const NOISE_FRAC: f64 = 0.005;
    pub const MAX_RANGE: f64 = 5000.0;

    pub fn new() -> Self {
        Self {
            noise_const: Self::NOISE_CONST,
            noise_frac: Self::NOISE_FRAC,
            max_range: Self::MAX_RANGE,
        }
    }
}

impl Default for RadarAltimeter {
    fn default() -> Self {
        Self::new()
    }
}

impl Sensor for RadarAltimeter {
    type Out = RadarAltSample;

    fn rate_hz(&self) -> f64 {
        Self::RATE_HZ
    }

    /// La distanza e' la quota geometrica (terreno = sfera, fascio verticale).
    /// Sopra `max_range` restituisce `None` senza consumare numeri casuali.
    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<RadarAltSample> {
        let range = truth.altitude;
        if range.is_nan() || range > self.max_range {
            return None;
        }
        let sigma = self.noise_const + self.noise_frac * range.abs();
        Some(RadarAltSample {
            t: TimeNs::from_secs_f64(truth.t),
            range_m: range + gauss(rng, sigma),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::{stats, truth};
    use rand::SeedableRng;

    #[test]
    fn radar_out_of_range_is_none() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut r = RadarAltimeter::new();
        assert_eq!(r.rate_hz(), 20.0);
        assert!(r.sample(&truth(5000.1), &mut rng).is_none());
        assert!(r.sample(&truth(f64::NAN), &mut rng).is_none());
        assert!(r.sample(&truth(5000.0), &mut rng).is_some());
    }

    #[test]
    fn radar_noise_scales_with_range() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let mut r = RadarAltimeter::new();
        let n = 20_000;
        let v: Vec<f64> = (0..n)
            .map(|_| r.sample(&truth(1000.0), &mut rng).unwrap().range_m)
            .collect();
        let (m, sd) = stats(&v);
        let sigma = 0.5 + 0.005 * 1000.0;
        assert!((m - 1000.0).abs() < 4.0 * sigma / (n as f64).sqrt());
        assert!((sd - sigma).abs() < sigma * 0.03, "{sd}");
    }
}
