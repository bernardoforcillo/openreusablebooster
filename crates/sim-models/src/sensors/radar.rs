//! Radar altimeter: vertical distance from the ground, 20 Hz, 5000 m range.
//!
//! The radar is mounted at the nozzle exit centre: it measures the altitude of
//! that point, not of the CG nor of the foot plane (the FSW subtracts the known
//! foot offset).

use super::{RADAR_SEED_ID, Sensor, SensorModel, Truth, check_nonneg, check_rate, gauss};
use msgs::{RadarAltSample, SensorFrame, TimeNs};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

/// Radar parameters (`[sensors.radar]` section of the vehicle, optional).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RadarConfig {
    /// Measurement rate, Hz.
    pub rate_hz: f64,
    /// Latency between measurement and delivery to the FSW, s.
    pub latency_s: f64,
    /// Constant noise 1 sigma, m.
    pub noise_const: f64,
    /// Noise proportional to range (fraction), 1 sigma.
    pub noise_frac: f64,
    /// Maximum range, m.
    pub max_range: f64,
}

impl Default for RadarConfig {
    fn default() -> Self {
        Self {
            rate_hz: RadarAltimeter::RATE_HZ,
            latency_s: RadarAltimeter::LATENCY_S,
            noise_const: RadarAltimeter::NOISE_CONST,
            noise_frac: RadarAltimeter::NOISE_FRAC,
            max_range: RadarAltimeter::MAX_RANGE,
        }
    }
}

impl RadarConfig {
    pub fn validate(&self) -> Result<(), String> {
        check_rate("sensors.radar.rate_hz", self.rate_hz)?;
        check_nonneg("sensors.radar.latency_s", self.latency_s)?;
        check_nonneg("sensors.radar.noise_const", self.noise_const)?;
        check_nonneg("sensors.radar.noise_frac", self.noise_frac)?;
        check_nonneg("sensors.radar.max_range", self.max_range)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RadarAltimeter {
    pub config: RadarConfig,
}

impl RadarAltimeter {
    pub const RATE_HZ: f64 = 20.0;
    /// Delivery latency, s.
    pub const LATENCY_S: f64 = 0.01;
    pub const NOISE_CONST: f64 = 0.5;
    pub const NOISE_FRAC: f64 = 0.005;
    pub const MAX_RANGE: f64 = 5000.0;

    pub fn new() -> Self {
        Self::from_config(RadarConfig::default())
    }

    pub fn from_config(config: RadarConfig) -> Self {
        Self { config }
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
        self.config.rate_hz
    }

    /// The range is the geometric altitude of the nozzle point (ground =
    /// sphere, vertical beam). Above `max_range` it returns `None` without
    /// drawing random numbers.
    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<RadarAltSample> {
        let c = &self.config;
        let range = truth.nozzle_altitude;
        if range.is_nan() || range > c.max_range {
            return None;
        }
        let sigma = c.noise_const + c.noise_frac * range.abs();
        Some(RadarAltSample {
            t: TimeNs::from_secs_f64(truth.t),
            range_m: range + gauss(rng, sigma),
        })
    }
}

impl SensorModel for RadarAltimeter {
    fn name(&self) -> &str {
        "radar"
    }
    fn rate_hz(&self) -> f64 {
        self.config.rate_hz
    }
    fn latency_s(&self) -> f64 {
        self.config.latency_s
    }
    fn seed_id(&self) -> u64 {
        RADAR_SEED_ID
    }
    fn reset(&mut self, _rng: &mut ChaCha8Rng) {}
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        if let Some(x) = self.sample(truth, rng) {
            out.radar = Some(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::{stats, truth, truth_with_nozzle};
    use rand::SeedableRng;

    #[test]
    fn radar_out_of_range_is_none() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut r = RadarAltimeter::new();
        assert_eq!(Sensor::rate_hz(&r), 20.0);
        assert_eq!(r.latency_s(), 0.01);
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

    #[test]
    fn radar_measures_nozzle_altitude_not_cg() {
        // Radar mounted at the base: CG 15 m above the nozzle exit.
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut r = RadarAltimeter::new();
        let n = 20_000;
        let v: Vec<f64> = (0..n)
            .map(|_| {
                r.sample(&truth_with_nozzle(1015.0, 1000.0), &mut rng)
                    .unwrap()
                    .range_m
            })
            .collect();
        let (m, sd) = stats(&v);
        // Noise model on the base range.
        let sigma = 0.5 + 0.005 * 1000.0;
        assert!((m - 1000.0).abs() < 4.0 * sigma / (n as f64).sqrt(), "{m}");
        assert!((sd - sigma).abs() < sigma * 0.03, "{sd}");
        // Max range applies to the base altitude: CG beyond it, base within.
        assert!(
            r.sample(&truth_with_nozzle(5010.0, 4995.0), &mut rng)
                .is_some()
        );
        assert!(
            r.sample(&truth_with_nozzle(5020.0, 5005.0), &mut rng)
                .is_none()
        );
    }
}
