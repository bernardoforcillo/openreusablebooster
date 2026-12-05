//! GNSS: posizione e velocita' ECEF, 10 Hz.

use super::{GNSS_SEED_ID, Sensor, SensorModel, Truth, check_nonneg, check_rate, gauss3};
use msgs::{GnssFix, SensorFrame, TimeNs};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

/// Parametri del GNSS (sezione `[sensors.gnss]` del veicolo, tutti opzionali).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GnssConfig {
    /// Frequenza dei fix, Hz.
    pub rate_hz: f64,
    /// Latenza tra misura e consegna al FSW, s.
    pub latency_s: f64,
    /// Rumore di posizione 1 sigma per asse, m.
    pub pos_noise: f64,
    /// Rumore di velocita' 1 sigma per asse, m/s.
    pub vel_noise: f64,
}

impl Default for GnssConfig {
    fn default() -> Self {
        Self {
            rate_hz: Gnss::RATE_HZ,
            latency_s: Gnss::LATENCY_S,
            pos_noise: Gnss::POS_NOISE,
            vel_noise: Gnss::VEL_NOISE,
        }
    }
}

impl GnssConfig {
    pub fn validate(&self) -> Result<(), String> {
        check_rate("sensors.gnss.rate_hz", self.rate_hz)?;
        check_nonneg("sensors.gnss.latency_s", self.latency_s)?;
        check_nonneg("sensors.gnss.pos_noise", self.pos_noise)?;
        check_nonneg("sensors.gnss.vel_noise", self.vel_noise)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gnss {
    pub config: GnssConfig,
}

impl Gnss {
    pub const RATE_HZ: f64 = 10.0;
    /// Latenza di consegna, s.
    pub const LATENCY_S: f64 = 0.05;
    /// Rumore di posizione 1 sigma per asse, m.
    pub const POS_NOISE: f64 = 2.0;
    /// Rumore di velocita' 1 sigma per asse, m/s.
    pub const VEL_NOISE: f64 = 0.1;

    pub fn new() -> Self {
        Self::from_config(GnssConfig::default())
    }

    pub fn from_config(config: GnssConfig) -> Self {
        Self { config }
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
        self.config.rate_hz
    }

    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<GnssFix> {
        let p = truth.pos_ecef + gauss3(rng, self.config.pos_noise);
        let v = truth.vel_ecef + gauss3(rng, self.config.vel_noise);
        Some(GnssFix {
            t: TimeNs::from_secs_f64(truth.t),
            pos_ecef: p.into(),
            vel_ecef: v.into(),
        })
    }
}

impl SensorModel for Gnss {
    fn name(&self) -> &str {
        "gnss"
    }
    fn rate_hz(&self) -> f64 {
        self.config.rate_hz
    }
    fn latency_s(&self) -> f64 {
        self.config.latency_s
    }
    fn seed_id(&self) -> u64 {
        GNSS_SEED_ID
    }
    fn reset(&mut self, _rng: &mut ChaCha8Rng) {}
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        if let Some(x) = self.sample(truth, rng) {
            out.gnss = Some(x);
        }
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
        assert_eq!(Sensor::rate_hz(&g), 10.0);
        assert_eq!(g.latency_s(), 0.05);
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
