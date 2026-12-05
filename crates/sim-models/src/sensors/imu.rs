//! IMU: forza specifica e velocita' angolare in assi corpo, 100 Hz.

use super::{IMU_SEED_ID, Sensor, SensorModel, Truth, check_nonneg, check_rate, gauss3};
use msgs::{ImuSample, SensorFrame, TimeNs};
use nalgebra::Vector3;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

/// Parametri dell'IMU (sezione `[sensors.imu]` del veicolo, tutti opzionali).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImuConfig {
    /// Frequenza di campionamento, Hz.
    pub rate_hz: f64,
    /// Latenza tra misura e consegna al FSW, s.
    pub latency_s: f64,
    /// Rumore bianco 1 sigma, m/s^2.
    pub accel_noise: f64,
    /// Rumore bianco 1 sigma, rad/s.
    pub gyro_noise: f64,
    /// Bias d'accensione 1 sigma, m/s^2.
    pub accel_bias_sigma: f64,
    /// Bias d'accensione 1 sigma, rad/s.
    pub gyro_bias_sigma: f64,
    /// Deriva del bias (random walk), (m/s^2)/sqrt(s).
    pub accel_bias_rw: f64,
    /// Deriva del bias (random walk), (rad/s)/sqrt(s).
    pub gyro_bias_rw: f64,
}

impl Default for ImuConfig {
    fn default() -> Self {
        Self {
            rate_hz: Imu::RATE_HZ,
            latency_s: Imu::LATENCY_S,
            accel_noise: Imu::ACCEL_NOISE,
            gyro_noise: Imu::GYRO_NOISE,
            accel_bias_sigma: Imu::ACCEL_BIAS_SIGMA,
            gyro_bias_sigma: Imu::GYRO_BIAS_SIGMA,
            accel_bias_rw: Imu::ACCEL_BIAS_RW,
            gyro_bias_rw: Imu::GYRO_BIAS_RW,
        }
    }
}

impl ImuConfig {
    pub fn validate(&self) -> Result<(), String> {
        check_rate("sensors.imu.rate_hz", self.rate_hz)?;
        for (n, v) in [
            ("latency_s", self.latency_s),
            ("accel_noise", self.accel_noise),
            ("gyro_noise", self.gyro_noise),
            ("accel_bias_sigma", self.accel_bias_sigma),
            ("gyro_bias_sigma", self.gyro_bias_sigma),
            ("accel_bias_rw", self.accel_bias_rw),
            ("gyro_bias_rw", self.gyro_bias_rw),
        ] {
            check_nonneg(&format!("sensors.imu.{n}"), v)?;
        }
        Ok(())
    }
}

/// IMU con rumore bianco, bias d'accensione casuale e deriva del bias.
///
/// Il bias e' estratto all'accensione (`new`/`reset`, primi 6 numeri del
/// generatore) e poi deriva come random walk: a ogni campione
/// `bias += N(0, (rw * sqrt(1 / rate_hz))^2)` per asse, prima del rumore.
#[derive(Debug, Clone, PartialEq)]
pub struct Imu {
    pub config: ImuConfig,
    /// Bias corrente (stato), m/s^2.
    pub accel_bias: Vector3<f64>,
    /// Bias corrente (stato), rad/s.
    pub gyro_bias: Vector3<f64>,
}

impl Imu {
    pub const RATE_HZ: f64 = 100.0;
    /// Latenza di consegna, s.
    pub const LATENCY_S: f64 = 0.002;
    /// Rumore bianco 1 sigma, m/s^2.
    pub const ACCEL_NOISE: f64 = 0.01;
    /// Rumore bianco 1 sigma, rad/s.
    pub const GYRO_NOISE: f64 = 1e-4;
    /// Bias d'accensione 1 sigma, m/s^2.
    pub const ACCEL_BIAS_SIGMA: f64 = 0.02;
    /// Bias d'accensione 1 sigma, rad/s.
    pub const GYRO_BIAS_SIGMA: f64 = 5e-5;
    /// Deriva del bias, (m/s^2)/sqrt(s).
    pub const ACCEL_BIAS_RW: f64 = 1e-4;
    /// Deriva del bias, (rad/s)/sqrt(s).
    pub const GYRO_BIAS_RW: f64 = 1e-6;

    /// IMU con i parametri di default e bias estratto da `rng`.
    pub fn new(rng: &mut ChaCha8Rng) -> Self {
        let mut imu = Self::from_config(ImuConfig::default());
        imu.reset(rng);
        imu
    }

    /// IMU con bias nullo: il bias viene estratto da `reset`.
    pub fn from_config(config: ImuConfig) -> Self {
        Self {
            config,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
        }
    }
}

impl Sensor for Imu {
    type Out = ImuSample;

    fn rate_hz(&self) -> f64 {
        self.config.rate_hz
    }

    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<ImuSample> {
        let c = &self.config;
        let sqrt_dt = (1.0 / c.rate_hz).sqrt();
        if c.accel_bias_rw > 0.0 {
            self.accel_bias += gauss3(rng, c.accel_bias_rw * sqrt_dt);
        }
        if c.gyro_bias_rw > 0.0 {
            self.gyro_bias += gauss3(rng, c.gyro_bias_rw * sqrt_dt);
        }
        let a = truth.specific_force_b + self.accel_bias + gauss3(rng, c.accel_noise);
        let g = truth.omega_b + self.gyro_bias + gauss3(rng, c.gyro_noise);
        Some(ImuSample {
            t: TimeNs::from_secs_f64(truth.t),
            accel_b: a.into(),
            gyro_b: g.into(),
        })
    }
}

impl SensorModel for Imu {
    fn name(&self) -> &str {
        "imu"
    }
    fn rate_hz(&self) -> f64 {
        self.config.rate_hz
    }
    fn latency_s(&self) -> f64 {
        self.config.latency_s
    }
    fn seed_id(&self) -> u64 {
        IMU_SEED_ID
    }
    fn reset(&mut self, rng: &mut ChaCha8Rng) {
        self.accel_bias = gauss3(rng, self.config.accel_bias_sigma);
        self.gyro_bias = gauss3(rng, self.config.gyro_bias_sigma);
    }
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        if let Some(x) = self.sample(truth, rng) {
            out.imu = Some(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::{stats, truth};
    use rand::SeedableRng;

    #[test]
    fn imu_bias_and_noise_statistics() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut imu = Imu::new(&mut rng);
        assert_eq!(Sensor::rate_hz(&imu), 100.0);
        // Bias costante per verificare media e rumore bianco.
        imu.config.accel_bias_rw = 0.0;
        imu.config.gyro_bias_rw = 0.0;
        let tr = truth(100.0);
        let n = 20_000;
        let (mut ax, mut gz) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            let s = imu.sample(&tr, &mut rng).unwrap();
            assert_eq!(s.t, TimeNs(1_250_000_000));
            ax.push(s.accel_b[0]);
            gz.push(s.gyro_b[2]);
        }
        let (m, sd) = stats(&ax);
        assert!((m - (9.8 + imu.accel_bias.x)).abs() < 4.0 * 0.01 / (n as f64).sqrt());
        assert!((sd - 0.01).abs() < 0.01 * 0.03, "{sd}");
        let (m, sd) = stats(&gz);
        assert!((m - (0.03 + imu.gyro_bias.z)).abs() < 4.0 * 1e-4 / (n as f64).sqrt());
        assert!((sd - 1e-4).abs() < 1e-4 * 0.03, "{sd}");
    }

    #[test]
    fn imu_bias_distribution() {
        let mut ab = Vec::new();
        let mut gb = Vec::new();
        for seed in 0..4000 {
            let imu = Imu::new(&mut ChaCha8Rng::seed_from_u64(seed));
            ab.push(imu.accel_bias.y);
            gb.push(imu.gyro_bias.x);
        }
        let (_, sd) = stats(&ab);
        assert!((sd - 0.02).abs() < 0.02 * 0.06, "{sd}");
        let (_, sd) = stats(&gb);
        assert!((sd - 5e-5).abs() < 5e-5 * 0.06, "{sd}");
    }

    #[test]
    fn imu_same_seed_same_samples() {
        let tr = truth(100.0);
        let mut r1 = ChaCha8Rng::seed_from_u64(9);
        let mut r2 = ChaCha8Rng::seed_from_u64(9);
        let (mut a, mut b) = (Imu::new(&mut r1), Imu::new(&mut r2));
        for _ in 0..10 {
            assert_eq!(a.sample(&tr, &mut r1), b.sample(&tr, &mut r2));
        }
    }

    #[test]
    fn imu_bias_random_walk_statistics() {
        // Dopo n campioni il bias ha percorso un random walk con varianza
        // n * (rw^2 / rate_hz) per asse, a media nulla.
        let rw = 0.01;
        let n = 100;
        let config = ImuConfig {
            accel_bias_rw: rw,
            gyro_bias_rw: rw,
            ..ImuConfig::default()
        };
        let tr = truth(100.0);
        let (mut da, mut dg) = (Vec::new(), Vec::new());
        for seed in 0..2000 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut imu = Imu::from_config(config.clone());
            imu.reset(&mut rng);
            let (a0, g0) = (imu.accel_bias, imu.gyro_bias);
            for _ in 0..n {
                imu.sample(&tr, &mut rng);
            }
            da.push(imu.accel_bias.z - a0.z);
            dg.push(imu.gyro_bias.y - g0.y);
        }
        let expected = rw * (n as f64 / 100.0).sqrt();
        for d in [&da, &dg] {
            let (m, sd) = stats(d);
            assert!(m.abs() < 4.0 * expected / (d.len() as f64).sqrt(), "{m}");
            assert!(
                (sd - expected).abs() < expected * 0.06,
                "{sd} vs {expected}"
            );
        }
    }

    #[test]
    fn imu_model_writes_its_slot_and_declares_timing() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut imu = Imu::from_config(ImuConfig::default());
        imu.reset(&mut rng);
        assert_eq!(SensorModel::rate_hz(&imu), 100.0);
        assert_eq!(imu.latency_s(), 0.002);
        assert_eq!(imu.seed_id(), crate::sensors::IMU_SEED_ID);
        let mut f = SensorFrame::default();
        imu.sample_into(&truth(10.0), &mut rng, &mut f);
        assert!(f.imu.is_some() && f.gnss.is_none() && f.radar.is_none());
        assert!(ImuConfig::default().validate().is_ok());
        let bad = ImuConfig {
            gyro_bias_rw: -1.0,
            ..ImuConfig::default()
        };
        assert!(bad.validate().unwrap_err().contains("gyro_bias_rw"));
        let bad = ImuConfig {
            rate_hz: 0.0,
            ..ImuConfig::default()
        };
        assert!(bad.validate().is_err());
    }
}
