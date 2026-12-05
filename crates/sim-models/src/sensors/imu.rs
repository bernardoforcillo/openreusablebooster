//! IMU: forza specifica e velocita' angolare in assi corpo, 100 Hz.

use super::{Sensor, Truth, gauss3};
use msgs::{ImuSample, TimeNs};
use nalgebra::Vector3;
use rand_chacha::ChaCha8Rng;

/// IMU con rumore bianco e bias costante estratto all'avvio.
#[derive(Debug, Clone, PartialEq)]
pub struct Imu {
    pub accel_noise: f64,
    pub gyro_noise: f64,
    pub accel_bias: Vector3<f64>,
    pub gyro_bias: Vector3<f64>,
}

impl Imu {
    pub const RATE_HZ: f64 = 100.0;
    /// Rumore bianco 1 sigma, m/s^2.
    pub const ACCEL_NOISE: f64 = 0.01;
    /// Rumore bianco 1 sigma, rad/s.
    pub const GYRO_NOISE: f64 = 1e-4;
    /// Bias costante 1 sigma, m/s^2.
    pub const ACCEL_BIAS_SIGMA: f64 = 0.02;
    /// Bias costante 1 sigma, rad/s.
    pub const GYRO_BIAS_SIGMA: f64 = 5e-5;

    /// Estrae i bias dal generatore del sensore (primi 6 campioni).
    pub fn new(rng: &mut ChaCha8Rng) -> Self {
        let accel_bias = gauss3(rng, Self::ACCEL_BIAS_SIGMA);
        let gyro_bias = gauss3(rng, Self::GYRO_BIAS_SIGMA);
        Self {
            accel_noise: Self::ACCEL_NOISE,
            gyro_noise: Self::GYRO_NOISE,
            accel_bias,
            gyro_bias,
        }
    }
}

impl Sensor for Imu {
    type Out = ImuSample;

    fn rate_hz(&self) -> f64 {
        Self::RATE_HZ
    }

    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<ImuSample> {
        let a = truth.specific_force_b + self.accel_bias + gauss3(rng, self.accel_noise);
        let g = truth.omega_b + self.gyro_bias + gauss3(rng, self.gyro_noise);
        Some(ImuSample {
            t: TimeNs::from_secs_f64(truth.t),
            accel_b: a.into(),
            gyro_b: g.into(),
        })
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
        assert_eq!(imu.rate_hz(), 100.0);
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
}
