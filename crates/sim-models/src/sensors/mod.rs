//! Simulated sensors: IMU, GNSS, radar altimeter, gear position and grid-fin
//! position.
//!
//! Each sensor reads the truth (`Truth`) and adds noise drawn from its own
//! `ChaCha8Rng`, seeded with `seed_from_u64(run_seed ^ ID)` where `ID`
//! is a different constant for each sensor: adding a sensor does not alter
//! the random sequences of the others.
//!
//! Two interfaces:
//! - [`Sensor`]: typed sampling (`Out` = the sensor's message),
//!   handy in the tests of the individual models;
//! - [`SensorModel`]: object-safe interface used by the simulation loop,
//!   which keeps the sensors in a `Vec<Box<dyn SensorModel>>`. The loop reads
//!   rate (`rate_hz`), latency (`latency_s`) and seed (`seed_id`) from the
//!   model, so a new sensor, or a fault decorator wrapping one,
//!   requires no changes to the core.
//!
//! The sampling cadence is decided by the caller (the loop calls the
//! sensor every `physics_hz / rate_hz` ticks and delivers the measurement to the FSW after
//! `latency_s`, rounded to the physics tick). `sample` may return `None`
//! when the sensor has no valid measurement (e.g. radar out of range).

pub mod fins;
pub mod gear;
pub mod gnss;
pub mod imu;
pub mod radar;

pub use fins::FinPositionSensor;
pub use gear::GearSensor;
pub use gnss::{Gnss, GnssConfig};
pub use imu::{Imu, ImuConfig};
pub use radar::{RadarAltimeter, RadarConfig};

use msgs::SensorFrame;
use nalgebra::{UnitQuaternion, Vector3};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

/// Constant IDs used to derive the sensor seeds (`run_seed ^ ID`).
pub const IMU_SEED_ID: u64 = 0x494D_5500_0000_0001;
pub const GNSS_SEED_ID: u64 = 0x474E_5353_0000_0002;
pub const RADAR_SEED_ID: u64 = 0x5241_4441_0000_0003;
pub const GEAR_SEED_ID: u64 = 0x4745_4152_0000_0007;
pub const FIN_SEED_ID: u64 = 0x46494E;

/// True vehicle state at an instant, as seen by the sensors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    /// Mission time [s].
    pub t: f64,
    pub pos_ecef: Vector3<f64>,
    /// Velocity relative to the rotating Earth, in ECEF axes.
    pub vel_ecef: Vector3<f64>,
    /// Body -> inertial (ECI) rotation.
    pub att_ib: UnitQuaternion<f64>,
    /// Inertial angular rate in body axes [rad/s].
    pub omega_b: Vector3<f64>,
    /// Specific force (non-gravitational forces / mass) in body axes [m/s^2].
    pub specific_force_b: Vector3<f64>,
    /// Geometric altitude above the sphere of radius RE [m].
    pub altitude: f64,
    /// Geometric altitude of the nozzle exit centre (body x = 0) above the
    /// sphere of radius RE [m]. The radar altimeter is mounted there.
    pub nozzle_altitude: f64,
    /// Gear position, 0 = stowed, 1 = deployed.
    pub gear_pos: f64,
    /// Gear locked down.
    pub gear_locked: bool,
    /// Grid-fin deploy fraction, 0 = stowed, 1 = deployed (0 without fins).
    pub fin_deploy: f64,
    /// Actual grid-fin deflections, rad, fin i at body azimuth 90*i deg.
    pub fin_deflection: [f64; 4],
}

pub trait Sensor {
    type Out;
    fn rate_hz(&self) -> f64;
    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<Self::Out>;
}

/// Sensor as seen by the simulation loop (object-safe).
pub trait SensorModel {
    /// Name used in error messages.
    fn name(&self) -> &str;
    /// Sampling rate, Hz (must divide `physics_hz`).
    fn rate_hz(&self) -> f64;
    /// Delay between the measurement instant and delivery to the FSW, s.
    fn latency_s(&self) -> f64;
    /// Seed ID: the sensor's generator is `run_seed ^ seed_id`.
    fn seed_id(&self) -> u64;
    /// Returns the sensor to its power-on state (e.g. draws the initial
    /// bias) at the start of every run.
    fn reset(&mut self, rng: &mut ChaCha8Rng);
    /// Samples the truth and writes the measurement into its own field of `out`;
    /// leaves it unchanged if there is no measurement.
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame);
}

/// Checks that a configuration parameter is finite and `>= 0`.
pub(crate) fn check_nonneg(name: &str, v: f64) -> Result<(), String> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(format!("{name}: must be finite and >= 0"))
    }
}

/// Checks that a rate is finite and `> 0`.
pub(crate) fn check_rate(name: &str, v: f64) -> Result<(), String> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("{name}: must be finite and > 0"))
    }
}

/// Gaussian sample N(0, sigma^2).
pub(crate) fn gauss(rng: &mut ChaCha8Rng, sigma: f64) -> f64 {
    let z: f64 = StandardNormal.sample(rng);
    sigma * z
}

/// Vector with independent N(0, sigma^2) components.
pub(crate) fn gauss3(rng: &mut ChaCha8Rng, sigma: f64) -> Vector3<f64> {
    let x = gauss(rng, sigma);
    let y = gauss(rng, sigma);
    let z = gauss(rng, sigma);
    Vector3::new(x, y, z)
}

#[cfg(test)]
pub(crate) mod test_util {
    use super::Truth;
    use nalgebra::{UnitQuaternion, Vector3};

    /// Truth with the nozzle exit at the same altitude as the CG.
    pub fn truth(altitude: f64) -> Truth {
        truth_with_nozzle(altitude, altitude)
    }

    /// Truth with CG altitude `altitude` and base altitude `nozzle_altitude`.
    pub fn truth_with_nozzle(altitude: f64, nozzle_altitude: f64) -> Truth {
        Truth {
            t: 1.25,
            pos_ecef: Vector3::new(6.4e6, 1.0e3, -2.0e3),
            vel_ecef: Vector3::new(1.0, -2.0, 3.0),
            att_ib: UnitQuaternion::identity(),
            omega_b: Vector3::new(0.01, -0.02, 0.03),
            specific_force_b: Vector3::new(9.8, 0.1, -0.2),
            altitude,
            nozzle_altitude,
            gear_pos: 0.0,
            gear_locked: false,
            fin_deploy: 0.0,
            fin_deflection: [0.0; 4],
        }
    }

    /// Sample mean and standard deviation.
    pub fn stats(v: &[f64]) -> (f64, f64) {
        let n = v.len() as f64;
        let m = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
        (m, var.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_ids_are_distinct() {
        assert_ne!(IMU_SEED_ID, GNSS_SEED_ID);
        assert_ne!(IMU_SEED_ID, RADAR_SEED_ID);
        assert_ne!(GNSS_SEED_ID, RADAR_SEED_ID);
        for id in [IMU_SEED_ID, GNSS_SEED_ID, RADAR_SEED_ID] {
            assert_ne!(id, FIN_SEED_ID);
            assert_ne!(id, GEAR_SEED_ID);
        }
        assert_ne!(GEAR_SEED_ID, FIN_SEED_ID);
    }
}
