//! Sensori simulati: IMU, GNSS e radar altimetro.
//!
//! Ogni sensore legge la verita' (`Truth`) e aggiunge rumore estratto da un
//! proprio `ChaCha8Rng`, seminato con `seed_from_u64(run_seed ^ ID)` dove `ID`
//! e' una costante diversa per ogni sensore: aggiungere un sensore non altera
//! le sequenze casuali degli altri.
//!
//! La cadenza di campionamento e' decisa da chi chiama (il loop di
//! simulazione chiama `sample` ogni `physics_hz / rate_hz` tick); `rate_hz`
//! dichiara la frequenza nominale. `sample` puo' restituire `None` quando il
//! sensore non ha una misura valida (es. radar fuori portata).

pub mod gnss;
pub mod imu;
pub mod radar;

pub use gnss::Gnss;
pub use imu::Imu;
pub use radar::RadarAltimeter;

use nalgebra::{UnitQuaternion, Vector3};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

/// ID costanti per derivare i semi dei sensori (`run_seed ^ ID`).
pub const IMU_SEED_ID: u64 = 0x494D_5500_0000_0001;
pub const GNSS_SEED_ID: u64 = 0x474E_5353_0000_0002;
pub const RADAR_SEED_ID: u64 = 0x5241_4441_0000_0003;

/// Stato vero del veicolo a un istante, visto dai sensori.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    /// Tempo di missione [s].
    pub t: f64,
    pub pos_ecef: Vector3<f64>,
    /// Velocita' relativa alla Terra rotante, in assi ECEF.
    pub vel_ecef: Vector3<f64>,
    /// Rotazione corpo -> inerziale (ECI).
    pub att_ib: UnitQuaternion<f64>,
    /// Velocita' angolare inerziale in assi corpo [rad/s].
    pub omega_b: Vector3<f64>,
    /// Forza specifica (forze non gravitazionali / massa) in assi corpo [m/s^2].
    pub specific_force_b: Vector3<f64>,
    /// Quota geometrica sopra la sfera di raggio RE [m].
    pub altitude: f64,
}

pub trait Sensor {
    type Out;
    fn rate_hz(&self) -> f64;
    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<Self::Out>;
}

/// Campione gaussiano N(0, sigma^2).
pub(crate) fn gauss(rng: &mut ChaCha8Rng, sigma: f64) -> f64 {
    let z: f64 = StandardNormal.sample(rng);
    sigma * z
}

/// Vettore con componenti indipendenti N(0, sigma^2).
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

    pub fn truth(altitude: f64) -> Truth {
        Truth {
            t: 1.25,
            pos_ecef: Vector3::new(6.4e6, 1.0e3, -2.0e3),
            vel_ecef: Vector3::new(1.0, -2.0, 3.0),
            att_ib: UnitQuaternion::identity(),
            omega_b: Vector3::new(0.01, -0.02, 0.03),
            specific_force_b: Vector3::new(9.8, 0.1, -0.2),
            altitude,
        }
    }

    /// Media e deviazione standard campionaria.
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
    }
}
