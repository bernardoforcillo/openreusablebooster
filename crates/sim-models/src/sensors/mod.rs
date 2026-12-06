//! Sensori simulati: IMU, GNSS e radar altimetro.
//!
//! Ogni sensore legge la verita' (`Truth`) e aggiunge rumore estratto da un
//! proprio `ChaCha8Rng`, seminato con `seed_from_u64(run_seed ^ ID)` dove `ID`
//! e' una costante diversa per ogni sensore: aggiungere un sensore non altera
//! le sequenze casuali degli altri.
//!
//! Due interfacce:
//! - [`Sensor`]: campionamento tipizzato (`Out` = il messaggio del sensore),
//!   comodo nei test dei singoli modelli;
//! - [`SensorModel`]: interfaccia object-safe usata dal loop di simulazione,
//!   che tiene i sensori in un `Vec<Box<dyn SensorModel>>`. Il loop legge
//!   frequenza (`rate_hz`), latenza (`latency_s`) e seme (`seed_id`) dal
//!   modello, quindi un nuovo sensore, o un decoratore di guasto che ne
//!   avvolge uno, non richiede modifiche al nucleo.
//!
//! La cadenza di campionamento e' decisa da chi chiama (il loop chiama il
//! sensore ogni `physics_hz / rate_hz` tick e consegna la misura al FSW dopo
//! `latency_s`, arrotondata al tick fisico). `sample` puo' restituire `None`
//! quando il sensore non ha una misura valida (es. radar fuori portata).

pub mod gnss;
pub mod imu;
pub mod radar;

pub use gnss::{Gnss, GnssConfig};
pub use imu::{Imu, ImuConfig};
pub use radar::{RadarAltimeter, RadarConfig};

use msgs::SensorFrame;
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
    /// Geometric altitude of the base point (nozzle exit plane, body x = 0,
    /// where the landing gear touches the ground) above the sphere of radius
    /// RE [m]. The radar altimeter is mounted there.
    pub base_altitude: f64,
}

pub trait Sensor {
    type Out;
    fn rate_hz(&self) -> f64;
    fn sample(&mut self, truth: &Truth, rng: &mut ChaCha8Rng) -> Option<Self::Out>;
}

/// Sensore visto dal loop di simulazione (object-safe).
pub trait SensorModel {
    /// Nome per i messaggi d'errore.
    fn name(&self) -> &str;
    /// Frequenza di campionamento, Hz (deve dividere `physics_hz`).
    fn rate_hz(&self) -> f64;
    /// Ritardo tra l'istante di misura e la consegna al FSW, s.
    fn latency_s(&self) -> f64;
    /// ID del seme: il generatore del sensore e' `run_seed ^ seed_id`.
    fn seed_id(&self) -> u64;
    /// Riporta il sensore allo stato d'accensione (es. estrae il bias
    /// iniziale) all'inizio di ogni corsa.
    fn reset(&mut self, rng: &mut ChaCha8Rng);
    /// Campiona la verita' e scrive la misura nel proprio campo di `out`;
    /// lo lascia invariato se non c'e' misura.
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame);
}

/// Controlla che un parametro di configurazione sia finito e `>= 0`.
pub(crate) fn check_nonneg(name: &str, v: f64) -> Result<(), String> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(format!("{name}: deve essere finito e >= 0"))
    }
}

/// Controlla che una frequenza sia finita e `> 0`.
pub(crate) fn check_rate(name: &str, v: f64) -> Result<(), String> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("{name}: deve essere finito e > 0"))
    }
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

    /// Truth with the base (nozzle exit) at the same altitude as the CG.
    pub fn truth(altitude: f64) -> Truth {
        truth_with_base(altitude, altitude)
    }

    /// Truth with CG altitude `altitude` and base altitude `base_altitude`.
    pub fn truth_with_base(altitude: f64, base_altitude: f64) -> Truth {
        Truth {
            t: 1.25,
            pos_ecef: Vector3::new(6.4e6, 1.0e3, -2.0e3),
            vel_ecef: Vector3::new(1.0, -2.0, 3.0),
            att_ib: UnitQuaternion::identity(),
            omega_b: Vector3::new(0.01, -0.02, 0.03),
            specific_force_b: Vector3::new(9.8, 0.1, -0.2),
            altitude,
            base_altitude,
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
