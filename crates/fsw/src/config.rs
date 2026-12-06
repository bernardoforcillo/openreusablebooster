//! Parametri d'avvio del FSW: il veicolo che conosce, il pad e lo stato di
//! consegna della navigazione.
//!
//! Le formule di massa e motore ripetono `MassModel::properties` e
//! `LinearEngine` del simulatore: il FSW non puo' dipendere da `sim-models`, e
//! il Task 5 confronta i due lati numericamente.

use crate::env::G0;
use core::f64::consts::PI;

/// Punti massimi della tabella `ca0(Mach)`.
pub const MAX_AERO_POINTS: usize = 16;

/// Dati del veicolo noti a bordo. Unita' SI, angoli in radianti; asse corpo +x
/// verso la punta, x = 0 all'ugello.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleParams {
    /// Massa a secco, kg.
    pub dry_mass: f64,
    /// Baricentro a secco dall'ugello, m.
    pub dry_cg_x: f64,
    /// Momento d'inerzia trasversale (yy) a secco attorno al cg a secco, kg m^2.
    pub dry_inertia_t: f64,
    /// Raggio interno del serbatoio, m.
    pub tank_radius: f64,
    /// Fondo del serbatoio dall'ugello, m.
    pub tank_bottom_x: f64,
    /// Densita' media del propellente, kg/m^3.
    pub prop_density: f64,
    /// Spinta nel vuoto alla manetta 1, N.
    pub thrust_vac: f64,
    /// Impulso specifico nel vuoto, s.
    pub isp_vac: f64,
    /// Area di uscita dell'ugello, m^2.
    pub exit_area: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
    /// Ritardo tra il comando d'accensione e la spinta, s.
    pub ignition_delay_s: f64,
    /// Costante di tempo del primo ordine della manetta, s.
    pub throttle_tau_s: f64,
    /// Escursione massima del gimbal per asse, rad.
    pub gimbal_max_rad: f64,
    /// Velocita' massima del gimbal, rad/s.
    pub gimbal_rate_rad_s: f64,
    /// Area di riferimento aerodinamica, m^2.
    pub ref_area: f64,
    /// Nodi Mach della tabella `ca0` (crescenti); validi i primi `ca0_len`.
    pub ca0_mach: [f64; MAX_AERO_POINTS],
    /// Coefficiente assiale a incidenza nulla (modulo) ai nodi `ca0_mach`.
    pub ca0: [f64; MAX_AERO_POINTS],
    pub ca0_len: usize,
}

/// Massa, baricentro e inerzia trasversale con un dato propellente.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProps {
    /// kg.
    pub mass: f64,
    /// Baricentro combinato dall'ugello, m.
    pub cg_x: f64,
    /// Inerzia trasversale (yy) attorno al cg combinato, kg m^2.
    pub inertia_t: f64,
}

impl VehicleParams {
    /// Massa, baricentro e inerzia trasversale con `prop_mass` kg di
    /// propellente: cilindro pieno sul fondo del serbatoio, piu' il teorema
    /// degli assi paralleli (come `MassModel::properties`).
    pub fn mass_props(&self, prop_mass: f64) -> MassProps {
        let mp = prop_mass.max(0.0);
        if mp == 0.0 {
            return MassProps {
                mass: self.dry_mass,
                cg_x: self.dry_cg_x,
                inertia_t: self.dry_inertia_t,
            };
        }
        let r2 = self.tank_radius * self.tank_radius;
        let h = mp / (self.prop_density * PI * r2);
        let xp = self.tank_bottom_x + 0.5 * h;
        let mass = self.dry_mass + mp;
        let cg_x = (self.dry_mass * self.dry_cg_x + mp * xp) / mass;
        let ip_t = mp * (3.0 * r2 + h * h) / 12.0;
        let dd = self.dry_cg_x - cg_x;
        let dp = xp - cg_x;
        let shift = self.dry_mass * dd * dd + mp * dp * dp;
        MassProps {
            mass,
            cg_x,
            inertia_t: self.dry_inertia_t + ip_t + shift,
        }
    }

    /// `ca0(Mach)` per interpolazione lineare, saturata ai nodi estremi (NaN
    /// vale il primo nodo; tabella vuota vale 0).
    pub fn ca0_at(&self, mach: f64) -> f64 {
        let n = self.ca0_len.min(MAX_AERO_POINTS);
        if n == 0 {
            return 0.0;
        }
        let (xs, ys) = (&self.ca0_mach[..n], &self.ca0[..n]);
        if mach.is_nan() || mach <= xs[0] {
            return ys[0];
        }
        if mach >= xs[n - 1] {
            return ys[n - 1];
        }
        for i in 1..n {
            if mach <= xs[i] {
                let (x0, x1) = (xs[i - 1], xs[i]);
                let u = (mach - x0) / (x1 - x0);
                return ys[i - 1] + u * (ys[i] - ys[i - 1]);
            }
        }
        ys[n - 1]
    }

    /// Spinta con la manetta reale `throttle` e la pressione ambiente `p_amb`
    /// (Pa), come `LinearEngine`: manetta <= 0 (o NaN) vale motore spento,
    /// altrimenti la manetta e' limitata a `[min, max]` e la spinta non e' mai
    /// negativa.
    pub fn thrust(&self, throttle: f64, p_amb: f64) -> f64 {
        if throttle.is_nan() || throttle <= 0.0 {
            return 0.0;
        }
        let thr = throttle.clamp(self.min_throttle, self.max_throttle);
        (thr * self.thrust_vac - p_amb * self.exit_area).max(0.0)
    }

    /// Portata di propellente (positiva) con la manetta reale `throttle`, kg/s.
    pub fn mdot(&self, throttle: f64) -> f64 {
        if throttle.is_nan() || throttle <= 0.0 {
            return 0.0;
        }
        let thr = throttle.clamp(self.min_throttle, self.max_throttle);
        thr * self.thrust_vac / (self.isp_vac * G0)
    }
}

/// Veicolo di `vehicles/booster.toml`, copiato come letterali per i test
/// in-file del crate. `ca0` e' il modulo della colonna aoa = 180° della
/// tabella `ca`.
#[cfg(test)]
pub(crate) fn booster() -> VehicleParams {
    let mut ca0_mach = [0.0; MAX_AERO_POINTS];
    let mut ca0 = [0.0; MAX_AERO_POINTS];
    let mach = [0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0];
    let ca = [
        0.30, 0.30, 0.35, 0.55, 0.80, 1.15, 1.20, 1.10, 0.90, 0.70, 0.50, 0.35,
    ];
    ca0_mach[..12].copy_from_slice(&mach);
    ca0[..12].copy_from_slice(&ca);
    VehicleParams {
        dry_mass: 22200.0,
        dry_cg_x: 15.0,
        dry_inertia_t: 3.0e6,
        tank_radius: 1.83,
        tank_bottom_x: 2.0,
        prop_density: 1000.0,
        thrust_vac: 914e3,
        isp_vac: 311.0,
        exit_area: 0.68,
        min_throttle: 0.40,
        max_throttle: 1.0,
        ignition_delay_s: 0.2,
        throttle_tau_s: 0.1,
        gimbal_max_rad: 5.0f64.to_radians(),
        gimbal_rate_rad_s: 20.0f64.to_radians(),
        ref_area: 10.52,
        ca0_mach,
        ca0,
        ca0_len: 12,
    }
}

/// Legge di guida laterale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LateralLaw {
    /// Cascata posizione -> velocita' (legge del verdetto M1).
    Cascade,
    /// ZEM/ZEV, per confronto.
    ZemZev,
}

/// Configurazione d'avvio del FSW, caricata prima del volo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FswConfig {
    pub vehicle: VehicleParams,
    /// Latitudine (sferica) del pad, rad.
    pub pad_lat_rad: f64,
    /// Longitudine del pad, rad.
    pub pad_lon_rad: f64,
    /// Stato di consegna della navigazione.
    pub init: msgs::NavInit,
    pub lateral: LateralLaw,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_mass_props() {
        let v = booster();
        let m = v.mass_props(0.0);
        assert_eq!(m.mass, 22200.0);
        assert_eq!(m.cg_x, 15.0);
        assert_eq!(m.inertia_t, 3e6);
        assert_eq!(
            m,
            MassProps {
                mass: v.dry_mass,
                cg_x: v.dry_cg_x,
                inertia_t: v.dry_inertia_t
            }
        );
    }

    #[test]
    fn ca0_interpolates_and_clamps() {
        let mut v = booster();
        v.ca0_mach[..2].copy_from_slice(&[0.0, 1.0]);
        v.ca0[..2].copy_from_slice(&[0.30, 1.20]);
        v.ca0_len = 2;
        assert!((v.ca0_at(0.5) - 0.75).abs() < 1e-15);
        assert_eq!(v.ca0_at(-1.0), 0.30);
        assert_eq!(v.ca0_at(9.0), 1.20);
    }

    #[test]
    fn booster_ca0_nodes() {
        let v = booster();
        assert_eq!(v.ca0_at(0.0), 0.30);
        assert_eq!(v.ca0_at(1.1), 1.20);
        assert!((v.ca0_at(1.05) - 1.175).abs() < 1e-12);
        assert_eq!(v.ca0_at(f64::NAN), 0.30);
        let mut e = v;
        e.ca0_len = 0;
        assert_eq!(e.ca0_at(1.0), 0.0);
    }

    #[test]
    fn mass_props_grow_with_propellant() {
        let v = booster();
        let p = v.mass_props(10000.0);
        let h = 10000.0 / (1000.0 * PI * 1.83 * 1.83);
        let cg = (22200.0 * 15.0 + 10000.0 * (2.0 + h / 2.0)) / 32200.0;
        assert_eq!(p.mass, 32200.0);
        assert!((p.cg_x - cg).abs() < 1e-9);
        assert!(p.inertia_t > v.dry_inertia_t);
        assert_eq!(v.mass_props(-5.0), v.mass_props(0.0));
    }

    #[test]
    fn engine_thrust_and_mdot() {
        let v = booster();
        assert_eq!(v.thrust(0.0, 0.0), 0.0);
        assert_eq!(v.thrust(f64::NAN, 0.0), 0.0);
        assert_eq!(v.mdot(-1.0), 0.0);
        // Manetta limitata al minimo e contropressione al livello del mare.
        assert_eq!(v.thrust(0.1, 101325.0), v.thrust(0.4, 101325.0));
        assert!((v.thrust(1.0, 101325.0) - (914e3 - 101325.0 * 0.68)).abs() < 1e-6);
        assert!((v.mdot(1.0) - 914e3 / (311.0 * G0)).abs() < 1e-9);
        // Mai negativa.
        assert_eq!(v.thrust(0.4, 1e7), 0.0);
    }
}
