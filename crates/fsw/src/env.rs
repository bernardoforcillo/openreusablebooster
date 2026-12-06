//! Ambiente noto a bordo: Terra sferica rotante, gravita' J2, atmosfera US76
//! nei primi 20 km e frame ENU del pad.
//!
//! Le formule ripetono quelle dei modelli del simulatore (`PointMassJ2`,
//! `UsStd1976`, `earth::enu_basis`): il FSW non puo' dipendere da
//! `sim-models`, e il Task 5 confronta i due lati numericamente.

use crate::math::{Mat3, Quat, Vec3};

/// Velocita' angolare della Terra, rad/s.
pub const OMEGA_EARTH: f64 = 7.2921159e-5;
/// Raggio terrestre equatoriale (Terra sferica), m.
pub const RE: f64 = 6378137.0;
/// Parametro gravitazionale terrestre, m^3/s^2.
pub const MU: f64 = 3.986004418e14;
/// Coefficiente zonale J2.
pub const J2: f64 = 1.08262668e-3;
/// Accelerazione di gravita' standard, m/s^2.
pub const G0: f64 = 9.80665;

const R_AIR: f64 = 287.05287;
const GAMMA: f64 = 1.4;
const P0: f64 = 101_325.0;
const T0: f64 = 288.15;
/// Gradiente termico della troposfera, K/m.
const LAPSE0: f64 = -0.0065;
/// Base della tropopausa (quota geopotenziale), m.
const H_TROPO: f64 = 11_000.0;
/// Limite superiore del modello (quota geopotenziale), m.
const H_MAX: f64 = 20_000.0;

/// Gravita' (punto massa piu' J2) in ECEF, m/s^2. Stessa formula di
/// `PointMassJ2::accel_i`: il campo e' assialsimmetrico, quindi vale in
/// qualsiasi frame con l'asse z sull'asse terrestre.
pub fn gravity_ecef(p: Vec3) -> Vec3 {
    let r2 = p.dot(p);
    let r = libm::sqrt(r2);
    let f = -MU / (r2 * r);
    let central = p.scale(f);
    let q = RE / r;
    let k = 1.5 * J2 * (q * q);
    let z2 = p.z * p.z / r2;
    Vec3::new(
        f * p.x * k * (1.0 - 5.0 * z2),
        f * p.y * k * (1.0 - 5.0 * z2),
        f * p.z * k * (3.0 - 5.0 * z2),
    ) + central
}

/// Stato dell'atmosfera a una quota.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmo {
    /// Pa.
    pub pressure: f64,
    /// kg/m^3.
    pub density: f64,
    /// K.
    pub temperature: f64,
    /// m/s.
    pub speed_of_sound: f64,
}

/// Atmosfera US Standard 1976 alla quota GEOMETRICA `alt_m`, convertita in
/// geopotenziale con `RE·z/(RE+z)`. Solo gli strati 0–11 km e 11–20 km
/// (geopotenziali): fuori range la quota e' saturata a 0 e a 20 km, e NaN vale
/// 0, quindi i valori restano sempre finiti.
pub fn atmosphere(alt_m: f64) -> Atmo {
    let h = if alt_m.is_nan() {
        0.0
    } else {
        // Si satura la quota geometrica prima della conversione, che perde
        // senso per z <= -RE e da' NaN per z infinita.
        let z = alt_m.clamp(0.0, 1.0e7);
        (RE * z / (RE + z)).clamp(0.0, H_MAX)
    };
    let expo = -G0 / (R_AIR * LAPSE0);
    let (temperature, pressure) = if h <= H_TROPO {
        let t = T0 + LAPSE0 * h;
        (t, P0 * libm::pow(t / T0, expo))
    } else {
        let t11 = T0 + LAPSE0 * H_TROPO;
        let p11 = P0 * libm::pow(t11 / T0, expo);
        (t11, p11 * libm::exp(-G0 * (h - H_TROPO) / (R_AIR * t11)))
    };
    Atmo {
        pressure,
        density: pressure / (R_AIR * temperature),
        temperature,
        speed_of_sound: libm::sqrt(GAMMA * R_AIR * temperature),
    }
}

/// Frame ENU del pad, fisso alla Terra, sulla sfera di raggio `RE`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadFrame {
    /// Origine del frame (il pad a quota 0) in ECEF, m.
    pub origin_ecef: Vec3,
    /// Colonne E, N, U espresse in ECEF: porta un vettore da ENU a ECEF.
    pub c_enu_ecef: Mat3,
}

impl PadFrame {
    /// Pad a latitudine e longitudine (sferiche) in radianti.
    pub fn new(lat_rad: f64, lon_rad: f64) -> Self {
        let (sl, cl) = (libm::sin(lat_rad), libm::cos(lat_rad));
        let (so, co) = (libm::sin(lon_rad), libm::cos(lon_rad));
        let e = Vec3::new(-so, co, 0.0);
        let n = Vec3::new(-sl * co, -sl * so, cl);
        let u = Vec3::new(cl * co, cl * so, sl);
        PadFrame {
            origin_ecef: Vec3::new(RE * cl * co, RE * cl * so, RE * sl),
            c_enu_ecef: Mat3::from_cols(e, n, u),
        }
    }

    /// Punto ECEF -> ENU del pad.
    pub fn to_enu(&self, p_ecef: Vec3) -> Vec3 {
        self.vec_to_enu(p_ecef - self.origin_ecef)
    }

    /// Punto ENU del pad -> ECEF.
    pub fn to_ecef(&self, p_enu: Vec3) -> Vec3 {
        self.origin_ecef + self.vec_to_ecef(p_enu)
    }

    /// Vettore (velocita', forza, ...) da assi ECEF ad assi ENU.
    pub fn vec_to_enu(&self, v_ecef: Vec3) -> Vec3 {
        self.c_enu_ecef.transpose().mul_vec(v_ecef)
    }

    /// Vettore da assi ENU ad assi ECEF.
    pub fn vec_to_ecef(&self, v_enu: Vec3) -> Vec3 {
        self.c_enu_ecef.mul_vec(v_enu)
    }

    /// Quota sopra la sfera di raggio `RE` di un punto ENU, m.
    pub fn altitude(&self, p_enu: Vec3) -> f64 {
        self.to_ecef(p_enu).norm() - RE
    }

    /// Velocita' angolare della Terra in assi ENU, rad/s.
    pub fn earth_rate_enu(&self) -> Vec3 {
        self.vec_to_enu(Vec3::new(0.0, 0.0, OMEGA_EARTH))
    }

    /// Gravita' apparente nel frame rotante in assi ENU: gravita' piu' il
    /// termine centrifugo `−ω × (ω × r)`, cioe' la gravita' privata della
    /// parte che serve a tenere il punto in rotazione con la Terra. Il
    /// termine di Coriolis dipende dalla velocita' e non e' incluso.
    pub fn gravity_enu(&self, p_enu: Vec3) -> Vec3 {
        let r = self.to_ecef(p_enu);
        let w = Vec3::new(0.0, 0.0, OMEGA_EARTH);
        self.vec_to_enu(gravity_ecef(r) - w.cross(w.cross(r)))
    }

    /// Quaternione da ENU a ECEF (`q_ecef_enu().to_mat() == c_enu_ecef`).
    pub fn q_ecef_enu(&self) -> Quat {
        Quat::from_mat(&self.c_enu_ecef)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atmosphere_sea_level() {
        let a = atmosphere(0.0);
        assert!((a.pressure - 101325.0).abs() < 1e-6);
        assert!((a.density / 1.225 - 1.0).abs() < 1e-3);
        assert!((a.speed_of_sound / 340.29 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn atmosphere_tropopause() {
        let z = RE * 11000.0 / (RE - 11000.0);
        let a = atmosphere(z);
        assert!((a.temperature - 216.65).abs() < 1e-6);
        assert!((a.pressure / 22632.1 - 1.0).abs() < 5e-4);
    }

    #[test]
    fn atmosphere_out_of_range_is_finite() {
        for h in [-500.0, 30_000.0, f64::NAN] {
            let a = atmosphere(h);
            assert!(a.pressure.is_finite() && a.density.is_finite() && a.density >= 0.0);
        }
    }

    #[test]
    fn atmosphere_clamps_to_edges() {
        assert_eq!(atmosphere(-500.0), atmosphere(0.0));
        let top = atmosphere(RE * 20_000.0 / (RE - 20_000.0));
        for h in [30_000.0, 1e9, f64::INFINITY] {
            let a = atmosphere(h);
            assert!((a.pressure / top.pressure - 1.0).abs() < 1e-12);
        }
        // US76 a 20 km geopotenziali: ~5474.9 Pa.
        assert!((top.pressure / 5474.9 - 1.0).abs() < 5e-4);
        assert_eq!(atmosphere(f64::NAN), atmosphere(0.0));
    }

    #[test]
    fn gravity_equator_and_pole() {
        assert!((gravity_ecef(Vec3::new(RE, 0.0, 0.0)).norm() / 9.814197 - 1.0).abs() < 1e-7);
        assert!((gravity_ecef(Vec3::new(0.0, 0.0, RE)).norm() / 9.766462 - 1.0).abs() < 1e-7);
    }

    #[test]
    fn pad_frame_roundtrip_and_altitude() {
        let p = PadFrame::new(28.5f64.to_radians(), (-80.6f64).to_radians());
        let x = Vec3::new(120.0, -40.0, 3000.0);
        assert!((p.to_enu(p.to_ecef(x)) - x).norm() < 1e-6);
        assert!((p.altitude(Vec3::new(0.0, 0.0, 100.0)) - 100.0).abs() < 1e-6);
    }

    #[test]
    fn pad_frame_is_orthonormal_and_quat_matches() {
        let p = PadFrame::new(28.5f64.to_radians(), (-80.6f64).to_radians());
        let c = p.c_enu_ecef;
        let i = c.transpose().mul(&c);
        for (r, row) in i.m.iter().enumerate() {
            for (k, x) in row.iter().enumerate() {
                let e = if r == k { 1.0 } else { 0.0 };
                assert!((x - e).abs() < 1e-15);
            }
        }
        // U lungo la verticale del pad, origine sulla sfera.
        let u = p.vec_to_ecef(Vec3::new(0.0, 0.0, 1.0));
        assert!((u - p.origin_ecef.normalized()).norm() < 1e-15);
        assert!((p.origin_ecef.norm() - RE).abs() < 1e-6);
        let v = Vec3::new(1.0, -2.0, 0.5);
        assert!((p.q_ecef_enu().rotate(v) - p.vec_to_ecef(v)).norm() < 1e-14);
        // La rotazione terrestre in ENU: nessuna componente Est.
        let w = p.earth_rate_enu();
        assert!(w.x.abs() < 1e-20 && (w.norm() - OMEGA_EARTH).abs() < 1e-18);
    }

    #[test]
    fn gravity_enu_includes_centrifugal_term() {
        // All'equatore il termine centrifugo riduce la gravita' di Ω²RE.
        let p = PadFrame::new(0.0, 0.0);
        let g = p.gravity_enu(Vec3::ZERO);
        let g0 = gravity_ecef(Vec3::new(RE, 0.0, 0.0)).norm();
        assert!((g.z + (g0 - OMEGA_EARTH * OMEGA_EARTH * RE)).abs() < 1e-12);
        assert!(g.x.abs() < 1e-12 && g.y.abs() < 1e-12);
        // Al polo il termine centrifugo e' nullo.
        let p = PadFrame::new(core::f64::consts::FRAC_PI_2, 0.0);
        let g = p.gravity_enu(Vec3::ZERO);
        assert!((g.norm() - gravity_ecef(Vec3::new(0.0, 0.0, RE)).norm()).abs() < 1e-12);
    }
}
