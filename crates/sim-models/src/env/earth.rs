//! Terra sferica rotante: frame ECI/ECEF/ENU.

use nalgebra::{Matrix3, Vector3};

pub const OMEGA_EARTH: f64 = 7.2921159e-5;
/// Raggio terrestre equatoriale [m] (Terra sferica).
pub const RE: f64 = 6378137.0;

fn rot_z(angle: f64) -> Matrix3<f64> {
    let (s, c) = angle.sin_cos();
    Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
}

/// ECI -> ECEF all'istante t (a t = 0 i frame coincidono).
pub fn eci_to_ecef(p: &Vector3<f64>, t: f64) -> Vector3<f64> {
    rot_z(-OMEGA_EARTH * t) * p
}

/// ECEF -> ECI all'istante t.
pub fn ecef_to_eci(p: &Vector3<f64>, t: f64) -> Vector3<f64> {
    rot_z(OMEGA_EARTH * t) * p
}

/// Geodetiche (sferiche) -> ECEF. lat, lon in rad, alt in m.
pub fn geodetic_to_ecef(lat: f64, lon: f64, alt: f64) -> Vector3<f64> {
    let r = RE + alt;
    Vector3::new(
        r * lat.cos() * lon.cos(),
        r * lat.cos() * lon.sin(),
        r * lat.sin(),
    )
}

/// Quota sopra la sfera di raggio RE.
pub fn altitude(p_ecef: &Vector3<f64>) -> f64 {
    p_ecef.norm() - RE
}

/// Quota geometrica -> quota geopotenziale, `RE * z / (RE + z)`.
///
/// `Atmosphere::sample` vuole la quota geopotenziale: convertire con questa
/// funzione prima di chiamarlo.
pub fn geometric_to_geopotential(z: f64) -> f64 {
    RE * z / (RE + z)
}

/// Matrice con colonne E, N, U espresse in ECEF.
pub fn enu_basis(lat: f64, lon: f64) -> Matrix3<f64> {
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    let e = Vector3::new(-so, co, 0.0);
    let n = Vector3::new(-sl * co, -sl * so, cl);
    let u = Vector3::new(cl * co, cl * so, sl);
    Matrix3::from_columns(&[e, n, u])
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eci_ecef_roundtrip() {
        let p = Vector3::new(1.2e6, -4.5e6, 3.3e6);
        let q = ecef_to_eci(&eci_to_ecef(&p, 3600.0), 3600.0);
        assert!((q - p).norm() < 1e-6);
    }

    #[test]
    fn frames_coincide_at_t0() {
        let p = Vector3::new(1.0, 2.0, 3.0);
        assert_eq!(eci_to_ecef(&p, 0.0), p);
    }

    #[test]
    fn inertial_x_rotates_westward_in_ecef() {
        let t = 1000.0;
        let q = eci_to_ecef(&Vector3::new(1.0, 0.0, 0.0), t);
        assert_relative_eq!(q.y, -(OMEGA_EARTH * t).sin(), epsilon = 1e-15);
    }

    #[test]
    fn geopotential_altitude() {
        assert_eq!(geometric_to_geopotential(0.0), 0.0);
        // 86 km geometrici = 84852 m geopotenziali (US76 usa r0 = 6356766 m;
        // con il raggio sferico RE la differenza e' ~5e-5).
        assert_relative_eq!(
            geometric_to_geopotential(86_000.0),
            84_852.0,
            max_relative = 1e-4
        );
        assert_relative_eq!(
            geometric_to_geopotential(11_000.0),
            RE * 11_000.0 / (RE + 11_000.0),
            epsilon = 1e-9
        );
        assert!(geometric_to_geopotential(-100.0) < -100.0);
    }

    #[test]
    fn geodetic_altitude_and_enu() {
        let p = geodetic_to_ecef(0.5, 1.0, 1234.0);
        assert_relative_eq!(altitude(&p), 1234.0, epsilon = 1e-6);
        let b = enu_basis(0.5, 1.0);
        assert_relative_eq!(
            (b.transpose() * b - Matrix3::identity()).norm(),
            0.0,
            epsilon = 1e-14
        );
        assert_relative_eq!((b.column(2) - p.normalize()).norm(), 0.0, epsilon = 1e-12);
        // E x N = U
        assert_relative_eq!(
            (b.column(0).cross(&b.column(1)) - b.column(2)).norm(),
            0.0,
            epsilon = 1e-14
        );
    }
}
