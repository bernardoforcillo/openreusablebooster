//! CPU twin of `env.wgsl`: US76 atmosphere, J2 gravity and the rotating-frame
//! (Coriolis and centrifugal) terms, all in pad ENU and f64.
//!
//! The models are the `sim-models` ones; this module only expresses them in
//! the pad-centred ENU frame, whose origin is on the sphere below the pad and
//! which rotates with the Earth.

use crate::frame::PadFrame;
use nalgebra::{UnitQuaternion, Vector3};
use sim_models::env::earth::{RE, geometric_to_geopotential};
use sim_models::env::{AtmoSample, Atmosphere, Gravity, PointMassJ2, UsStd1976, Vacuum};

/// US76 at the geometric altitude `alt_geometric_m` (converted to the
/// geopotential altitude the model expects), or vacuum when `on` is false.
pub fn atmosphere(on: bool, alt_geometric_m: f64) -> AtmoSample {
    let h = geometric_to_geopotential(alt_geometric_m);
    if on {
        UsStd1976.sample(h)
    } else {
        Vacuum.sample(h)
    }
}

/// Gravitational acceleration (point mass + J2) at pad-ENU position `p`,
/// expressed in pad ENU: `C_ecef_enuᵀ · g_ecef(origin + C_ecef_enu · p)`.
/// The field is symmetric about the spin axis, so ECEF serves as the
/// inertial frame of `accel_i` at any time.
pub fn gravity_enu(pad: &PadFrame, p: &Vector3<f64>) -> Vector3<f64> {
    pad.c_ecef_enu.transpose() * PointMassJ2::EARTH.accel_i(&pad.enu_to_ecef(p))
}

/// Apparent acceleration of the rotating pad frame on a body at `p` moving
/// at Earth-relative velocity `v`: `−2Ω×v − Ω×(Ω×(R0 + p))`, with
/// `R0 = (0, 0, RE)` the Earth centre to the frame origin.
pub fn frame_accel(pad: &PadFrame, p: &Vector3<f64>, v: &Vector3<f64>) -> Vector3<f64> {
    let w = pad.omega_enu;
    let r = Vector3::new(p.x, p.y, RE + p.z);
    -2.0 * w.cross(v) - w.cross(&w.cross(&r))
}

/// The Earth rate in body axes for the attitude `q_eb` (body → pad ENU):
/// `q_eb⁻¹ · Ω_enu`.
pub fn earth_rate_body(pad: &PadFrame, q_eb: &UnitQuaternion<f64>) -> Vector3<f64> {
    q_eb.inverse_transform_vector(&pad.omega_enu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Rotation3};
    use sim_models::env::OMEGA_EARTH;

    #[test]
    fn earth_rate_body_rotates_into_body_axes() {
        let pad = PadFrame::new(28.5, -80.6);
        assert_eq!(
            earth_rate_body(&pad, &UnitQuaternion::identity()),
            pad.omega_enu
        );
        // Body x = Up, y = East, z = North: Ω_b = ω·(sin lat, 0, cos lat).
        let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            Matrix3::from_columns(&[Vector3::z(), Vector3::x(), Vector3::y()]),
        ));
        let w = earth_rate_body(&pad, &q);
        let want = OMEGA_EARTH * Vector3::new(pad.lat_rad.sin(), 0.0, pad.lat_rad.cos());
        assert!((w - want).norm() <= 1e-18, "{w:?} want {want:?}");
    }

    #[test]
    fn atmosphere_uses_geopotential_altitude() {
        // 11 km geopotential is the tropopause (216.65 K).
        let z = RE * 11_000.0 / (RE - 11_000.0);
        let a = atmosphere(true, z);
        assert!((a.temperature - 216.65).abs() <= 1e-9, "{}", a.temperature);
        let v = atmosphere(false, z);
        assert_eq!((v.density, v.pressure, v.speed_of_sound), (0.0, 0.0, 0.0));
    }
}
