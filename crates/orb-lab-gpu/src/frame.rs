//! Pad-centred ENU frame, per-env kinematics and the initial state.
//!
//! The frame origin is on the sphere of radius `RE` directly below the pad;
//! x = East, y = North, z = Up. The frame rotates with the Earth, so
//! velocities are Earth-relative.

use crate::config::InitialCondition;
use nalgebra::{Matrix3, Rotation3, Unit, UnitQuaternion, Vector3};
use sim_models::env::earth::{OMEGA_EARTH, RE, enu_basis, geodetic_to_ecef};

/// The pad ENU frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PadFrame {
    pub lat_rad: f64,
    pub lon_rad: f64,
    /// Columns E, N, U expressed in ECEF (maps ENU to ECEF).
    pub c_ecef_enu: Matrix3<f64>,
    /// Frame origin: the point of the sphere below the pad, ECEF.
    pub origin_ecef: Vector3<f64>,
    /// Earth rate in ENU, `OMEGA_EARTH * spin_axis_enu`.
    pub omega_enu: Vector3<f64>,
    /// Earth spin axis in ENU, `(0, cos lat, sin lat)`.
    pub spin_axis_enu: Vector3<f64>,
}

/// Rigid-body kinematics of one env in pad ENU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kinematics {
    pub pos: Vector3<f64>,
    /// Earth-relative velocity.
    pub vel: Vector3<f64>,
    /// Body -> pad ENU.
    pub q_eb: UnitQuaternion<f64>,
    /// Inertial angular rate in body axes.
    pub omega_b: Vector3<f64>,
    pub prop_mass: f64,
    pub gear_pos: f64,
}

impl PadFrame {
    pub fn new(lat_deg: f64, lon_deg: f64) -> PadFrame {
        let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
        let spin_axis_enu = Vector3::new(0.0, lat.cos(), lat.sin());
        PadFrame {
            lat_rad: lat,
            lon_rad: lon,
            c_ecef_enu: enu_basis(lat, lon),
            origin_ecef: geodetic_to_ecef(lat, lon, 0.0),
            omega_enu: spin_axis_enu * OMEGA_EARTH,
            spin_axis_enu,
        }
    }

    pub fn enu_to_ecef(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.origin_ecef + self.c_ecef_enu * p
    }

    pub fn ecef_to_enu(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.c_ecef_enu.transpose() * (p - self.origin_ecef)
    }

    /// Altitude above the sphere, `(2·RE·p_u + |p|²) / (|p + R0| + RE)`: the
    /// same value as `|p + R0| − RE` without its cancellation.
    pub fn alt_sphere(&self, p: &Vector3<f64>) -> f64 {
        let r = Vector3::new(p.x, p.y, RE + p.z).norm();
        (2.0 * RE * p.z + p.norm_squared()) / (r + RE)
    }

    /// Local vertical at `p`, `normalize(p + R0)`.
    pub fn local_up(&self, p: &Vector3<f64>) -> Vector3<f64> {
        Vector3::new(p.x, p.y, RE + p.z).normalize()
    }

    /// Mirrors `sim_core::Simulation::initial_state` in pad ENU: the position
    /// on the sphere `alt_m` above the offset point, the Earth-relative
    /// velocity as given, and the attitude with body x = Up, y = East,
    /// z = North, tilted by `tilt_deg` about `Up × h`, with
    /// `h = N·cos az + E·sin az`.
    pub fn initial_state(&self, ic: &InitialCondition) -> Kinematics {
        let (e, n, u) = (Vector3::x(), Vector3::y(), Vector3::z());
        let [de, dn] = ic.offset_en_m;
        let pos = if ic.offset_en_m == [0.0, 0.0] {
            Vector3::new(0.0, 0.0, ic.alt_m)
        } else {
            // Point on the ray from the Earth centre through (de, dn, 0).
            let w = Vector3::new(de, dn, RE);
            let s = (RE + ic.alt_m) / w.norm();
            Vector3::new(de * s, dn * s, RE * s - RE)
        };
        let q0 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            Matrix3::from_columns(&[u, e, n]),
        ));
        let az = ic.tilt_azimuth_deg.to_radians();
        let h = n * az.cos() + e * az.sin();
        let axis = Unit::new_normalize(u.cross(&h));
        let q_eb = UnitQuaternion::from_axis_angle(&axis, ic.tilt_deg.to_radians()) * q0;
        Kinematics {
            pos,
            vel: Vector3::from(ic.vel_enu_mps),
            q_eb,
            omega_b: Vector3::from(ic.omega_b),
            prop_mass: ic.prop_mass_kg,
            gear_pos: ic.gear_pos,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enu_ecef_round_trip_and_origin() {
        let f = PadFrame::new(28.5, -80.6);
        let p = Vector3::new(123.0, -456.0, 789.0);
        assert!((f.ecef_to_enu(&f.enu_to_ecef(&p)) - p).norm() < 1e-8);
        assert_eq!(f.enu_to_ecef(&Vector3::zeros()), f.origin_ecef);
        assert!((f.origin_ecef.norm() - RE).abs() < 1e-8);
        assert!((f.local_up(&Vector3::zeros()) - Vector3::z()).norm() < 1e-15);
        assert_eq!(f.alt_sphere(&Vector3::new(0.0, 0.0, 42.0)), 42.0);
    }
}
