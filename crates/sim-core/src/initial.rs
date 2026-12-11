//! Initial pose: position, inertial velocity and attitude from the scenario's
//! `[initial]` section.

use crate::scenario::{InitAttitude, InitFrame, InitialConfig};
use nalgebra::{Matrix3, Rotation3, Unit, UnitQuaternion, Vector3};
use sim_models::env::earth::{OMEGA_EARTH, RE, enu_basis, geodetic_to_ecef};

/// Pad location: latitude and longitude (rad) and the ECEF origin at zero
/// altitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PadGeometry {
    pub lat: f64,
    pub lon: f64,
    pub origin_ecef: Vector3<f64>,
}

/// Earth rotation vector in ECI/ECEF, rad/s.
pub(crate) fn earth_rate() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, OMEGA_EARTH)
}

/// Position (ECI = ECEF at t = 0), inertial velocity and body->inertial attitude.
///
/// `Pad` with `Tilt` reproduces the legacy `Simulation::initial_state` bit for
/// bit. `Local` expresses `vel_enu_mps` and the tilt in the ENU basis at the
/// start point (spherical latitude `asin(z/r)` and longitude `atan2(y, x)`).
/// `Prograde`/`Retrograde` point the body +x axis along/against the
/// air-relative velocity `vel_enu_mps - wind_enu_mps` of the chosen frame.
pub fn initial_pose(
    i: &InitialConfig,
    wind_enu_mps: [f64; 3],
    pad: &PadGeometry,
) -> (Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>) {
    // Position: the legacy operations in the legacy order.
    let pad_b = enu_basis(pad.lat, pad.lon);
    let pos = if i.offset_en_m == [0.0, 0.0] {
        geodetic_to_ecef(pad.lat, pad.lon, i.alt_m)
    } else {
        let [de, dn] = i.offset_en_m;
        let (e, n) = (pad_b.column(0).into_owned(), pad_b.column(1).into_owned());
        (pad.origin_ecef + e * de + n * dn).normalize() * (RE + i.alt_m)
    };
    let b = match i.frame {
        InitFrame::Pad => pad_b,
        InitFrame::Local => {
            let r = pos.norm();
            let lat = (pos.z / r).clamp(-1.0, 1.0).asin();
            let lon = pos.y.atan2(pos.x);
            enu_basis(lat, lon)
        }
    };
    let (e, n, u) = (
        b.column(0).into_owned(),
        b.column(1).into_owned(),
        b.column(2).into_owned(),
    );
    let vel = b * Vector3::from(i.vel_enu_mps) + earth_rate().cross(&pos);
    let att = match i.attitude {
        InitAttitude::Tilt => {
            let q0 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
                Matrix3::from_columns(&[u, e, n]),
            ));
            let az = i.tilt_azimuth_deg.to_radians();
            let h = n * az.cos() + e * az.sin();
            let axis = Unit::new_normalize(u.cross(&h));
            UnitQuaternion::from_axis_angle(&axis, i.tilt_deg.to_radians()) * q0
        }
        InitAttitude::Prograde | InitAttitude::Retrograde => {
            let air_enu = Vector3::from(i.vel_enu_mps) - Vector3::from(wind_enu_mps);
            let mut x = (b * air_enu).normalize();
            if i.attitude == InitAttitude::Retrograde {
                x = -x;
            }
            let ux = u.cross(&x);
            let y = if ux.norm() < 1e-9 { e } else { ux.normalize() };
            let z = x.cross(&y);
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
                Matrix3::from_columns(&[x, y, z]),
            ))
        }
    };
    (pos, vel, att)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::Scenario;

    const NOMINAL: &str = include_str!("../../../scenarios/landing_nominal.toml");

    fn pad_of(s: &Scenario) -> PadGeometry {
        let lat = s.pad_lat_deg.to_radians();
        let lon = s.pad_lon_deg.to_radians();
        PadGeometry {
            lat,
            lon,
            origin_ecef: geodetic_to_ecef(lat, lon, 0.0),
        }
    }

    /// Verbatim copy of the legacy `Simulation::initial_state` body.
    fn legacy_pose(
        i: &InitialConfig,
        pad_lat: f64,
        pad_lon: f64,
        pad_origin: Vector3<f64>,
    ) -> (Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>) {
        let b = enu_basis(pad_lat, pad_lon);
        let (e, n, u) = (
            b.column(0).into_owned(),
            b.column(1).into_owned(),
            b.column(2).into_owned(),
        );
        let pos = if i.offset_en_m == [0.0, 0.0] {
            geodetic_to_ecef(pad_lat, pad_lon, i.alt_m)
        } else {
            let [de, dn] = i.offset_en_m;
            (pad_origin + e * de + n * dn).normalize() * (RE + i.alt_m)
        };
        let vel = b * Vector3::from(i.vel_enu_mps) + earth_rate().cross(&pos);
        let q0 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
            Matrix3::from_columns(&[u, e, n]),
        ));
        let az = i.tilt_azimuth_deg.to_radians();
        let h = n * az.cos() + e * az.sin();
        let axis = Unit::new_normalize(u.cross(&h));
        let att = UnitQuaternion::from_axis_angle(&axis, i.tilt_deg.to_radians()) * q0;
        (pos, vel, att)
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn assert_same_bits(
        a: &(Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>),
        b: &(Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>),
    ) {
        assert_eq!(bits(a.0.as_slice()), bits(b.0.as_slice()), "position");
        assert_eq!(bits(a.1.as_slice()), bits(b.1.as_slice()), "velocity");
        assert_eq!(
            bits(a.2.coords.as_slice()),
            bits(b.2.coords.as_slice()),
            "attitude"
        );
    }

    /// Local ENU basis at a position (spherical latitude and longitude).
    fn local_basis(p: &Vector3<f64>) -> Matrix3<f64> {
        let r = p.norm();
        enu_basis((p.z / r).asin(), p.y.atan2(p.x))
    }

    fn angle(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
        a.cross(b).norm().atan2(a.dot(b))
    }

    #[test]
    fn pad_tilt_pose_matches_legacy_formula() {
        let s: Scenario = NOMINAL.parse().unwrap();
        let pad = pad_of(&s);
        let mut cases = vec![s.initial.clone()];
        let mut off = s.initial.clone();
        off.offset_en_m = [450.0, -300.0];
        cases.push(off.clone());
        // A tilted case too, so the tilt path is not only the identity.
        off.tilt_deg = 7.5;
        off.tilt_azimuth_deg = 120.0;
        off.vel_enu_mps = [12.0, -3.0, -250.0];
        cases.push(off);
        for i in &cases {
            assert_eq!(i.frame, InitFrame::Pad);
            assert_eq!(i.attitude, InitAttitude::Tilt);
            let got = initial_pose(i, s.env.wind_enu_mps, &pad);
            let want = legacy_pose(i, pad.lat, pad.lon, pad.origin_ecef);
            assert_same_bits(&got, &want);
        }
    }

    fn high_case(attitude: InitAttitude) -> (Scenario, PadGeometry) {
        let mut s: Scenario = NOMINAL.parse().unwrap();
        s.initial.frame = InitFrame::Local;
        s.initial.attitude = attitude;
        s.initial.offset_en_m = [50000.0, 0.0];
        s.initial.alt_m = 62000.0;
        s.initial.vel_enu_mps = [1100.0, 0.0, 900.0];
        s.env.wind_enu_mps = [0.0; 3];
        s.validate().unwrap();
        let pad = pad_of(&s);
        (s, pad)
    }

    #[test]
    fn prograde_aligns_body_x_with_air_velocity() {
        let (s, pad) = high_case(InitAttitude::Prograde);
        let (pos, _, att) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        let bl = local_basis(&pos);
        let x_enu = bl.transpose() * (att * Vector3::x());
        let want = Vector3::new(1100.0, 0.0, 900.0) / 1100.0f64.hypot(900.0);
        assert!((want.norm() * 1421.267 - 1421.267).abs() < 1e-9);
        assert!(
            (x_enu - want).amax() < 1e-12,
            "x_enu {x_enu:?} want {want:?}"
        );
        let y = att * Vector3::y();
        let u = bl.column(2).into_owned();
        assert!(y.dot(&u).abs() < 1e-12, "y.u = {}", y.dot(&u));
        // Right-handed and orthonormal.
        let z = att * Vector3::z();
        assert!(((att * Vector3::x()).cross(&y) - z).amax() < 1e-12);
    }

    #[test]
    fn retrograde_is_opposite() {
        let (s, pad) = high_case(InitAttitude::Prograde);
        let (pp, vp, qp) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        let (s, pad) = high_case(InitAttitude::Retrograde);
        let (pr, vr, qr) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        assert_eq!(pp, pr);
        assert_eq!(vp, vr);
        let xp = qp * Vector3::x();
        let xr = qr * Vector3::x();
        assert!((xp + xr).amax() < 1e-12, "{xp:?} {xr:?}");
        let u = local_basis(&pr).column(2).into_owned();
        assert!((qr * Vector3::y()).dot(&u).abs() < 1e-12);
        // Wind changes the air-relative direction: with a tailwind equal to
        // the horizontal speed, retrograde points straight down.
        let (mut s, pad) = high_case(InitAttitude::Retrograde);
        s.env.wind_enu_mps = [1100.0, 0.0, 0.0];
        s.validate().unwrap();
        let (p, _, q) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        let bl = local_basis(&p);
        let x_enu = bl.transpose() * (q * Vector3::x());
        assert!((x_enu - Vector3::new(0.0, 0.0, -1.0)).amax() < 1e-12);
        // Degenerate u x x: y falls back to the frame's east.
        let y_enu = bl.transpose() * (q * Vector3::y());
        assert!((y_enu - Vector3::x()).amax() < 1e-12, "{y_enu:?}");
    }

    #[test]
    fn local_frame_vertical_is_the_local_radial() {
        let mut s: Scenario = NOMINAL.parse().unwrap();
        s.initial.offset_en_m = [45000.0, 0.0];
        // alt_m = 0 is rejected by validate(); initial_pose takes it as is.
        s.initial.alt_m = 0.0;
        s.initial.vel_enu_mps = [0.0, 0.0, -100.0];
        let pad = pad_of(&s);

        s.initial.frame = InitFrame::Local;
        let (pos, vel, _) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        let r_hat = pos / pos.norm();
        let v_rel = vel - earth_rate().cross(&pos);
        let a = angle(&v_rel, &-r_hat);
        assert!(a < 1e-12, "local angle {a}");
        assert!((v_rel.norm() - 100.0).abs() < 1e-9, "{}", v_rel.norm());

        s.initial.frame = InitFrame::Pad;
        let (pos_p, vel_p, _) = initial_pose(&s.initial, s.env.wind_enu_mps, &pad);
        assert_eq!(pos_p, pos);
        let u_pad = enu_basis(pad.lat, pad.lon).column(2).into_owned();
        let v_rel = vel_p - earth_rate().cross(&pos_p);
        assert!(angle(&v_rel, &-u_pad) < 1e-12);
        let a = angle(&v_rel, &-r_hat);
        let want = u_pad.dot(&r_hat).clamp(-1.0, 1.0).acos();
        assert!((a - want).abs() < 1e-9, "pad angle {a} want {want}");
        eprintln!(
            "pad-vs-local radial angle: {:.6} deg ({a:.3e} rad)",
            a.to_degrees()
        );
        assert!(a > 1e-3, "pad and local frames must differ: {a}");
    }
}
