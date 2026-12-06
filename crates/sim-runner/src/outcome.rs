//! Landing success criteria, judged on the true state at ground contact.

use sim_core::sim::TouchdownState;

/// Touchdown tolerances, all evaluated at the CG contact (Decision 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    pub max_vertical_speed_mps: f64,
    pub max_horizontal_speed_mps: f64,
    pub max_tilt_deg: f64,
    /// Transverse angular rate `hypot(ω_y, ω_z)`, deg/s.
    pub max_rate_deg_s: f64,
    /// Horizontal distance from the pad, m.
    pub max_offset_m: f64,
}

impl Tolerances {
    /// M1 tolerances, fixed before measuring (Decision 8).
    pub const M1: Tolerances = Tolerances {
        max_vertical_speed_mps: 3.0,
        max_horizontal_speed_mps: 1.5,
        max_tilt_deg: 5.0,
        max_rate_deg_s: 5.0,
        max_offset_m: 10.0,
    };
}

/// `true` if every touchdown quantity is within `tol` and propellant is left.
/// Written so that a NaN quantity always fails.
pub fn landed_within(td: &TouchdownState, tol: &Tolerances) -> bool {
    let v = td.vel_enu;
    let rate = td.omega_b.y.hypot(td.omega_b.z).to_degrees();
    v.z.abs() <= tol.max_vertical_speed_mps
        && v.x.hypot(v.y) <= tol.max_horizontal_speed_mps
        && td.tilt_deg <= tol.max_tilt_deg
        && rate <= tol.max_rate_deg_s
        && td.horiz_offset_m <= tol.max_offset_m
        && td.prop_mass > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    fn good() -> TouchdownState {
        TouchdownState {
            t: 30.0,
            vel_enu: Vector3::new(0.5, -0.5, -2.0),
            tilt_deg: 1.0,
            horiz_offset_m: 3.0,
            prop_mass: 100.0,
            alt: 0.0,
            omega_b: Vector3::new(0.3, 0.02, -0.02),
        }
    }

    #[test]
    fn m1_values() {
        let t = Tolerances::M1;
        assert_eq!(
            [
                t.max_vertical_speed_mps,
                t.max_horizontal_speed_mps,
                t.max_tilt_deg,
                t.max_rate_deg_s,
                t.max_offset_m
            ],
            [3.0, 1.5, 5.0, 5.0, 10.0]
        );
    }

    #[test]
    fn each_tolerance_is_checked() {
        let tol = Tolerances::M1;
        assert!(landed_within(&good(), &tol));
        // Roll rate (omega_x) is not part of the criterion.
        let mut td = good();
        td.omega_b.x = 10.0;
        assert!(landed_within(&td, &tol));

        let rate = 5.1f64.to_radians() / 2f64.sqrt();
        let bad: [fn(&mut TouchdownState); 8] = [
            |t| t.vel_enu.z = -3.01,
            |t| t.vel_enu.x = 1.51,
            |t| t.tilt_deg = 5.01,
            |t| t.horiz_offset_m = 10.01,
            |t| t.prop_mass = 0.0,
            |t| t.vel_enu.z = f64::NAN,
            |t| t.tilt_deg = f64::NAN,
            |t| t.omega_b.y = f64::NAN,
        ];
        for (i, f) in bad.iter().enumerate() {
            let mut td = good();
            f(&mut td);
            assert!(!landed_within(&td, &tol), "case {i}");
        }
        let mut td = good();
        td.omega_b = Vector3::new(0.0, rate, rate);
        assert!(!landed_within(&td, &tol));
        td.omega_b = Vector3::new(0.0, 0.95 * rate, 0.95 * rate);
        assert!(landed_within(&td, &tol));
    }
}
