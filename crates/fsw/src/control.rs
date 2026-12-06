//! Attitude control through the engine gimbal.
//!
//! The controller turns an attitude error and the measured body rate into a
//! gimbal command `[pitch, yaw]`. There is no roll control: roll about the
//! thrust axis is not observable in this descent and the gimbal cannot act on it.
//!
//! Sign convention (same as the simulator): the thrust torque about the CG is
//! `tau_y = -x_cg * T * sin(dp)` and `tau_z = -x_cg * T * sin(dy) * cos(dp)`.

use crate::math::{Quat, Vec3};

/// Attitude proportional gain, s^-2.
pub const KP: f64 = 2.25;
/// Rate damping gain, s^-1.
pub const KD: f64 = 2.4;
/// Saturation of the commanded body rate, rad/s.
pub const OMEGA_CMD_MAX: f64 = 0.2;
/// Maximum gimbal change per control cycle, rad (0.2 degrees).
pub const GIMBAL_STEP_MAX_RAD: f64 = 0.2 * core::f64::consts::PI / 180.0;
/// Below this thrust, N, the gimbal has no authority and the command is held.
const MIN_THRUST: f64 = 1000.0;

/// Gimbal attitude controller (pitch and yaw only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttitudeController {
    prev: [f64; 2],
}

impl Default for AttitudeController {
    fn default() -> Self {
        Self::new()
    }
}

impl AttitudeController {
    pub const fn new() -> Self {
        AttitudeController { prev: [0.0, 0.0] }
    }

    /// Forgets the previous command (gimbal centered).
    pub fn reset(&mut self) {
        self.prev = [0.0, 0.0];
    }

    /// Gimbal command `[pitch, yaw]` in radians.
    ///
    /// `q_nb` rotates body vectors into the navigation frame, `omega_b` is the
    /// body rate, `d_enu` the desired thrust direction (unit, ENU), `thrust`
    /// the thrust in N, `cg_x` the CG-to-gimbal lever arm in m, `inertia_t` the
    /// transverse inertia and `max_angle` the gimbal limit in rad.
    #[allow(clippy::too_many_arguments)] // signature fixed by the flight-software interface
    pub fn command(
        &mut self,
        q_nb: Quat,
        omega_b: Vec3,
        d_enu: Vec3,
        thrust: f64,
        cg_x: f64,
        inertia_t: f64,
        max_angle: f64,
    ) -> [f64; 2] {
        let arm = cg_x * thrust;
        // NaN-safe: a NaN fails both comparisons and holds the command.
        let has_authority = thrust >= MIN_THRUST && cg_x > 0.0;
        let finite = [
            q_nb.w, q_nb.x, q_nb.y, q_nb.z, omega_b.x, omega_b.y, omega_b.z, d_enu.x, d_enu.y,
            d_enu.z, inertia_t, max_angle,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !has_authority || !finite {
            return self.prev;
        }
        let b_x = q_nb.rotate(Vec3::new(1.0, 0.0, 0.0));
        let e = q_nb.conj().rotate(b_x.cross(d_enu));
        let sat = |v: f64| v.clamp(-OMEGA_CMD_MAX, OMEGA_CMD_MAX);
        let gain = KP / KD;
        let alpha_y = KD * (sat(gain * e.y) - omega_b.y);
        let alpha_z = KD * (sat(gain * e.z) - omega_b.z);
        let dp = libm::asin((-inertia_t * alpha_y / arm).clamp(-1.0, 1.0));
        let cdp = libm::cos(dp).max(1e-6);
        let dy = libm::asin((-inertia_t * alpha_z / (arm * cdp)).clamp(-1.0, 1.0));
        // `max().min()` rather than `clamp`: a negative `max_angle` (an
        // unvalidated configuration) must not panic.
        let limit = |new: f64, prev: f64| {
            (prev + (new - prev).clamp(-GIMBAL_STEP_MAX_RAD, GIMBAL_STEP_MAX_RAD))
                .max(-max_angle)
                .min(max_angle)
        };
        let out = [limit(dp, self.prev[0]), limit(dy, self.prev[1])];
        // A non-finite input anywhere must never poison the stored command.
        if !(out[0].is_finite() && out[1].is_finite()) {
            return self.prev;
        }
        self.prev = out;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: f64 = 5.0 * core::f64::consts::PI / 180.0;

    /// Quaternion taking body +x onto +U (ENU z): rotation of 90 deg about y.
    fn up_q() -> Quat {
        Quat::from_rotvec(Vec3::new(0.0, -core::f64::consts::FRAC_PI_2, 0.0))
    }

    fn up() -> Vec3 {
        Vec3::new(0.0, 0.0, 1.0)
    }

    #[test]
    fn up_q_maps_body_x_to_up() {
        let v = up_q().rotate(Vec3::new(1.0, 0.0, 0.0));
        assert!((v - up()).norm() < 1e-12);
    }

    #[test]
    fn bad_gimbal_limit_does_not_panic() {
        // An unvalidated negative limit: no panic, finite command.
        let mut c = AttitudeController::new();
        let w = Vec3::new(0.0, 0.1, 0.0);
        let g = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, -D);
        assert!(g[0].is_finite() && g[1].is_finite());
    }

    #[test]
    fn aligned_and_still_is_zero() {
        let mut c = AttitudeController::new();
        let g = c.command(up_q(), Vec3::ZERO, up(), 5e5, 14.0, 3e6, D);
        assert!(g[0].abs() < 1e-12 && g[1].abs() < 1e-12);
    }

    #[test]
    fn pitch_rate_damping_sign_and_rate_limit() {
        let mut c = AttitudeController::new();
        let w = Vec3::new(0.0, 0.1, 0.0);
        let g = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
        assert!((g[0] - 0.2f64.to_radians()).abs() < 1e-15 && g[1] == 0.0);
        for _ in 0..30 {
            c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
        }
        let g = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
        assert!((g[0] - D).abs() < 1e-15);
    }

    #[test]
    fn no_thrust_holds_previous() {
        let mut c = AttitudeController::new();
        let w = Vec3::new(0.0, 0.1, 0.0);
        let g1 = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
        assert!(g1[0] != 0.0);
        let g2 = c.command(up_q(), w, up(), 0.0, 14.0, 3e6, D);
        assert_eq!(g1, g2);
    }

    #[test]
    fn reset_centers_the_gimbal() {
        let mut c = AttitudeController::new();
        c.command(up_q(), Vec3::new(0.0, 0.1, 0.0), up(), 5e5, 14.0, 3e6, D);
        c.reset();
        assert_eq!(
            c.command(up_q(), Vec3::ZERO, up(), 0.0, 14.0, 3e6, D),
            [0.0, 0.0]
        );
    }

    #[test]
    fn yaw_rate_damping_sign() {
        let mut c = AttitudeController::new();
        let g = c.command(up_q(), Vec3::new(0.0, 0.0, 0.1), up(), 5e5, 14.0, 3e6, D);
        assert!(g[1] > 0.0 && g[0].abs() < 1e-12);
    }

    #[test]
    fn nonfinite_or_degenerate_inputs_hold() {
        let mut c = AttitudeController::new();
        assert_eq!(
            c.command(up_q(), Vec3::ZERO, up(), f64::NAN, 14.0, 3e6, D),
            [0.0, 0.0]
        );
        assert_eq!(
            c.command(up_q(), Vec3::ZERO, up(), 5e5, 0.0, 3e6, D),
            [0.0, 0.0]
        );
    }

    #[test]
    fn nonfinite_inputs_hold_previous_finite_command() {
        let w = Vec3::new(0.0, 0.1, 0.0);
        let nan = f64::NAN;
        let cases: [(Vec3, Vec3, f64); 4] = [
            (Vec3::new(nan, nan, nan), up(), 3e6),
            (w, Vec3::new(nan, 0.0, 1.0), 3e6),
            (w, up(), nan),
            (Vec3::new(0.0, f64::INFINITY, 0.0), up(), 3e6),
        ];
        for (omega, d, it) in cases {
            let mut c = AttitudeController::new();
            let g1 = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
            assert!(g1[0] > 0.0);
            let g2 = c.command(up_q(), omega, d, 5e5, 14.0, it, D);
            assert_eq!(g1, g2);
            // Recovery: the next valid call continues from the held command.
            let g3 = c.command(up_q(), w, up(), 5e5, 14.0, 3e6, D);
            assert!((g3[0] - (g1[0] + 0.2f64.to_radians())).abs() < 1e-12);
        }
        let mut c = AttitudeController::new();
        let bad = Quat {
            w: nan,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        assert_eq!(c.command(bad, w, up(), 5e5, 14.0, 3e6, D), [0.0, 0.0]);
    }

    #[test]
    fn gimbal_torque_restores_tilt() {
        // Body +x tilted 3 degrees towards East from the vertical.
        let tilt = Quat::from_rotvec(Vec3::new(0.0, 3f64.to_radians(), 0.0)).mul(&up_q());
        let b_x = tilt.rotate(Vec3::new(1.0, 0.0, 0.0));
        assert!(b_x.x > 0.0);
        let mut c = AttitudeController::new();
        let mut g = [0.0; 2];
        for _ in 0..30 {
            g = c.command(tilt, Vec3::ZERO, up(), 5e5, 14.0, 3e6, D);
        }
        // Simulator convention torque, body frame, then ENU.
        let (t, x) = (5e5, 14.0);
        let tau_b = Vec3::new(
            0.0,
            -x * t * libm::sin(g[0]),
            -x * t * libm::sin(g[1]) * libm::cos(g[0]),
        );
        let tau_n = tilt.rotate(tau_b);
        assert!(tau_n.dot(b_x.cross(up())) > 0.0);
    }
}
