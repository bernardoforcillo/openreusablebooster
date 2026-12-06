//! Lateral channel and thrust direction.
//!
//! The laws give a required horizontal acceleration (E, N) from the
//! horizontal position `r_h` and velocity `v_h` relative to the pad;
//! `thrust_direction` converts it into the thrust unit vector, limiting
//! the tilt with the dynamic pressure, the available thrust and the
//! altitude.

use crate::guidance::vertical::{H_T2, V_TD, v_gate};
use crate::math::Vec3;

/// Maximum thrust tilt above `H_TERM_LAT`, degrees.
pub const THETA_MAX_DEG: f64 = 20.0;
/// Maximum thrust tilt in the terminal phase, degrees.
pub const THETA_TERM_DEG: f64 = 5.0;
/// Altitude below which the lateral channel is in the terminal phase, m.
pub const H_TERM_LAT: f64 = 40.0;

/// Maximum horizontal velocity commanded by the cascade, m/s.
const CASCADE_V_MAX: f64 = 25.0;
/// Design horizontal deceleration for the approach, m/s^2.
const CASCADE_A_APPROACH: f64 = 3.0;
const CASCADE_K_POS: f64 = 0.3;
const CASCADE_K_VEL: f64 = 0.8;
const CASCADE_TERM_K_POS: f64 = 0.1;
/// Minimum denominator of `t_go` (m/s): keeps the time to go finite
/// when the vehicle climbs.
const T_GO_MIN_SPEED: f64 = 0.1;

/// Lateral guidance law.
pub trait LateralGuidance {
    /// Required horizontal acceleration (E, N), m/s^2.
    fn accel(&self, r_h: [f64; 2], v_h: [f64; 2], h: f64, v_d: f64) -> [f64; 2];
}

/// Position -> velocity cascade (the M1 verdict law).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CascadeLateral;

/// ZEM/ZEV with a zero-velocity target, for comparison.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZemZevLateral;

fn norm2(a: [f64; 2]) -> f64 {
    libm::hypot(a[0], a[1])
}

impl LateralGuidance for CascadeLateral {
    /// - `h > H_TERM_LAT`: `v_max = min(25, sqrt(2·3·|r_h|), 0.1·(h−40) + 1)`,
    ///   `v_cmd = sat(−0.3·r_h, v_max)`, `a_h = 0.8·(v_cmd − v_h)`;
    /// - otherwise `a_h = −0.8·v_h − 0.1·r_h`.
    fn accel(&self, r_h: [f64; 2], v_h: [f64; 2], h: f64, _v_d: f64) -> [f64; 2] {
        if h > H_TERM_LAT {
            let v_max = CASCADE_V_MAX
                .min(libm::sqrt(2.0 * CASCADE_A_APPROACH * norm2(r_h)))
                .min(0.1 * (h - H_TERM_LAT) + 1.0);
            let mut v_cmd = [-CASCADE_K_POS * r_h[0], -CASCADE_K_POS * r_h[1]];
            let n = norm2(v_cmd);
            if n > v_max {
                let k = v_max / n;
                v_cmd = [v_cmd[0] * k, v_cmd[1] * k];
            }
            [
                CASCADE_K_VEL * (v_cmd[0] - v_h[0]),
                CASCADE_K_VEL * (v_cmd[1] - v_h[1]),
            ]
        } else {
            [
                -CASCADE_K_VEL * v_h[0] - CASCADE_TERM_K_POS * r_h[0],
                -CASCADE_K_VEL * v_h[1] - CASCADE_TERM_K_POS * r_h[1],
            ]
        }
    }
}

impl LateralGuidance for ZemZevLateral {
    /// `a_h = −6·r_h/t_go² − 4·v_h/t_go`.
    fn accel(&self, r_h: [f64; 2], v_h: [f64; 2], h: f64, v_d: f64) -> [f64; 2] {
        let t = t_go(h, v_d);
        let (kr, kv) = (6.0 / (t * t), 4.0 / t);
        [-kr * r_h[0] - kv * v_h[0], -kr * r_h[1] - kv * v_h[1]]
    }
}

/// Time to touchdown according to the vertical profile, s (minimum 1 s).
///
/// - Phase A (`h > H_T2`): `2(h−H_T2)/(v_d+v_gate) + 2·H_T2/(v_gate+V_TD)`;
/// - phase B: `2h/(v_d+V_TD)`.
///
/// The denominators do not drop below 0.1 m/s, so the value stays finite
/// even if the vehicle climbs.
pub fn t_go(h: f64, v_d: f64) -> f64 {
    let vg = v_gate();
    let t = if h > H_T2 {
        2.0 * (h - H_T2) / (v_d + vg).max(T_GO_MIN_SPEED) + 2.0 * H_T2 / (vg + V_TD)
    } else {
        2.0 * h / (v_d + V_TD).max(T_GO_MIN_SPEED)
    };
    if t.is_nan() { 1.0 } else { t.max(1.0) }
}

/// Desired thrust unit vector in ENU (components E, N, U) for
/// the horizontal acceleration `a_h` and the vertical specific force `f_up`.
///
/// ```text
/// eff = max(0, 1 − 2·q·S/T_max);  ramp = clamp((eff − 0.2)/0.4, 0, 1)
/// θ_vert = acos(min(f_up/(0.95·T_max/m), 1));  θ_max = 20° (h > 40) or 5°
/// θ_lim = min(θ_max·ramp, θ_vert);  tan θ = min(|a_h|/(f_up·max(eff, 0.2)), tan θ_lim)
/// d = normalize(â_h·tan θ, 1)
/// ```
///
/// `eff` estimates how much of the lateral force remains to the thrust against the
/// aerodynamic normal force; `θ_vert` leaves to the vertical component the
/// thrust it needs.
pub fn thrust_direction(
    a_h: [f64; 2],
    f_up: f64,
    q_dyn: f64,
    ref_area: f64,
    t_max: f64,
    mass: f64,
    h: f64,
) -> Vec3 {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let a_norm = norm2(a_h);
    if !a_norm.is_finite() || a_norm <= 0.0 {
        return up;
    }
    let eff = (1.0 - 2.0 * q_dyn * ref_area / t_max).max(0.0);
    let ramp = ((eff - 0.2) / 0.4).clamp(0.0, 1.0);
    let theta_vert = libm::acos((f_up / (0.95 * t_max / mass)).min(1.0));
    let theta_max = if h > H_TERM_LAT {
        THETA_MAX_DEG
    } else {
        THETA_TERM_DEG
    }
    .to_radians();
    let theta_lim = (theta_max * ramp).min(theta_vert);
    let tan_theta = (a_norm / (f_up * eff.max(0.2))).min(libm::tan(theta_lim));
    if tan_theta.is_nan() || tan_theta <= 0.0 {
        return up;
    }
    let k = tan_theta / a_norm;
    Vec3::new(a_h[0] * k, a_h[1] * k, 1.0).normalized()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tilt(d: Vec3) -> f64 {
        libm::atan2(libm::hypot(d.x, d.y), d.z)
    }

    #[test]
    fn cascade_far_and_terminal() {
        let c = CascadeLateral;
        let a = c.accel([100.0, 0.0], [0.0, 0.0], 500.0, 100.0);
        assert!((a[0] + 0.8 * 600f64.sqrt()).abs() < 1e-12 && a[1] == 0.0);
        let b = c.accel([10.0, 0.0], [1.0, 0.0], 30.0, 10.0);
        assert!((b[0] + 1.8).abs() < 1e-12);
    }

    #[test]
    fn zem_zev_law() {
        assert_eq!(t_go(40.0, 7.0), 10.0);
        let a = ZemZevLateral.accel([10.0, 0.0], [2.0, 0.0], 40.0, 7.0);
        assert!((a[0] + 1.4).abs() < 1e-12 && a[1] == 0.0);
    }

    #[test]
    fn t_go_phase_a_and_floor() {
        let vg = crate::guidance::vertical::v_gate();
        let t = t_go(1060.0, 100.0);
        let e = 2.0 * 1000.0 / (100.0 + vg) + 2.0 * 60.0 / (vg + 1.0);
        assert!((t - e).abs() < 1e-12);
        assert_eq!(t_go(0.1, 50.0), 1.0);
        assert!(t_go(100.0, -1e6).is_finite());
        assert!(t_go(30.0, -5.0) >= 1.0);
    }

    #[test]
    fn direction_limited_by_dynamic_pressure() {
        let (q, s, t_max, m): (f64, f64, f64, f64) = (31500.0, 10.52, 873200.0, 27000.0);
        let d = thrust_direction([50.0, 0.0], 15.0, q, s, t_max, m, 500.0);
        let eff = (1.0 - 2.0 * q * s / t_max).max(0.0);
        let ramp = ((eff - 0.2) / 0.4).clamp(0.0, 1.0);
        assert!(ramp > 0.0 && ramp < 1.0);
        assert!(tilt(d) <= 20f64.to_radians() * ramp + 1e-12, "{}", tilt(d));
        assert!((d.norm() - 1.0).abs() < 1e-12 && d.x > 0.0 && d.y == 0.0);
    }

    #[test]
    fn direction_terminal_limit() {
        let (s, t_max, m) = (10.52, 873200.0, 27000.0);
        let d = thrust_direction([50.0, 0.0], 10.0, 0.0, s, t_max, m, 30.0);
        assert!((tilt(d) - 5f64.to_radians()).abs() < 1e-12, "{}", tilt(d));
        let z = thrust_direction([0.0, 0.0], 10.0, 0.0, s, t_max, m, 30.0);
        assert_eq!(z, Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn direction_small_request_is_proportional() {
        // Small request: tan θ = |a_h|/(f_up·eff), below the limits.
        let d = thrust_direction([0.0, 0.3], 15.0, 0.0, 10.52, 873200.0, 27000.0, 500.0);
        assert!((libm::tan(tilt(d)) - 0.3 / 15.0).abs() < 1e-12);
        assert!(d.x == 0.0 && d.y > 0.0);
    }
}
