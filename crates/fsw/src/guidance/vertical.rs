//! Vertical channel.
//!
//! Polynomial guidance: a constant-deceleration profile (phase A) brings the
//! vehicle from altitude `h` and descent speed `v_d` to the gate `H_T2` with
//! speed `v_gate()`; below the gate (phase B) the reference is tracked
//! `v_ref(h) = sqrt(V_TD² + 2·A_TERM·h)`, which reaches the ground at `V_TD`.
//!
//! Conventions: `h` altitude above the pad, `v_d` descent speed (positive
//! downwards), vertical accelerations positive upwards.

use crate::config::VehicleParams;

/// Descent speed at touchdown, m/s.
pub const V_TD: f64 = 1.0;
/// Nominal deceleration of the terminal phase, m/s^2.
pub const A_TERM: f64 = 6.0;
/// Altitude of the gate between phase A and phase B, m.
pub const H_T2: f64 = 60.0;
/// Gain of the speed tracking in phase B, 1/s.
pub const K_TERM: f64 = 1.5;

/// Square of the speed at the gate, computed exactly.
const V_GATE_SQ: f64 = V_TD * V_TD + 2.0 * A_TERM * H_T2;

/// Descent speed at the gate `H_T2`: `sqrt(V_TD² + 2·A_TERM·H_T2)`.
pub fn v_gate() -> f64 {
    libm::sqrt(V_GATE_SQ)
}

/// Required vertical deceleration (upwards, gravity excluded), m/s^2.
///
/// - Phase A (`h > H_T2`): constant deceleration that brings `v_d` to
///   `v_gate()` at the gate, `(v_d² − v_gate²)/(2·max(h − H_T2, 0.5))`.
/// - Phase B: `A_TERM + K_TERM·(v_d − sqrt(V_TD² + 2·A_TERM·max(h, 0)))`.
pub fn vertical_accel(h: f64, v_d: f64) -> f64 {
    if h > H_T2 {
        (v_d * v_d - V_GATE_SQ) / (2.0 * (h - H_T2).max(0.5))
    } else {
        let v_ref = libm::sqrt(V_TD * V_TD + 2.0 * A_TERM * h.max(0.0));
        A_TERM + K_TERM * (v_d - v_ref)
    }
}

/// Throttle that produces the vertical specific force `f_up` (m/s^2, gravity
/// included) with the thrust tilted by `acos(cos_tilt)`:
/// `clamp((mass·f_up/max(cos_tilt, 0.7) + p_amb·A_e)/T_vac, min, max)`.
/// The 0.7 floor on `cos_tilt` avoids chasing the vertical component
/// with large tilts.
pub fn throttle_for(p: &VehicleParams, mass: f64, f_up: f64, cos_tilt: f64, p_amb: f64) -> f64 {
    let thrust = mass * f_up / cos_tilt.max(0.7) + p_amb * p.exit_area;
    p.limit_throttle(thrust / p.thrust_vac)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;

    #[test]
    fn gate_speed() {
        assert_eq!(v_gate(), 721f64.sqrt());
    }

    #[test]
    fn phase_a_constant_decel() {
        assert!((vertical_accel(1060.0, 100.0) - (10000.0 - 721.0) / 2000.0).abs() < 1e-12);
    }

    #[test]
    fn phase_b_tracks_reference() {
        assert!((vertical_accel(24.0, 17.0) - 6.0).abs() < 1e-12);
        assert!((vertical_accel(24.0, 18.0) - 7.5).abs() < 1e-12);
    }

    #[test]
    fn throttle_formula_and_clamps() {
        let p = booster();
        assert!(
            (throttle_for(&p, 26000.0, 15.8, 1.0, 101325.0)
                - (26000.0 * 15.8 + 101325.0 * 0.68) / 914e3)
                .abs()
                < 1e-12
        );
        assert!(
            (throttle_for(&p, 26000.0, 15.8, 0.5, 101325.0)
                - (26000.0 * 15.8 / 0.7 + 101325.0 * 0.68) / 914e3)
                .abs()
                < 1e-12
        );
        assert_eq!(throttle_for(&p, 26000.0, 100.0, 1.0, 0.0), 1.0);
        assert_eq!(throttle_for(&p, 26000.0, 0.5, 1.0, 0.0), 0.40);
        // Crossed bounds (an unvalidated configuration): no panic.
        let mut bad = p;
        bad.min_throttle = 0.9;
        bad.max_throttle = 0.5;
        assert_eq!(throttle_for(&bad, 26000.0, 0.5, 1.0, 0.0), 0.5);
    }
}
