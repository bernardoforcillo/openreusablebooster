//! Canale verticale.
//!
//! Guida polinomiale: un profilo a decelerazione costante (fase A) porta il
//! veicolo da quota `h` e velocita' di discesa `v_d` al cancello `H_T2` con
//! velocita' `v_gate()`; sotto il cancello (fase B) si insegue il riferimento
//! `v_ref(h) = sqrt(V_TD² + 2·A_TERM·h)`, che arriva al suolo a `V_TD`.
//!
//! Convenzioni: `h` quota sopra il pad, `v_d` velocita' di discesa (positiva
//! verso il basso), accelerazioni verticali positive verso l'alto.

use crate::config::VehicleParams;

/// Velocita' di discesa al contatto, m/s.
pub const V_TD: f64 = 1.0;
/// Decelerazione nominale della fase terminale, m/s^2.
pub const A_TERM: f64 = 6.0;
/// Quota del cancello tra fase A e fase B, m.
pub const H_T2: f64 = 60.0;
/// Guadagno dell'inseguimento della velocita' in fase B, 1/s.
pub const K_TERM: f64 = 1.5;

/// Quadrato della velocita' al cancello, calcolato esatto.
const V_GATE_SQ: f64 = V_TD * V_TD + 2.0 * A_TERM * H_T2;

/// Velocita' di discesa al cancello `H_T2`: `sqrt(V_TD² + 2·A_TERM·H_T2)`.
pub fn v_gate() -> f64 {
    libm::sqrt(V_GATE_SQ)
}

/// Decelerazione verticale richiesta (verso l'alto, gravita' esclusa), m/s^2.
///
/// - Fase A (`h > H_T2`): decelerazione costante che porta `v_d` a
///   `v_gate()` al cancello, `(v_d² − v_gate²)/(2·max(h − H_T2, 0.5))`.
/// - Fase B: `A_TERM + K_TERM·(v_d − sqrt(V_TD² + 2·A_TERM·max(h, 0)))`.
pub fn vertical_accel(h: f64, v_d: f64) -> f64 {
    if h > H_T2 {
        (v_d * v_d - V_GATE_SQ) / (2.0 * (h - H_T2).max(0.5))
    } else {
        let v_ref = libm::sqrt(V_TD * V_TD + 2.0 * A_TERM * h.max(0.0));
        A_TERM + K_TERM * (v_d - v_ref)
    }
}

/// Manetta che produce la forza specifica verticale `f_up` (m/s^2, gravita'
/// compresa) con la spinta inclinata di `acos(cos_tilt)`:
/// `clamp((mass·f_up/max(cos_tilt, 0.7) + p_amb·A_e)/T_vac, min, max)`.
/// Il pavimento 0.7 su `cos_tilt` evita di inseguire la componente verticale
/// con inclinazioni grandi.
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
