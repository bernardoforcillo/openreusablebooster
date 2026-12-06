//! Previsione 1-D della quota di stop.
//!
//! Integra la discesa verticale a passi `DT_PRED` con spinta, resistenza,
//! gravita' e consumo, finche' la velocita' di discesa scende a `V_TD`. La
//! quota a cui succede (`h_stop`) decide l'accensione: si accende quando
//! `h_stop` della previsione di progetto scende al margine voluto.

use crate::config::VehicleParams;
use crate::engine::ThrottleModel;
use crate::env::{RE, atmosphere, gravity_ecef};
use crate::guidance::drag::drag_accel;
use crate::guidance::vertical::V_TD;
use crate::math::Vec3;

/// Manetta di progetto della previsione d'accensione.
pub const THROTTLE_DESIGN: f64 = 0.8;
/// Margine di quota della previsione d'accensione, m.
pub const H_IGN: f64 = 10.0;
/// Passo d'integrazione del predittore, s.
pub const DT_PRED: f64 = 0.05;

/// Quota sotto cui la previsione si ferma (schianto certo), m.
const H_FLOOR: f64 = -200.0;
/// Orizzonte massimo della previsione, s.
const T_MAX: f64 = 60.0;

/// Esito della previsione.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopPrediction {
    /// Quota a cui la velocita' di discesa arriva a `V_TD` (oppure quota
    /// finale se la previsione si ferma prima: sotto -200 m o a 60 s), m.
    pub h_stop: f64,
    /// Propellente consumato, kg.
    pub prop_used: f64,
    /// `false` se il propellente si esaurisce prima dello stop.
    pub prop_ok: bool,
    /// Durata prevista dall'inizio della previsione allo stop, s.
    pub t_burn: f64,
}

/// Gravita' radiale (modulo) alla quota `h`, da `gravity_ecef` su un punto
/// equatoriale: il predittore 1-D non conosce la latitudine.
fn radial_gravity(h: f64) -> f64 {
    -gravity_ecef(Vec3::new(RE + h, 0.0, 0.0)).x
}

/// Accelerazione verso il basso (m/s^2) con quota `h`, velocita' di discesa
/// `v_d`, massa `m` e spinta `thrust` (N).
fn down_accel(p: &VehicleParams, h: f64, v_d: f64, m: f64, thrust: f64, k_cal: f64) -> f64 {
    let atmo = atmosphere(h);
    // La resistenza si oppone al moto: verso l'alto quando si scende.
    let drag = drag_accel(p, &atmo, v_d, m, k_cal) * v_d.signum();
    radial_gravity(h) - thrust / m - drag
}

/// Prevede la quota di stop partendo da quota `h`, velocita' di discesa
/// `v_d`, massa `mass` e propellente `prop`, con la manetta comandata
/// `throttle` e il fattore di resistenza `k_cal`.
///
/// Con `from_ignition` la manetta reale segue `ThrottleModel` (ritardo
/// d'accensione, poi primo ordine da `min_throttle` verso `throttle`);
/// altrimenti e' costante. A propellente esaurito `prop_ok = false` e la
/// spinta vale 0 da li' in poi. Integrazione a punto medio, manetta
/// costante nel passo; l'ultimo passo e' interpolato sull'istante in cui
/// `v_d` raggiunge `V_TD`.
#[allow(clippy::too_many_arguments)] // Firma fissata dal piano (Task 7).
pub fn predict_stop(
    p: &VehicleParams,
    h: f64,
    v_d: f64,
    mass: f64,
    prop: f64,
    throttle: f64,
    k_cal: f64,
    from_ignition: bool,
) -> StopPrediction {
    let mut model = ThrottleModel::new(p);
    let (mut h, mut v, mut m, mut left) = (h, v_d, mass, prop.max(0.0));
    let mut t = 0.0;
    let mut prop_ok = true;
    let dt = DT_PRED;
    while v > V_TD && h >= H_FLOOR && t < T_MAX {
        // Manetta reale nel passo: quella raggiunta all'inizio del passo.
        let tau = if from_ignition {
            model.level()
        } else {
            throttle
        };
        if from_ignition {
            model.update(true, throttle, dt);
        }
        // Frazione del passo con spinta: 0 a serbatoio vuoto, parziale se
        // il propellente finisce durante il passo.
        let full = p.mdot(tau) * dt;
        let frac = if full <= 0.0 {
            1.0
        } else if left <= 0.0 {
            prop_ok = false;
            0.0
        } else if full > left {
            prop_ok = false;
            left / full
        } else {
            1.0
        };
        let thrust_at = |h: f64| p.thrust(tau, atmosphere(h).pressure) * frac;
        let used = full * frac;
        let a1 = down_accel(p, h, v, m, thrust_at(h), k_cal);
        let h_mid = h - 0.5 * dt * v;
        let v_mid = v + 0.5 * dt * a1;
        let m_mid = m - 0.5 * used;
        let a2 = down_accel(p, h_mid, v_mid, m_mid, thrust_at(h_mid), k_cal);
        let h_new = h - dt * v_mid;
        let v_new = v + dt * a2;
        if v_new <= V_TD {
            // Frazione del passo in cui v_d raggiunge V_TD.
            let s = ((v - V_TD) / (v - v_new)).clamp(0.0, 1.0);
            h += s * (h_new - h);
            t += s * dt;
            left -= s * used;
            break;
        }
        h = h_new;
        v = v_new;
        m -= used;
        left = (left - used).max(0.0);
        t += dt;
    }
    StopPrediction {
        h_stop: h,
        prop_used: prop.max(0.0) - left.max(0.0),
        prop_ok,
        t_burn: t,
    }
}

/// Previsione su cui decide l'accensione (`h_stop_design`): manetta di
/// progetto `THROTTLE_DESIGN` dall'accensione; se il propellente non basta,
/// la stessa previsione a `max_throttle`.
pub fn ignition_prediction(
    p: &VehicleParams,
    h: f64,
    v_d: f64,
    mass: f64,
    prop: f64,
    k_cal: f64,
) -> StopPrediction {
    let design = predict_stop(p, h, v_d, mass, prop, THROTTLE_DESIGN, k_cal, true);
    if design.prop_ok {
        design
    } else {
        predict_stop(p, h, v_d, mass, prop, p.max_throttle, k_cal, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;
    use crate::env::{RE, atmosphere, gravity_ecef};
    use crate::math::Vec3;

    /// Integrazione di riferimento (Eulero semi-implicito, dt 1e-4) con le
    /// stesse equazioni del predittore, manetta costante 1, k_cal 1.
    fn reference_h_stop(h0: f64, v0: f64, mass0: f64) -> f64 {
        let p = booster();
        let dt = 1e-4;
        let (mut h, mut v, mut m) = (h0, v0, mass0);
        while v > 1.0 {
            let a = atmosphere(h);
            let g = -gravity_ecef(Vec3::new(RE + h, 0.0, 0.0)).x;
            let thrust = p.thrust(1.0, a.pressure);
            let drag = p.ca0_at(v / a.speed_of_sound) * 0.5 * a.density * v * v * p.ref_area;
            v += (g - (thrust + drag) / m) * dt;
            h -= v * dt;
            m -= p.mdot(1.0) * dt;
        }
        h
    }

    #[test]
    fn predictor_matches_fine_integration() {
        let p = booster();
        let s = predict_stop(&p, 1500.0, 280.0, 27000.0, 4800.0, 1.0, 1.0, false);
        let r = reference_h_stop(1500.0, 280.0, 27000.0);
        assert!(s.prop_ok);
        assert!((s.h_stop - r).abs() < 1.0, "{} vs {}", s.h_stop, r);
        assert!(s.prop_used > 0.0 && s.prop_used < 4800.0 && s.t_burn > 0.0);
    }

    #[test]
    fn predictor_pays_ignition_delay() {
        let p = booster();
        let off = predict_stop(&p, 1500.0, 280.0, 27000.0, 4800.0, 1.0, 1.0, false);
        let on = predict_stop(&p, 1500.0, 280.0, 27000.0, 4800.0, 1.0, 1.0, true);
        assert!(
            on.h_stop < off.h_stop - 0.9 * 280.0 * 0.2,
            "{} vs {}",
            on.h_stop,
            off.h_stop
        );
    }

    #[test]
    fn predictor_reports_exhaustion() {
        let p = booster();
        let s = predict_stop(&p, 1500.0, 280.0, 27000.0, 300.0, 1.0, 1.0, false);
        assert!(!s.prop_ok);
        assert!(s.h_stop < 0.0, "{}", s.h_stop);
        assert!((s.prop_used - 300.0).abs() < 1e-9);
    }

    #[test]
    fn ignition_prediction_falls_back_to_full_throttle() {
        let p = booster();
        // Quota 2500 m invece dei 1500 m del brief: da 1500 m la previsione a
        // manetta 0.8 non si ferma prima del pavimento di -200 m, quindi il
        // suo `prop_used` e' troncato e non confrontabile.
        let (h, v, m) = (2500.0, 280.0, 27000.0);
        let s08 = predict_stop(&p, h, v, m, 10000.0, 0.8, 1.0, true);
        let s10 = predict_stop(&p, h, v, m, 10000.0, 1.0, 1.0, true);
        assert!(s08.h_stop > 0.0 && s10.h_stop > 0.0);
        let (u08, u10) = (s08.prop_used, s10.prop_used);
        assert!(u10 < u08, "{u10} vs {u08}");
        let prop = 0.5 * (u08 + u10);
        assert!(!predict_stop(&p, h, v, m, prop, THROTTLE_DESIGN, 1.0, true).prop_ok);
        assert_eq!(
            ignition_prediction(&p, h, v, m, prop, 1.0),
            predict_stop(&p, h, v, m, prop, 1.0, 1.0, true)
        );
        assert_eq!(
            ignition_prediction(&p, h, v, m, 10000.0, 1.0),
            predict_stop(&p, h, v, m, 10000.0, THROTTLE_DESIGN, 1.0, true)
        );
    }

    #[test]
    fn already_stopped_returns_current_height() {
        let p = booster();
        let s = predict_stop(&p, 30.0, 0.5, 27000.0, 4800.0, 1.0, 1.0, true);
        assert_eq!(s.h_stop, 30.0);
        assert_eq!(s.prop_used, 0.0);
        assert!(s.prop_ok);
    }
}
