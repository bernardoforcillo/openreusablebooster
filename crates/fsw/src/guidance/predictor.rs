//! 1-D prediction of the stop altitude.
//!
//! Integrates the vertical descent in `DT_PRED` steps with thrust, drag,
//! gravity and consumption, until the descent speed drops to `V_TD`. The
//! altitude at which this happens (`h_stop`) decides the ignition: ignition occurs when
//! `h_stop` of the design prediction drops to the desired margin.

use crate::config::VehicleParams;
use crate::engine::ThrottleModel;
use crate::env::{RE, atmosphere, gravity_ecef};
use crate::guidance::drag::drag_accel;
use crate::guidance::vertical::V_TD;
use crate::math::Vec3;

/// Design throttle of the ignition prediction.
pub const THROTTLE_DESIGN: f64 = 0.8;
/// Altitude margin of the ignition prediction, m.
pub const H_IGN: f64 = 10.0;
/// Integration step of the predictor, s.
pub const DT_PRED: f64 = 0.05;

/// Altitude below which the prediction stops (certain crash), m.
const H_FLOOR: f64 = -200.0;
/// Maximum horizon of the prediction, s.
const T_MAX: f64 = 60.0;

/// Outcome of the prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopPrediction {
    /// Altitude at which the descent speed reaches `V_TD` (or the final
    /// altitude if the prediction stops earlier: below -200 m or at 60 s), m.
    pub h_stop: f64,
    /// Propellant consumed, kg.
    pub prop_used: f64,
    /// `false` if the propellant runs out before the stop.
    pub prop_ok: bool,
    /// Predicted duration from the start of the prediction to the stop, s.
    pub t_burn: f64,
}

/// Query of the stop prediction ([`predict_stop_q`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopQuery {
    /// Altitude, m.
    pub h: f64,
    /// Descent speed (positive down), m/s.
    pub v_d: f64,
    /// Mass, kg.
    pub mass: f64,
    /// Propellant, kg.
    pub prop: f64,
    /// Commanded throttle.
    pub throttle: f64,
    /// Drag factor, applied to the total drag model.
    pub k_cal: f64,
    /// The throttle follows `ThrottleModel` from ignition.
    pub from_ignition: bool,
    /// Drag area added to `ca0(M)·S` (RTLS grid-fin drag), m^2; 0 for M1.
    pub extra_drag_area_m2: f64,
}

/// Radial gravity (magnitude) at altitude `h`, from `gravity_ecef` at an
/// equatorial point: the 1-D predictor does not know the latitude.
fn radial_gravity(h: f64) -> f64 {
    -gravity_ecef(Vec3::new(RE + h, 0.0, 0.0)).x
}

/// Downward acceleration (m/s^2) with altitude `h`, descent speed
/// `v_d`, mass `m` and thrust `thrust` (N). With `extra > 0` the drag is
/// `k_cal·(ca0(M)·S + extra)·q/m`; otherwise the M1 expression, untouched.
fn down_accel(
    p: &VehicleParams,
    h: f64,
    v_d: f64,
    m: f64,
    thrust: f64,
    k_cal: f64,
    extra: f64,
) -> f64 {
    let atmo = atmosphere(h);
    // Drag opposes the motion: upwards when descending.
    let drag_mag = if extra > 0.0 {
        let v = libm::fabs(v_d);
        let mach = v / atmo.speed_of_sound;
        let q = 0.5 * atmo.density * v * v;
        k_cal * (p.ca0_at(mach) * p.ref_area + extra) * q / m
    } else {
        drag_accel(p, &atmo, v_d, m, k_cal)
    };
    let drag = drag_mag * v_d.signum();
    radial_gravity(h) - thrust / m - drag
}

/// Predicts the stop altitude starting from altitude `h`, descent speed
/// `v_d`, mass `mass` and propellant `prop`, with the commanded throttle
/// `throttle` and the drag factor `k_cal`.
///
/// With `from_ignition` the actual throttle follows `ThrottleModel` (ignition
/// delay, then first order from `min_throttle` towards `throttle`);
/// otherwise it is constant. With the propellant exhausted `prop_ok = false` and the
/// thrust is 0 from then on. Midpoint integration, throttle
/// constant within the step; the last step is interpolated to the instant at which
/// `v_d` reaches `V_TD`.
#[allow(clippy::too_many_arguments)] // Signature fixed by the plan (Task 7).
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
    predict_stop_q(
        p,
        &StopQuery {
            h,
            v_d,
            mass,
            prop,
            throttle,
            k_cal,
            from_ignition,
            extra_drag_area_m2: 0.0,
        },
    )
}

/// [`predict_stop`] with an extra drag area (RTLS fin drag, `k_cal` applied
/// to the total). The extra term is evaluated only when
/// `extra_drag_area_m2 > 0.0`; `predict_stop` calls this with 0.0, so the M1
/// path never evaluates it and stays bit-identical.
pub fn predict_stop_q(p: &VehicleParams, q: &StopQuery) -> StopPrediction {
    let StopQuery {
        h,
        v_d,
        mass,
        prop,
        throttle,
        k_cal,
        from_ignition,
        extra_drag_area_m2: extra,
    } = *q;
    let mut model = ThrottleModel::new(p);
    let (mut h, mut v, mut m, mut left) = (h, v_d, mass, prop.max(0.0));
    let mut t = 0.0;
    let mut prop_ok = true;
    let dt = DT_PRED;
    while v > V_TD && h >= H_FLOOR && t < T_MAX {
        // Actual throttle in the step: the one reached at the start of the step.
        let tau = if from_ignition {
            model.level()
        } else {
            throttle
        };
        if from_ignition {
            model.update(true, throttle, dt);
        }
        // Fraction of the step with thrust: 0 with an empty tank, partial if
        // the propellant runs out during the step.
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
        let a1 = down_accel(p, h, v, m, thrust_at(h), k_cal, extra);
        let h_mid = h - 0.5 * dt * v;
        let v_mid = v + 0.5 * dt * a1;
        let m_mid = m - 0.5 * used;
        let a2 = down_accel(p, h_mid, v_mid, m_mid, thrust_at(h_mid), k_cal, extra);
        let h_new = h - dt * v_mid;
        let v_new = v + dt * a2;
        if v_new <= V_TD {
            // Fraction of the step in which v_d reaches V_TD.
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

/// Prediction on which the ignition decides (`h_stop_design`): design throttle
/// `THROTTLE_DESIGN` from ignition; if the propellant is not enough,
/// the same prediction at `max_throttle`.
pub fn ignition_prediction(
    p: &VehicleParams,
    h: f64,
    v_d: f64,
    mass: f64,
    prop: f64,
    k_cal: f64,
) -> StopPrediction {
    ignition_prediction_q(
        p,
        &StopQuery {
            h,
            v_d,
            mass,
            prop,
            throttle: THROTTLE_DESIGN,
            k_cal,
            from_ignition: true,
            extra_drag_area_m2: 0.0,
        },
    )
}

/// [`ignition_prediction`] with the extra drag area of `q`: design throttle
/// `THROTTLE_DESIGN` from ignition, and `max_throttle` if the propellant is
/// not enough. `q.throttle` and `q.from_ignition` are ignored (the ignition
/// prediction always starts at ignition).
pub fn ignition_prediction_q(p: &VehicleParams, q: &StopQuery) -> StopPrediction {
    let design = predict_stop_q(
        p,
        &StopQuery {
            throttle: THROTTLE_DESIGN,
            from_ignition: true,
            ..*q
        },
    );
    if design.prop_ok {
        design
    } else {
        predict_stop_q(
            p,
            &StopQuery {
                throttle: p.max_throttle,
                from_ignition: true,
                ..*q
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;
    use crate::env::{RE, atmosphere, gravity_ecef};
    use crate::math::Vec3;

    /// Reference integration (semi-implicit Euler, dt 1e-4) with the
    /// same equations as the predictor, constant throttle 1, k_cal 1.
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
        // Altitude 2500 m instead of the 1500 m of the brief: from 1500 m the prediction at
        // throttle 0.8 does not stop before the floor of -200 m, so
        // its `prop_used` is truncated and not comparable.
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

    /// The M1 `predict_stop` as it was before the `StopQuery` refactor
    /// (verbatim apart from the name), the bit reference of the M1 path.
    #[allow(clippy::too_many_arguments)]
    fn m1_predict_stop(
        p: &VehicleParams,
        h: f64,
        v_d: f64,
        mass: f64,
        prop: f64,
        throttle: f64,
        k_cal: f64,
        from_ignition: bool,
    ) -> StopPrediction {
        fn m1_down_accel(
            p: &VehicleParams,
            h: f64,
            v_d: f64,
            m: f64,
            thrust: f64,
            k_cal: f64,
        ) -> f64 {
            let atmo = atmosphere(h);
            let drag = drag_accel(p, &atmo, v_d, m, k_cal) * v_d.signum();
            radial_gravity(h) - thrust / m - drag
        }
        let mut model = ThrottleModel::new(p);
        let (mut h, mut v, mut m, mut left) = (h, v_d, mass, prop.max(0.0));
        let mut t = 0.0;
        let mut prop_ok = true;
        let dt = DT_PRED;
        while v > V_TD && h >= H_FLOOR && t < T_MAX {
            let tau = if from_ignition {
                model.level()
            } else {
                throttle
            };
            if from_ignition {
                model.update(true, throttle, dt);
            }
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
            let a1 = m1_down_accel(p, h, v, m, thrust_at(h), k_cal);
            let h_mid = h - 0.5 * dt * v;
            let v_mid = v + 0.5 * dt * a1;
            let m_mid = m - 0.5 * used;
            let a2 = m1_down_accel(p, h_mid, v_mid, m_mid, thrust_at(h_mid), k_cal);
            let h_new = h - dt * v_mid;
            let v_new = v + dt * a2;
            if v_new <= V_TD {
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

    fn bits(s: StopPrediction) -> (u64, u64, bool, u64) {
        (
            s.h_stop.to_bits(),
            s.prop_used.to_bits(),
            s.prop_ok,
            s.t_burn.to_bits(),
        )
    }

    #[test]
    fn stop_prediction_without_extra_drag_is_bit_identical() {
        let p = booster();
        let mut n = 0;
        for (i, &h) in [400.0, 1500.0, 2500.0, 4000.0, 30.0].iter().enumerate() {
            for (j, &v) in [280.0, 120.0, -3.0, 600.0].iter().enumerate() {
                let mass = 25000.0 + 700.0 * (i + j) as f64;
                let prop = [4800.0, 300.0, 10000.0, 0.0][j];
                let throttle = [1.0, 0.8, 0.4, 0.95, 0.6][i];
                let k_cal = [1.0, 0.7, 1.3, 1.1][j];
                let from_ignition = (i + j) % 2 == 0;
                let q = StopQuery {
                    h,
                    v_d: v,
                    mass,
                    prop,
                    throttle,
                    k_cal,
                    from_ignition,
                    extra_drag_area_m2: 0.0,
                };
                let want = m1_predict_stop(&p, h, v, mass, prop, throttle, k_cal, from_ignition);
                assert_eq!(bits(predict_stop_q(&p, &q)), bits(want), "{h} {v}");
                assert_eq!(
                    bits(predict_stop(
                        &p,
                        h,
                        v,
                        mass,
                        prop,
                        throttle,
                        k_cal,
                        from_ignition
                    )),
                    bits(want)
                );
                // The M1 ignition prediction, through its fallback too.
                let design = m1_predict_stop(&p, h, v, mass, prop, THROTTLE_DESIGN, k_cal, true);
                let ign = if design.prop_ok {
                    design
                } else {
                    m1_predict_stop(&p, h, v, mass, prop, p.max_throttle, k_cal, true)
                };
                assert_eq!(
                    bits(ignition_prediction(&p, h, v, mass, prop, k_cal)),
                    bits(ign)
                );
                assert_eq!(bits(ignition_prediction_q(&p, &q)), bits(ign));
                n += 1;
            }
        }
        assert_eq!(n, 20);
    }

    #[test]
    fn rtls_stop_prediction_includes_fin_drag() {
        let p = booster();
        let (h0, v0, m0, prop) = (2000.0, 270.0, 29e3, 6.8e3);
        let extra = 6.32;
        let q = StopQuery {
            h: h0,
            v_d: v0,
            mass: m0,
            prop,
            throttle: 1.0,
            k_cal: 1.0,
            from_ignition: false,
            extra_drag_area_m2: extra,
        };
        let s = predict_stop_q(&p, &q);
        // Midpoint reference at dt 1e-4 with the same total drag.
        let accel = |h: f64, v: f64, m: f64| {
            let a = atmosphere(h);
            let g = -gravity_ecef(Vec3::new(RE + h, 0.0, 0.0)).x;
            let thrust = p.thrust(1.0, a.pressure);
            let drag =
                (p.ca0_at(v / a.speed_of_sound) * p.ref_area + extra) * 0.5 * a.density * v * v;
            g - (thrust + drag) / m
        };
        let dt = 1e-4;
        let mdot = p.mdot(1.0);
        let (mut h, mut v, mut m) = (h0, v0, m0);
        loop {
            let a1 = accel(h, v, m);
            let (h_mid, v_mid, m_mid) = (h - 0.5 * dt * v, v + 0.5 * dt * a1, m - 0.5 * dt * mdot);
            let a2 = accel(h_mid, v_mid, m_mid);
            let (h_new, v_new) = (h - dt * v_mid, v + dt * a2);
            if v_new <= V_TD {
                h += (v - V_TD) / (v - v_new) * (h_new - h);
                break;
            }
            (h, v, m) = (h_new, v_new, m - dt * mdot);
        }
        assert!(s.prop_ok);
        assert!((s.h_stop - h).abs() < 1.0, "{} vs {}", s.h_stop, h);
        let bare = predict_stop_q(
            &p,
            &StopQuery {
                extra_drag_area_m2: 0.0,
                ..q
            },
        );
        // More drag stops the fall earlier, so the ignition comes later and lower.
        assert!(
            s.h_stop > bare.h_stop + 1.0,
            "{} vs {}",
            s.h_stop,
            bare.h_stop
        );
    }
}
