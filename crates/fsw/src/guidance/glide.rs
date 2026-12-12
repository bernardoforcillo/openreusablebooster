//! Aero-descent glide towards the current target.

use crate::guidance::{normal_to, tilt_lift_coeff};
use crate::math::Vec3;
use crate::rtls_consts::{GLIDE_COEFF_MIN, GLIDE_DELTA_MAX_RAD, Q_AERO_PA};

/// Inputs of the glide law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlideInputs {
    /// Predicted impact minus the current target (E, N), m.
    pub miss_en: [f64; 2],
    /// Time to go to the impact, s.
    pub t_go: f64,
    /// Air-relative velocity in ENU, m/s.
    pub v_air: Vec3,
    /// Dynamic pressure, Pa.
    pub q_pa: f64,
    /// Aerodynamic reference area, m^2.
    pub ref_area: f64,
    /// Total axial coefficient, `k_cal`-scaled.
    pub ca_total: f64,
    /// Mass, kg.
    pub mass: f64,
    /// Normal-force slope near aoa = 180 deg, per rad.
    pub cn_slope: f64,
    /// Fin-trim factor (`VehicleParams::fin_trim_eta`).
    pub trim_eta: f64,
}

/// Body +x (nose) attitude command of the aero descent in ENU.
///
/// ```text
/// a_cmd = −2·miss/t_go²
/// c     = trim_eta·cn_slope − ca_total            (tilt_lift_coeff)
/// delta = clamp(|a_cmd|·m/(q·S·|c|), 0, GLIDE_DELTA_MAX)
/// x_cmd = normalize(−v̂ − sign(c)·tan(delta)·â)
/// ```
///
/// The miss is measured from the current target. Engine-first, with `c > 0`
/// (subsonic and above Mach 2) tilting the nose away from `â` makes the net
/// aero force push along `â`; with `c < 0` (transonic: the axial force,
/// which tilts with the body, wins) the nose tilts towards `â`. `â` is taken
/// normal to `v̂`, so the angle of attack is exactly `180° − delta`.
/// `q < Q_AERO_PA`, `|c| <= GLIDE_COEFF_MIN` (no authority), a null miss or a
/// bad input: `−v̂`; a null or non-finite air velocity: local up.
pub fn glide_attitude(i: &GlideInputs) -> Vec3 {
    let speed = i.v_air.norm();
    if !speed.is_finite() || speed <= 0.0 {
        return Vec3::new(0.0, 0.0, 1.0);
    }
    let retro = -i.v_air.scale(1.0 / speed);
    let aero = i.q_pa >= Q_AERO_PA;
    if !aero {
        return retro;
    }
    let c = tilt_lift_coeff(i.cn_slope, i.ca_total, i.trim_eta);
    let denom = i.q_pa * i.ref_area * libm::fabs(c);
    let steerable = libm::fabs(c) > GLIDE_COEFF_MIN;
    if !steerable || !(denom > 0.0 && denom.is_finite()) || !(i.t_go > 0.0 && i.t_go.is_finite()) {
        return retro;
    }
    let k = -2.0 / (i.t_go * i.t_go);
    let a = [k * i.miss_en[0], k * i.miss_en[1]];
    let a_norm = libm::hypot(a[0], a[1]);
    if !a_norm.is_finite() || a_norm <= 0.0 {
        return retro;
    }
    let delta = a_norm * i.mass / denom;
    if !delta.is_finite() {
        return retro;
    }
    let delta = delta.clamp(0.0, GLIDE_DELTA_MAX_RAD);
    let l = normal_to(retro, [a[0] / a_norm, a[1] / a_norm]);
    if l == Vec3::ZERO {
        return retro;
    }
    (retro - l.scale(c.signum() * libm::tan(delta))).normalized()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angle(a: Vec3, b: Vec3) -> f64 {
        libm::atan2(a.cross(b).norm(), a.dot(b))
    }

    fn inputs(miss_en: [f64; 2], trim_eta: f64) -> GlideInputs {
        GlideInputs {
            miss_en,
            t_go: 60.0,
            v_air: Vec3::new(0.0, 0.0, -250.0),
            q_pa: 20e3,
            ref_area: 10.52,
            ca_total: 1.0,
            mass: 30e3,
            cn_slope: 2.2938,
            trim_eta,
        }
    }

    const RETRO: Vec3 = Vec3::new(0.0, 0.0, 1.0);

    #[test]
    fn zero_miss_flies_retrograde() {
        assert_eq!(glide_attitude(&inputs([0.0, 0.0], 0.591837)), RETRO);
    }

    #[test]
    fn glide_offset_from_lift_model() {
        let x = glide_attitude(&inputs([-500.0, 0.0], 0.591837));
        assert!(
            (angle(x, RETRO).to_degrees() - 6.347).abs() < 0.01,
            "{}",
            angle(x, RETRO).to_degrees()
        );
        // c = 0.591837 * 2.2938 - 1.0 = 0.3576 > 0: the fin trim cuts only
        // the normal force. The miss is to the west, the correction east:
        // the nose tilts west.
        assert!(x.x < 0.0 && x.y == 0.0 && (x.norm() - 1.0).abs() < 1e-12);
        let x = glide_attitude(&inputs([-500.0, 0.0], 1.0));
        assert!(
            (angle(x, RETRO).to_degrees() - 1.754).abs() < 0.01,
            "{}",
            angle(x, RETRO).to_degrees()
        );
        assert!(x.x < 0.0);
        // Transonic: the axial force wins (c = 1.3576 - 2.5 < 0), so the nose
        // tilts towards the correction (east).
        let i = GlideInputs {
            ca_total: 2.5,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        let x = glide_attitude(&i);
        assert!(
            (angle(x, RETRO).to_degrees() - 1.986).abs() < 0.01,
            "{}",
            angle(x, RETRO).to_degrees()
        );
        assert!(x.x > 0.0 && x.y == 0.0);
    }

    #[test]
    fn glide_limited_to_10deg() {
        let x = glide_attitude(&inputs([0.0, 50_000.0], 0.591837));
        assert!((angle(x, RETRO) - GLIDE_DELTA_MAX_RAD).abs() < 1e-12);
        assert!(x.y > 0.0);
    }

    #[test]
    fn no_glide_below_q_aero() {
        let i = GlideInputs {
            q_pa: Q_AERO_PA - 1.0,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        assert_eq!(glide_attitude(&i), RETRO);
        // No authority (|c| <= GLIDE_COEFF_MIN), bad inputs.
        let i = GlideInputs {
            ca_total: 0.591837 * 2.2938,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        assert_eq!(glide_attitude(&i), RETRO);
        let i = GlideInputs {
            t_go: 0.0,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        assert_eq!(glide_attitude(&i), RETRO);
        assert_eq!(glide_attitude(&inputs([f64::NAN, 0.0], 0.591837)), RETRO);
        let i = GlideInputs {
            q_pa: f64::NAN,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        assert_eq!(glide_attitude(&i), RETRO);
        let i = GlideInputs {
            v_air: Vec3::ZERO,
            ..inputs([-500.0, 0.0], 0.591837)
        };
        assert_eq!(glide_attitude(&i), Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn glide_measures_miss_from_the_target() {
        // Predicted impact (1000, 0) with the target at (1000, 0): no miss.
        let impact = [1000.0, 0.0];
        let target = [1000.0, 0.0];
        let miss = [impact[0] - target[0], impact[1] - target[1]];
        assert_eq!(glide_attitude(&inputs(miss, 0.591837)), RETRO);
        // The same impact against the pad origin is a 1 km miss.
        let x = glide_attitude(&inputs(impact, 0.591837));
        assert!(angle(x, RETRO) > 0.0 && x.x > 0.0);
    }
}
