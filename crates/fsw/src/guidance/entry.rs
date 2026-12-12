//! Entry-burn steering towards the current target, and the heating proxy.

use crate::guidance::lateral::{BLEND_GAIN_MIN, BlendInputs, blended_gain};
use crate::guidance::normal_to;
use crate::math::Vec3;
use crate::rtls_consts::{ENTRY_STEER_MAX_RAD, HEAT_K_SG};

/// Sutton-Graves heating proxy for a 1 m nose radius, W/m^2:
/// `1.7415e-4·sqrt(rho/1.0)·|v|^3` (the same constant as the simulator).
pub fn heat_proxy(density: f64, speed: f64) -> f64 {
    let v = libm::fabs(speed);
    HEAT_K_SG * libm::sqrt(density / 1.0) * v * v * v
}

/// Inputs of the entry-burn steering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntrySteerInputs {
    /// Predicted impact minus the current target (E, N), m.
    pub miss_en: [f64; 2],
    /// Predicted time to impact, s.
    pub t_impact: f64,
    /// Velocity change left in the entry burn, m/s.
    pub dv_left_mps: f64,
    /// Air-relative velocity in ENU, m/s.
    pub v_air: Vec3,
    /// Net lateral gain of a tilt during the burn.
    pub gain: BlendInputs,
}

/// Entry-burn thrust direction in ENU:
///
/// ```text
/// dv_lat = −miss/t_impact
/// eps = min(asin(min(|dv_lat|/dv_left, 1)), ENTRY_STEER_MAX)
/// dir = normalize(−v̂ + tan(eps)·s·l̂)    s = sign(G) (blended_gain)
/// ```
///
/// `l̂` is the direction of `dv_lat` taken normal to `v̂`, so the thrust leaves
/// `−v̂` by exactly `eps` (the rotation `EntryModel` predicts). With
/// `|G| <= BLEND_GAIN_MIN`, a null correction or a bad input (non-finite,
/// `t_impact <= 0`, `dv_left <= 0`, correction parallel to `v̂`): `−v̂`. A
/// null or non-finite air velocity gives local up.
pub fn entry_steer_direction(i: &EntrySteerInputs) -> Vec3 {
    let speed = i.v_air.norm();
    if !speed.is_finite() || speed <= 0.0 {
        return Vec3::new(0.0, 0.0, 1.0);
    }
    let retro = -i.v_air.scale(1.0 / speed);
    let gain = blended_gain(&i.gain);
    let steerable = libm::fabs(gain) > BLEND_GAIN_MIN;
    if !steerable {
        return retro;
    }
    if !(i.t_impact > 0.0 && i.t_impact.is_finite())
        || !(i.dv_left_mps > 0.0 && i.dv_left_mps.is_finite())
    {
        return retro;
    }
    let dv_lat = [-i.miss_en[0] / i.t_impact, -i.miss_en[1] / i.t_impact];
    let n = libm::hypot(dv_lat[0], dv_lat[1]);
    if !n.is_finite() || n <= 0.0 {
        return retro;
    }
    let eps = libm::asin((n / i.dv_left_mps).min(1.0)).min(ENTRY_STEER_MAX_RAD);
    let s = gain.signum();
    let l = normal_to(retro, [s * dv_lat[0] / n, s * dv_lat[1] / n]);
    if l == Vec3::ZERO {
        return retro;
    }
    (retro + l.scale(libm::tan(eps))).normalized()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain(thrust: f64) -> BlendInputs {
        BlendInputs {
            thrust,
            q_pa: 20e3,
            ref_area: 10.52,
            ca_total: 1.0,
            mass: 35e3,
            h: 40e3,
            cn_slope: 2.2938,
            trim_eta: 0.6,
        }
    }

    fn angle(a: Vec3, b: Vec3) -> f64 {
        libm::atan2(a.cross(b).norm(), a.dot(b))
    }

    #[test]
    fn heat_proxy_formula() {
        let h = heat_proxy(1e-3, 1000.0);
        assert!((h - 5507.1).abs() < 0.1, "{h}");
        assert_eq!(heat_proxy(1e-3, -1000.0), h);
        assert_eq!(heat_proxy(0.0, 1000.0), 0.0);
    }

    #[test]
    fn entry_steer_tilts_towards_the_correction() {
        let v_air = Vec3::new(0.0, 0.0, -1000.0);
        let retro = Vec3::new(0.0, 0.0, 1.0);
        let base = EntrySteerInputs {
            miss_en: [0.0, -1500.0],
            t_impact: 100.0,
            dv_left_mps: 300.0,
            v_air,
            gain: gain(1.9e6),
        };
        assert!(blended_gain(&base.gain) > BLEND_GAIN_MIN);
        let d = entry_steer_direction(&base);
        let expect = libm::asin(15.0 / 300.0);
        assert!((expect.to_degrees() - 2.866).abs() < 0.01);
        assert!((angle(d, retro).to_degrees() - 2.866).abs() < 0.01);
        assert!(d.y > 0.0 && d.x == 0.0 && (d.norm() - 1.0).abs() < 1e-12);

        // A correction that needs more than 6 deg is clamped to 6 deg.
        let far = EntrySteerInputs {
            miss_en: [0.0, -8000.0],
            ..base
        };
        let d = entry_steer_direction(&far);
        assert!((angle(d, retro) - ENTRY_STEER_MAX_RAD).abs() < 1e-12);
        assert!(d.y > 0.0);

        // A negative net gain (the aero term `q S (eta cn - ca)` wins over a
        // low thrust) tilts towards -N.
        let neg = EntrySteerInputs {
            gain: gain(0.02e6),
            ..base
        };
        assert!(blended_gain(&neg.gain) < -BLEND_GAIN_MIN);
        let d = entry_steer_direction(&neg);
        assert!((angle(d, retro).to_degrees() - 2.866).abs() < 0.01);
        assert!(d.y < 0.0);
    }

    #[test]
    fn entry_steer_falls_back_to_retrograde() {
        let v_air = Vec3::new(300.0, 0.0, -1200.0);
        let retro = -v_air.normalized();
        let base = EntrySteerInputs {
            miss_en: [0.0, -1500.0],
            t_impact: 100.0,
            dv_left_mps: 300.0,
            v_air,
            gain: gain(1.9e6),
        };
        let small = EntrySteerInputs {
            gain: BlendInputs {
                thrust: 0.0,
                q_pa: 0.0,
                ..base.gain
            },
            ..base
        };
        assert_eq!(entry_steer_direction(&small), retro);
        let zero = EntrySteerInputs {
            miss_en: [0.0, 0.0],
            ..base
        };
        assert_eq!(entry_steer_direction(&zero), retro);
        for bad in [
            EntrySteerInputs {
                t_impact: 0.0,
                ..base
            },
            EntrySteerInputs {
                dv_left_mps: 0.0,
                ..base
            },
            EntrySteerInputs {
                miss_en: [f64::NAN, 0.0],
                ..base
            },
            EntrySteerInputs {
                t_impact: f64::NAN,
                ..base
            },
        ] {
            assert_eq!(entry_steer_direction(&bad), retro);
        }
        let nan_v = EntrySteerInputs {
            v_air: Vec3::new(f64::NAN, 0.0, 0.0),
            ..base
        };
        assert_eq!(entry_steer_direction(&nan_v), Vec3::new(0.0, 0.0, 1.0));
        // Off-vertical air velocity: the tilt is still exactly eps.
        let d = entry_steer_direction(&base);
        assert!((angle(d, retro).to_degrees() - 2.866).abs() < 0.01);
    }
}
