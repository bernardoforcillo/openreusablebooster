//! Foot force law: spring-damper normal force with regularized Coulomb friction.

use nalgebra::Vector3;

/// Spring-damper foot with regularized Coulomb friction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactParams {
    pub stiffness_n_per_m: f64,
    pub damping_n_s_per_m: f64,
    pub friction_mu: f64,
    pub friction_v_eps_mps: f64,
}

/// Force on one foot and its normal component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootForce {
    pub force: Vector3<f64>,
    pub normal_n: f64,
}

impl FootForce {
    const ZERO: FootForce = FootForce {
        force: Vector3::new(0.0, 0.0, 0.0),
        normal_n: 0.0,
    };
}

/// Force on a foot.
///
/// `n`: unit ground normal (local up). `d`: penetration (stroke) in m, positive inside
/// the ground. `d_dot`: its rate in m/s. `v_t`: foot velocity relative to the ground,
/// tangential part (perpendicular to `n`), same frame as `n`. Returns zero for
/// `d <= 0` or non-finite inputs. `N = max(0, k d + c d_dot)`;
/// `F_t = -mu N v_t / sqrt(|v_t|^2 + v_eps^2)`; `force = N n + F_t`.
pub fn foot_force(
    p: &ContactParams,
    n: &Vector3<f64>,
    d: f64,
    d_dot: f64,
    v_t: &Vector3<f64>,
) -> FootForce {
    let finite = d.is_finite()
        && d_dot.is_finite()
        && n.iter().all(|x| x.is_finite())
        && v_t.iter().all(|x| x.is_finite());
    if !finite || d <= 0.0 {
        return FootForce::ZERO;
    }
    let normal_n = (p.stiffness_n_per_m * d + p.damping_n_s_per_m * d_dot).max(0.0);
    if normal_n <= 0.0 {
        return FootForce::ZERO;
    }
    let v_eps = p.friction_v_eps_mps;
    let f_t = v_t * (-p.friction_mu * normal_n / (v_t.norm_squared() + v_eps * v_eps).sqrt());
    FootForce {
        force: n * normal_n + f_t,
        normal_n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: ContactParams = ContactParams {
        stiffness_n_per_m: 6.0e5,
        damping_n_s_per_m: 6.0e4,
        friction_mu: 0.6,
        friction_v_eps_mps: 0.05,
    };

    #[test]
    fn no_force_above_ground() {
        for d in [0.0, -0.1] {
            let f = foot_force(&P, &Vector3::z(), d, 3.0, &Vector3::new(1.0, 2.0, 0.0));
            assert_eq!(f.force, Vector3::zeros());
            assert_eq!(f.normal_n, 0.0);
        }
    }

    #[test]
    fn normal_force_is_spring_plus_damper() {
        let f = foot_force(&P, &Vector3::z(), 0.1, 0.5, &Vector3::zeros());
        assert_eq!(f.normal_n, 6.0e4 + 3.0e4);
        assert_eq!(f.force, Vector3::new(0.0, 0.0, 9.0e4));
    }

    #[test]
    fn ground_never_pulls() {
        let f = foot_force(&P, &Vector3::z(), 0.01, -1.0, &Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(f.normal_n, 0.0);
        assert_eq!(f.force, Vector3::zeros());
    }

    #[test]
    fn friction_opposes_sliding_and_saturates() {
        let f = foot_force(&P, &Vector3::z(), 0.1, 0.0, &Vector3::new(1.0, 0.0, 0.0));
        let want = -0.6 * 6.0e4 / (1.0f64 + 0.05 * 0.05).sqrt();
        assert!((f.force.x - want).abs() < 1e-9 && f.force.y == 0.0);
    }

    #[test]
    fn friction_is_linear_near_zero_speed() {
        let f = foot_force(&P, &Vector3::z(), 0.1, 0.0, &Vector3::new(1e-3, 0.0, 0.0));
        let ratio = f.force.x / (-0.6 * f.normal_n * 1e-3 / 0.05);
        assert!((ratio - 1.0).abs() < 1e-3, "ratio {ratio}");
    }

    #[test]
    fn nan_inputs_give_zero_force() {
        let nan = f64::NAN;
        let v = Vector3::new(1.0, 0.0, 0.0);
        let cases = [
            foot_force(&P, &Vector3::z(), nan, 0.0, &v),
            foot_force(&P, &Vector3::z(), 0.1, nan, &v),
            foot_force(&P, &Vector3::z(), 0.1, 0.0, &Vector3::new(nan, 0.0, 0.0)),
        ];
        for f in cases {
            assert_eq!(f.force, Vector3::zeros());
            assert_eq!(f.normal_n, 0.0);
        }
    }
}
