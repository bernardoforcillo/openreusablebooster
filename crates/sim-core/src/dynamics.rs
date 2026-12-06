use crate::state::RigidBodyState;
use nalgebra::{Matrix3, Quaternion, Vector3};

/// Time derivative of the state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateDot {
    pub d_pos: Vector3<f64>,
    pub d_vel: Vector3<f64>,
    pub d_att: Quaternion<f64>,
    pub d_omega: Vector3<f64>,
    pub d_prop: f64,
}

/// Applied loads: force in the inertial frame, moment in the body frame,
/// propellant flow rate (positive = consumption).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loads {
    pub force_i: Vector3<f64>,
    pub torque_b: Vector3<f64>,
    pub mdot: f64,
}

/// Computes the state derivatives.
///
/// Rotation: Euler equations `I·ω̇ = τ − ω × Iω`. The inertia-variation term
/// (dI/dt, due to propellant consumption) is deliberately neglected.
pub fn derivatives(
    s: &RigidBodyState,
    mass: f64,
    inertia_b: &Matrix3<f64>,
    loads: &Loads,
) -> StateDot {
    let omega = s.omega_b;
    let h = inertia_b * omega;
    let rhs = loads.torque_b - omega.cross(&h);
    // A singular inertia is an input error: fail explicitly.
    let d_omega = inertia_b
        .try_inverse()
        .expect("inertia_b must be invertible (positive definite)")
        * rhs;
    let d_att = s.att_ib.into_inner() * Quaternion::new(0.0, omega.x, omega.y, omega.z) * 0.5;
    StateDot {
        d_pos: s.vel_i,
        d_vel: loads.force_i / mass,
        d_att,
        d_omega,
        d_prop: -loads.mdot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrator::rk4_step;
    use approx::assert_relative_eq;
    use nalgebra::UnitQuaternion;

    fn initial(pos: Vector3<f64>, omega: Vector3<f64>) -> RigidBodyState {
        RigidBodyState {
            pos_i: pos,
            vel_i: Vector3::zeros(),
            att_ib: UnitQuaternion::identity(),
            omega_b: omega,
            prop_mass: 100.0,
        }
    }

    #[test]
    fn free_fall_constant_gravity() {
        let m = 10.0;
        let inertia = Matrix3::identity();
        let loads = Loads {
            force_i: Vector3::new(0.0, 0.0, -m * 9.81),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        let f = |s: &RigidBodyState| derivatives(s, m, &inertia, &loads);
        let mut s = initial(Vector3::new(0.0, 0.0, 1000.0), Vector3::zeros());
        for _ in 0..10_000 {
            s = rk4_step(&s, 1e-3, f);
        }
        assert_relative_eq!(s.pos_i.z, 1000.0 - 0.5 * 9.81 * 100.0, epsilon = 1e-9);
        assert_relative_eq!(s.vel_i.z, -98.1, epsilon = 1e-9);
    }

    #[test]
    fn torque_free_spin_conserves_angular_momentum() {
        let inertia = Matrix3::from_diagonal(&Vector3::new(1.0, 2.0, 3.0));
        let loads = Loads {
            force_i: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        let f = |s: &RigidBodyState| derivatives(s, 1.0, &inertia, &loads);
        let mut s = initial(Vector3::zeros(), Vector3::new(0.1, 1.0, 0.1));
        let h0 = (inertia * s.omega_b).norm();
        for _ in 0..10_000 {
            s = rk4_step(&s, 1e-3, f);
        }
        let h = (inertia * s.omega_b).norm();
        assert_relative_eq!(h, h0, max_relative = 1e-9);
        assert_relative_eq!(s.att_ib.into_inner().norm(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn mass_flow_reduces_propellant() {
        let inertia = Matrix3::identity();
        let loads = Loads {
            force_i: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mdot: 10.0,
        };
        let f = |s: &RigidBodyState| derivatives(s, 1.0, &inertia, &loads);
        let mut s = initial(Vector3::zeros(), Vector3::zeros());
        for _ in 0..2_000 {
            s = rk4_step(&s, 1e-3, f);
        }
        assert_relative_eq!(s.prop_mass, 100.0 - 20.0, epsilon = 1e-9);
    }

    #[test]
    fn attitude_kinematics_constant_rate_about_z() {
        let inertia = Matrix3::identity();
        let loads = Loads {
            force_i: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        let f = |s: &RigidBodyState| derivatives(s, 1.0, &inertia, &loads);
        let mut s = initial(Vector3::zeros(), Vector3::new(0.0, 0.0, 0.1));
        for _ in 0..10_000 {
            s = rk4_step(&s, 1e-3, f);
        }
        assert_relative_eq!(s.att_ib.angle(), 1.0, epsilon = 1e-9);
        let axis = s.att_ib.axis().expect("rotation is non-trivial");
        assert_relative_eq!(axis.z, 1.0, epsilon = 1e-9);
        let v = s.att_ib * Vector3::new(1.0, 0.0, 0.0);
        assert_relative_eq!(v.x, 1.0_f64.cos(), epsilon = 1e-9);
        assert_relative_eq!(v.y, 1.0_f64.sin(), epsilon = 1e-9);
        assert_relative_eq!(v.z, 0.0, epsilon = 1e-9);
    }

    #[test]
    #[should_panic(expected = "inertia_b must be invertible")]
    fn singular_inertia_panics() {
        let loads = Loads {
            force_i: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        let s = initial(Vector3::zeros(), Vector3::zeros());
        let _ = derivatives(&s, 1.0, &Matrix3::zeros(), &loads);
    }

    #[test]
    fn attitude_kinematics_pins_quaternion_product_order() {
        // From identity all rotations about a single axis commute, so the
        // previous test does not distinguish q*(0,w) from (0,w)*q. Here the initial
        // attitude does not commute with the rotation about z: this test pins
        // the product order (body-frame rate = right multiplication).
        let inertia = Matrix3::identity();
        let loads = Loads {
            force_i: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        let f = |s: &RigidBodyState| derivatives(s, 1.0, &inertia, &loads);
        let q0 = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::FRAC_PI_2);
        let mut s = initial(Vector3::zeros(), Vector3::new(0.0, 0.0, 0.1));
        s.att_ib = q0;
        for _ in 0..10_000 {
            s = rk4_step(&s, 1e-3, f);
        }
        let expected = q0 * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 1.0);
        assert!(s.att_ib.angle_to(&expected) < 1e-9);
    }
}
