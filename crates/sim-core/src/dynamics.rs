use crate::state::RigidBodyState;
use nalgebra::{Matrix3, Quaternion, Vector3};

/// Derivata temporale dello stato.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateDot {
    pub d_pos: Vector3<f64>,
    pub d_vel: Vector3<f64>,
    pub d_att: Quaternion<f64>,
    pub d_omega: Vector3<f64>,
    pub d_prop: f64,
}

/// Carichi applicati: forza in frame inerziale, momento in frame corpo,
/// portata di propellente (positiva = consumo).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loads {
    pub force_i: Vector3<f64>,
    pub torque_b: Vector3<f64>,
    pub mdot: f64,
}

/// Calcola le derivate dello stato.
///
/// Rotazione: equazioni di Eulero `I·ω̇ = τ − ω × Iω`. Il termine di variazione
/// d'inerzia (dI/dt, dovuto al consumo di propellente) e' trascurato per scelta.
pub fn derivatives(
    s: &RigidBodyState,
    mass: f64,
    inertia_b: &Matrix3<f64>,
    loads: &Loads,
) -> StateDot {
    let omega = s.omega_b;
    let h = inertia_b * omega;
    let rhs = loads.torque_b - omega.cross(&h);
    // Il tensore d'inerzia e' definito positivo: l'inversione non fallisce.
    let d_omega = inertia_b
        .try_inverse()
        .map_or_else(Vector3::zeros, |inv| inv * rhs);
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
}
