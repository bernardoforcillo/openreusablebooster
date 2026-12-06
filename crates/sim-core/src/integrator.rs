use crate::dynamics::StateDot;
use crate::state::RigidBodyState;
use nalgebra::UnitQuaternion;

/// One Runge-Kutta 4 step with the quaternion renormalized at the end of the step.
pub fn rk4_step(
    s: &RigidBodyState,
    dt: f64,
    f: impl Fn(&RigidBodyState) -> StateDot,
) -> RigidBodyState {
    let k1 = f(s);
    let k2 = f(&advance(s, &k1, 0.5 * dt));
    let k3 = f(&advance(s, &k2, 0.5 * dt));
    let k4 = f(&advance(s, &k3, dt));

    let w = dt / 6.0;
    let q = s.att_ib.into_inner() + (k1.d_att + k2.d_att * 2.0 + k3.d_att * 2.0 + k4.d_att) * w;
    RigidBodyState {
        pos_i: s.pos_i + (k1.d_pos + 2.0 * k2.d_pos + 2.0 * k3.d_pos + k4.d_pos) * w,
        vel_i: s.vel_i + (k1.d_vel + 2.0 * k2.d_vel + 2.0 * k3.d_vel + k4.d_vel) * w,
        att_ib: UnitQuaternion::new_normalize(q),
        omega_b: s.omega_b + (k1.d_omega + 2.0 * k2.d_omega + 2.0 * k3.d_omega + k4.d_omega) * w,
        prop_mass: s.prop_mass + (k1.d_prop + 2.0 * k2.d_prop + 2.0 * k3.d_prop + k4.d_prop) * w,
    }
}

/// Intermediate stage state `s + h * k`; the quaternion is normalized only
/// for the stage evaluation.
fn advance(s: &RigidBodyState, k: &StateDot, h: f64) -> RigidBodyState {
    RigidBodyState {
        pos_i: s.pos_i + k.d_pos * h,
        vel_i: s.vel_i + k.d_vel * h,
        att_ib: UnitQuaternion::new_normalize(s.att_ib.into_inner() + k.d_att * h),
        omega_b: s.omega_b + k.d_omega * h,
        prop_mass: s.prop_mass + k.d_prop * h,
    }
}
