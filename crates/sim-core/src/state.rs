use nalgebra::{UnitQuaternion, Vector3};

/// Rigid-body state in the Earth-centered inertial frame (ECI).
///
/// `att_ib` rotates vectors from the body frame to the inertial one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidBodyState {
    pub pos_i: Vector3<f64>,
    pub vel_i: Vector3<f64>,
    pub att_ib: UnitQuaternion<f64>,
    pub omega_b: Vector3<f64>,
    pub prop_mass: f64,
}
