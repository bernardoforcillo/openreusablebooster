use nalgebra::{UnitQuaternion, Vector3};

/// Stato del corpo rigido in frame inerziale centrato nella Terra (ECI).
///
/// `att_ib` ruota vettori dal frame corpo a quello inerziale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidBodyState {
    pub pos_i: Vector3<f64>,
    pub vel_i: Vector3<f64>,
    pub att_ib: UnitQuaternion<f64>,
    pub omega_b: Vector3<f64>,
    pub prop_mass: f64,
}
