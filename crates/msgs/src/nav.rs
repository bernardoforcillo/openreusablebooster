use crate::time::TimeNs;

/// Handover state from the navigation of the previous phases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavInit {
    pub t: TimeNs,
    /// ECEF position, m.
    pub pos_ecef: [f64; 3],
    /// Earth-relative velocity, ECEF axes, m/s.
    pub vel_ecef: [f64; 3],
    /// Quaternion `[w, x, y, z]` from body to ECEF.
    pub q_ecef_b: [f64; 4],
    pub prop_mass_kg: f64,
    pub sigma_pos_m: f64,
    pub sigma_vel_mps: f64,
    pub sigma_att_rad: f64,
    pub sigma_prop_kg: f64,
}
