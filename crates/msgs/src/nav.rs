use crate::time::TimeNs;

/// Stato di consegna dalla navigazione delle fasi precedenti.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavInit {
    pub t: TimeNs,
    /// Posizione ECEF, m.
    pub pos_ecef: [f64; 3],
    /// Velocita' relativa alla Terra, assi ECEF, m/s.
    pub vel_ecef: [f64; 3],
    /// Quaternione `[w, x, y, z]` da corpo a ECEF.
    pub q_ecef_b: [f64; 4],
    pub prop_mass_kg: f64,
    pub sigma_pos_m: f64,
    pub sigma_vel_mps: f64,
    pub sigma_att_rad: f64,
    pub sigma_prop_kg: f64,
}
