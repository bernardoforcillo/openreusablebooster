//! Host-side view of the batch state.

#[derive(Debug, Clone, PartialEq)]
pub struct EnvState {
    pub pos_enu: [f64; 3],
    pub vel_enu: [f64; 3],
    pub q_eb: [f64; 4],
    pub omega_b: [f64; 3],
    pub prop_mass: f64,
    pub throttle_level: f64,
    pub gimbal: [f64; 2],
    pub gear_pos: f64,
    pub spec_force_b: [f64; 3],
    pub leg_load_n: [f64; 4],
    pub tick: u32,
    pub episode_id: u32,
    pub flags: u32,
    pub contact_count: u32,
    pub invalid_cmd_count: u32,
}

/// State of every env. The GPU backend widens f32 to f64 exactly (a
/// compensated field as `f64(hi) + f64(lo)`), so `==` compares buffers
/// deterministically.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchState {
    pub envs: Vec<EnvState>,
}
