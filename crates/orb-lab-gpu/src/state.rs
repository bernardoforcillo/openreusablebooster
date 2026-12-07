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
    /// Episode monitor (`TICK_NONE` = none): first `FLAG_GROUND` tick, start
    /// of the current still run, latched end reason (0 = running) and its
    /// tick.
    pub first_contact_tick: u32,
    pub still_since_tick: u32,
    pub end_reason: u32,
    pub end_tick: u32,
    /// Touchdown snapshot (`SF_TD`, `SIG_TD_*` order), 0 before the first
    /// contact.
    pub touchdown: [f64; 6],
    /// Propellant flow of the last integrated tick, kg/s.
    pub mdot_last: f64,
    /// First tick of the thrust loss (`SU_LOSS_ONSET_TICK`).
    pub loss_onset_tick: u32,
    /// The gear lock fails (`SU_GEAR_LOCK_FAILS`).
    pub gear_lock_fails: bool,
}

/// State of every env. The GPU backend widens f32 to f64 exactly (a
/// compensated field as `f64(hi) + f64(lo)`), so `==` compares buffers
/// deterministically.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchState {
    pub envs: Vec<EnvState>,
}
