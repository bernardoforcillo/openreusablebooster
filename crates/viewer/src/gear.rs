//! Landing gear constants mirrored from the vehicle definition.
//!
//! The viewer never depends on the simulator crates, so the geometry it needs
//! is repeated here (cross-checked against `vehicles/booster.toml` by a test).

/// Foot plane below the nozzle exit (`vehicles/booster.toml`
/// `[landing_gear].foot_below_nozzle_m`). From telemetry schema v5 the column
/// `base_altitude` is the altitude of the foot plane, not of the nozzle exit.
pub const FOOT_BELOW_NOZZLE_M: f64 = 0.5;
/// Number of landing legs.
pub const LEGS: usize = 4;
