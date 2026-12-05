//! Nucleo della simulazione: stato del corpo rigido, dinamica, integratore,
//! scenario, telemetria (anche Parquet) e loop multi-frequenza.

pub mod dynamics;
pub mod integrator;
pub mod scenario;
pub mod sim;
pub mod state;
pub mod telemetry;
pub mod telemetry_parquet;

pub use dynamics::{Loads, StateDot, derivatives};
pub use integrator::rk4_step;
pub use scenario::{Scenario, ScenarioError};
pub use sim::{EndReason, RunResult, SimError, Simulation, TouchdownState};
pub use state::RigidBodyState;
pub use telemetry::{Telemetry, TelemetryRow};
pub use telemetry_parquet::{TelemetryError, read_parquet, write_parquet};
