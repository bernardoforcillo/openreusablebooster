//! Nucleo della simulazione: stato del corpo rigido, dinamica, integratore,
//! scenario, telemetria e loop multi-frequenza con modelli intercambiabili.

pub mod dynamics;
pub mod integrator;
pub mod scenario;
pub mod sim;
pub mod state;
pub mod telemetry;

pub use self::telemetry::{Telemetry, TelemetryRow};
pub use dynamics::{Loads, StateDot, derivatives};
pub use integrator::rk4_step;
pub use scenario::{Scenario, ScenarioError};
pub use sim::{EndReason, RunResult, SimError, SimModels, Simulation, TouchdownState};
pub use state::RigidBodyState;
