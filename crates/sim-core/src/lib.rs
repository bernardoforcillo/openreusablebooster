//! Simulation core: rigid-body state, dynamics, integrator,
//! scenario, telemetry and multi-rate loop with interchangeable models.

pub mod contact;
pub mod dynamics;
pub mod initial;
pub mod integrator;
pub mod scenario;
pub mod sim;
pub mod state;
pub mod telemetry;

pub use self::telemetry::{Telemetry, TelemetryRow};
pub use dynamics::{Loads, StateDot, derivatives};
pub use initial::{PadGeometry, initial_pose};
pub use integrator::rk4_step;
pub use scenario::{
    DispersionsConfig, InitAttitude, InitFrame, MissionConfig, MissionProfileCfg, Scenario,
    ScenarioError,
};
pub use sim::{EndReason, EndState, RunResult, SimError, SimModels, Simulation, TouchdownState};
pub use state::RigidBodyState;
