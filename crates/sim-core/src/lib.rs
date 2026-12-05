//! Nucleo della simulazione: stato del corpo rigido, dinamica e integratore.

pub mod dynamics;
pub mod integrator;
pub mod state;

pub use dynamics::{Loads, StateDot, derivatives};
pub use integrator::rk4_step;
pub use state::RigidBodyState;
