//! Modelli del veicolo: massa, motore, gimbal, aerodinamica e configurazione.

pub mod aero;
pub mod config;
pub mod engine;
pub mod gimbal;
pub mod mass;

pub use aero::{Aero, AeroCoeffs, TableAero};
pub use config::{ConfigError, VehicleConfig};
pub use engine::{Engine, EngineOutput, LinearEngine};
pub use gimbal::GimbalActuator;
pub use mass::{MassModel, MassProps};
