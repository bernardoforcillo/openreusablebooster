//! Vehicle models: mass, engine, gimbal, aerodynamics and configuration.

pub mod aero;
pub mod config;
pub mod contact;
pub mod engine;
pub mod gear;
pub mod gimbal;
pub mod mass;
pub mod throttle;

pub use aero::{Aero, AeroCoeffs, TableAero};
pub use config::{ConfigError, SensorsConfig, VehicleConfig};
pub use contact::{ContactParams, FootForce, foot_force};
pub use engine::{Engine, EngineOutput, LinearEngine};
pub use gear::{
    GEAR_POS_SNAP, GearActuator, GearAero, GearState, LEGS, LandingGear, LandingGearConfig,
    structural_probes,
};
pub use gimbal::GimbalActuator;
pub use mass::{MassModel, MassProperties, MassProps};
pub use throttle::ThrottleActuator;
