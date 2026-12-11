//! Vehicle models: mass, engine cluster, gimbal, RCS, grid fins, aerodynamics
//! and configuration.

pub mod aero;
pub mod cluster;
pub mod config;
pub mod contact;
pub mod engine;
pub mod fins;
pub mod gear;
pub mod gimbal;
pub mod mass;
pub mod rcs;
pub mod throttle;

pub use aero::{Aero, AeroCoeffs, TableAero};
pub use cluster::{EngineMount, fixed_engine_loads};
pub use config::{
    ClusterConfig, ConfigError, GridFinsConfig, RcsConfig, RcsThrusterConfig, SensorsConfig,
    VehicleConfig,
};
pub use contact::{ContactParams, FootForce, foot_force};
pub use engine::{Engine, EngineOutput, LinearEngine};
pub use fins::{FIN_DEPLOY_SNAP, FINS, FinActuator, FinDeploy, FinFlow, GridFins};
pub use gear::{
    GEAR_POS_SNAP, GearActuator, GearAero, GearState, LEGS, LandingGear, LandingGearConfig,
    structural_probes,
};
pub use gimbal::GimbalActuator;
pub use mass::{MassModel, MassProperties, MassProps};
pub use rcs::{RcsModel, RcsThruster};
pub use throttle::ThrottleActuator;
