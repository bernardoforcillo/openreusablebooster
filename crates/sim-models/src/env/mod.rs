//! Environment models: gravity, atmosphere, wind, Earth rotation.

pub mod atmosphere;
pub mod earth;
pub mod gravity;
pub mod wind;

pub use atmosphere::{AtmoSample, Atmosphere, Us76Extended, UsStd1976, Vacuum};
pub use earth::OMEGA_EARTH;
pub use gravity::{Gravity, PointMassJ2};
pub use wind::{ConstantWind, Wind};
