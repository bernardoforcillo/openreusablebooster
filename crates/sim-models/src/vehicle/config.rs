//! Configurazione del veicolo letta da TOML. Gli angoli nel file sono in gradi.

use super::aero::TableAero;
use super::engine::LinearEngine;
use super::gimbal::GimbalActuator;
use super::mass::MassModel;
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum ConfigError {
    Io(std::io::Error),
    Parse(toml::de::Error),
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "errore di lettura: {e}"),
            Self::Parse(e) => write!(f, "errore TOML: {e}"),
            Self::Invalid(s) => write!(f, "configurazione non valida: {s}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[derive(Debug, Clone, Deserialize)]
pub struct GeometryConfig {
    pub length: f64,
    pub diameter: f64,
    pub ref_area: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MassConfig {
    pub dry_mass: f64,
    /// Diagonale `[Ixx, Iyy, Izz]` attorno al cg a secco, kg m^2.
    pub dry_inertia: [f64; 3],
    pub dry_cg_x: f64,
    pub tank_radius: f64,
    pub tank_bottom_x: f64,
    pub prop_density: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EngineConfig {
    pub thrust_vac: f64,
    pub isp_vac: f64,
    pub exit_area: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GimbalConfig {
    pub max_angle_deg: f64,
    pub max_rate_deg_s: f64,
    pub tau: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AeroConfig {
    pub mach: Vec<f64>,
    pub aoa_deg: Vec<f64>,
    pub ca: Vec<Vec<f64>>,
    pub cn: Vec<Vec<f64>>,
    pub xcp: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VehicleConfig {
    pub geometry: GeometryConfig,
    pub mass: MassConfig,
    pub engine: EngineConfig,
    pub gimbal: GimbalConfig,
    pub aero: AeroConfig,
}

impl VehicleConfig {
    pub fn load(path: &Path) -> Result<VehicleConfig, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(ConfigError::Io)?;
        text.parse()
    }

    pub fn mass_model(&self) -> MassModel {
        let m = &self.mass;
        MassModel {
            dry_mass: m.dry_mass,
            dry_inertia_b: Matrix3::from_diagonal(&Vector3::from(m.dry_inertia)),
            dry_cg_x: m.dry_cg_x,
            tank_radius: m.tank_radius,
            tank_bottom_x: m.tank_bottom_x,
            prop_density: m.prop_density,
        }
    }

    pub fn engine(&self) -> LinearEngine {
        let e = &self.engine;
        LinearEngine {
            thrust_vac: e.thrust_vac,
            isp_vac: e.isp_vac,
            exit_area: e.exit_area,
            min_throttle: e.min_throttle,
            max_throttle: e.max_throttle,
        }
    }

    pub fn gimbal(&self) -> GimbalActuator {
        let g = &self.gimbal;
        GimbalActuator::new(
            g.max_angle_deg.to_radians(),
            g.max_rate_deg_s.to_radians(),
            g.tau,
        )
    }

    pub fn aero(&self) -> Result<TableAero, ConfigError> {
        let a = &self.aero;
        let aoa = a.aoa_deg.iter().map(|d| d.to_radians()).collect();
        TableAero::new(
            a.mach.clone(),
            aoa,
            a.ca.clone(),
            a.cn.clone(),
            a.xcp.clone(),
        )
    }
}

impl std::str::FromStr for VehicleConfig {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let c: VehicleConfig = toml::from_str(s).map_err(ConfigError::Parse)?;
        c.aero()?; // valida le tabelle subito
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::aero::Aero;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    #[test]
    fn booster_toml_loads() {
        let c = VehicleConfig::load(Path::new(PATH)).unwrap();
        assert_eq!(c.mass.dry_mass, 22200.0);
        assert_eq!(c.geometry.length, 41.2);
        assert_eq!(c.engine.thrust_vac, 914e3);
        let g = c.gimbal();
        assert!((g.max_angle - 5.0_f64.to_radians()).abs() < 1e-15);
        assert!((g.max_rate - 20.0_f64.to_radians()).abs() < 1e-15);
        assert_eq!(g.tau, 0.05);
        let a = c.aero().unwrap();
        let k = a.coeffs(0.0, 0.0);
        assert!((k.ca - 0.30).abs() < 1e-9 && k.cn == 0.0);
        assert_eq!(c.mass_model().properties(0.0).mass, 22200.0);
        assert_eq!(c.engine().min_throttle, 0.40);
    }

    #[test]
    fn missing_file_is_io_error() {
        let e = VehicleConfig::load(Path::new("nonexistent.toml")).unwrap_err();
        assert!(matches!(e, ConfigError::Io(_)));
    }
}
