//! Vehicle configuration read from TOML. Angles in the file are in degrees.

use super::aero::TableAero;
use super::engine::LinearEngine;
use super::gear::{GearActuator, LandingGear, LandingGearConfig};
use super::gimbal::GimbalActuator;
use super::mass::MassModel;
use super::throttle::ThrottleActuator;
use crate::sensors::{
    GearSensor, Gnss, GnssConfig, Imu, ImuConfig, RadarAltimeter, RadarConfig, SensorModel,
};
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
            Self::Io(e) => write!(f, "read error: {e}"),
            Self::Parse(e) => write!(f, "TOML error: {e}"),
            Self::Invalid(s) => write!(f, "invalid configuration: {s}"),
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
    /// Diagonal `[Ixx, Iyy, Izz]` about the dry CG, kg m^2.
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
    /// First-order throttle time constant, s (0 = instantaneous).
    #[serde(default)]
    pub throttle_tau: f64,
    /// Delay between the ignition command and thrust, s.
    #[serde(default)]
    pub ignition_delay: f64,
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

/// Onboard sensors (`[sensors]` section, optional: missing fields
/// take the models' default values).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SensorsConfig {
    pub imu: ImuConfig,
    pub gnss: GnssConfig,
    pub radar: RadarConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VehicleConfig {
    pub geometry: GeometryConfig,
    pub mass: MassConfig,
    pub engine: EngineConfig,
    pub gimbal: GimbalConfig,
    pub aero: AeroConfig,
    #[serde(default)]
    pub sensors: SensorsConfig,
    pub landing_gear: LandingGearConfig,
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

    /// Engine response dynamics; starts from the minimum throttle.
    pub fn throttle(&self) -> ThrottleActuator {
        let e = &self.engine;
        ThrottleActuator::new(e.throttle_tau, e.ignition_delay, e.min_throttle)
    }

    /// Landing gear geometry and contact parameters.
    pub fn landing_gear(&self) -> LandingGear {
        LandingGear::new(self.landing_gear.clone())
    }

    /// Gear drive starting at `initial_pos` (1.0 = locked down).
    pub fn gear_actuator(&self, initial_pos: f64) -> GearActuator {
        let g = &self.landing_gear;
        GearActuator::new(g.deploy_s, g.stow_s, initial_pos)
    }

    /// Default onboard sensors (IMU, GNSS, radar, gear) from the
    /// `[sensors]` section. The IMU bias is drawn at every `reset`.
    pub fn sensor_models(&self) -> Vec<Box<dyn SensorModel>> {
        let s = &self.sensors;
        vec![
            Box::new(Imu::from_config(s.imu.clone())),
            Box::new(Gnss::from_config(s.gnss.clone())),
            Box::new(RadarAltimeter::from_config(s.radar.clone())),
            Box::new(GearSensor),
        ]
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
        c.validate()?;
        c.aero()?; // validate the tables right away
        Ok(c)
    }
}

impl VehicleConfig {
    /// Checks that the scalars are finite and within the allowed ranges, so
    /// the runtime models cannot panic or produce NaN.
    pub fn validate(&self) -> Result<(), ConfigError> {
        fn bad(name: &str, why: &str) -> Result<(), ConfigError> {
            Err(ConfigError::Invalid(format!("{name}: {why}")))
        }
        fn pos(name: &str, v: f64) -> Result<(), ConfigError> {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                bad(name, "must be finite and > 0")
            }
        }
        fn nonneg(name: &str, v: f64) -> Result<(), ConfigError> {
            if v.is_finite() && v >= 0.0 {
                Ok(())
            } else {
                bad(name, "must be finite and >= 0")
            }
        }
        fn finite(name: &str, v: f64) -> Result<(), ConfigError> {
            if v.is_finite() {
                Ok(())
            } else {
                bad(name, "must be finite")
            }
        }
        let (g, m, e, gi) = (&self.geometry, &self.mass, &self.engine, &self.gimbal);
        pos("geometry.length", g.length)?;
        pos("geometry.diameter", g.diameter)?;
        pos("geometry.ref_area", g.ref_area)?;
        pos("mass.dry_mass", m.dry_mass)?;
        for i in m.dry_inertia {
            finite("mass.dry_inertia", i)?;
        }
        finite("mass.dry_cg_x", m.dry_cg_x)?;
        pos("mass.tank_radius", m.tank_radius)?;
        finite("mass.tank_bottom_x", m.tank_bottom_x)?;
        pos("mass.prop_density", m.prop_density)?;
        pos("engine.thrust_vac", e.thrust_vac)?;
        pos("engine.isp_vac", e.isp_vac)?;
        nonneg("engine.exit_area", e.exit_area)?;
        nonneg("engine.min_throttle", e.min_throttle)?;
        nonneg("engine.max_throttle", e.max_throttle)?;
        if e.min_throttle > e.max_throttle {
            return bad("engine.min_throttle", "must be <= max_throttle");
        }
        nonneg("gimbal.max_angle_deg", gi.max_angle_deg)?;
        nonneg("gimbal.max_rate_deg_s", gi.max_rate_deg_s)?;
        nonneg("gimbal.tau", gi.tau)?;
        nonneg("engine.throttle_tau", e.throttle_tau)?;
        nonneg("engine.ignition_delay", e.ignition_delay)?;
        let s = &self.sensors;
        s.imu.validate().map_err(ConfigError::Invalid)?;
        s.gnss.validate().map_err(ConfigError::Invalid)?;
        s.radar.validate().map_err(ConfigError::Invalid)?;
        self.landing_gear.validate().map_err(ConfigError::Invalid)?;
        Ok(())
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
        assert_eq!((c.engine.throttle_tau, c.engine.ignition_delay), (0.1, 0.2));
        let t = c.throttle();
        assert_eq!((t.tau, t.ignition_delay, t.start_level), (0.1, 0.2, 0.40));
        let s = c.sensor_models();
        let names: Vec<_> = s.iter().map(|m| m.name()).collect();
        assert_eq!(names, ["imu", "gnss", "radar", "gear"]);
        let rates: Vec<_> = s.iter().map(|m| m.rate_hz()).collect();
        assert_eq!(rates, [100.0, 10.0, 20.0, 100.0]);
        let lat: Vec<_> = s.iter().map(|m| m.latency_s()).collect();
        assert_eq!(lat, [0.002, 0.05, 0.01, 0.0]);
        let g = &c.landing_gear;
        assert_eq!(g.azimuths_deg, [45.0, 135.0, 225.0, 315.0]);
        assert_eq!(
            (g.foot_radius_m, g.foot_below_nozzle_m, g.deploy_s, g.stow_s),
            (9.0, 0.5, 2.0, 4.0)
        );
        assert_eq!(
            (g.stiffness_n_per_m, g.damping_n_s_per_m, g.leg_max_load_n),
            (6.0e5, 6.0e4, 3.4e5)
        );
        assert_eq!(
            (
                g.friction_mu,
                g.friction_v_eps_mps,
                g.structural_impact_speed_mps
            ),
            (0.6, 0.05, 1.0)
        );
    }

    #[test]
    fn sensors_and_engine_dynamics_are_optional() {
        // A vehicle without [sensors] or engine dynamics uses the models'
        // defaults and an instantaneous-response engine.
        let mut t = booster_text();
        let (a, b) = (t.find("[sensors.imu]").unwrap(), t.find("[aero]").unwrap());
        t.replace_range(a..b, "");
        for line in ["throttle_tau = 0.1", "ignition_delay = 0.2"] {
            let i = t.find(line).unwrap();
            let j = i + t[i..].find('\n').unwrap();
            t.replace_range(i..=j, "");
        }
        let c: VehicleConfig = t.parse().unwrap();
        assert_eq!((c.engine.throttle_tau, c.engine.ignition_delay), (0.0, 0.0));
        assert_eq!(c.sensors.imu, ImuConfig::default());
        assert_eq!(c.sensors.gnss, GnssConfig::default());
        assert_eq!(c.sensors.radar, RadarConfig::default());
    }

    fn booster_text() -> String {
        std::fs::read_to_string(PATH).unwrap()
    }

    #[test]
    fn invalid_scalars_are_rejected_not_panicking() {
        let t = booster_text();
        let cases = [
            ("min_throttle = 0.40", "min_throttle = 1.5"),
            ("max_angle_deg = 5.0", "max_angle_deg = -5.0"),
            ("max_rate_deg_s = 20.0", "max_rate_deg_s = -1.0"),
            ("tank_radius = 1.83", "tank_radius = 0.0"),
            // Aero convention: cn >= 0 and aoa grid exactly [0, 180].
            ("1.2410, 0.6005, 0.0000]", "1.2410, -0.6005, 0.0000]"),
            ("aoa_deg = [0, 15,", "aoa_deg = [5, 15,"),
            ("throttle_tau = 0.1", "throttle_tau = -0.1"),
            ("ignition_delay = 0.2", "ignition_delay = nan"),
            ("gyro_bias_rw = 1e-6", "gyro_bias_rw = -1e-6"),
            ("latency_s = 0.05", "latency_s = inf"),
            ("rate_hz = 20.0", "rate_hz = 0.0"),
            ("stiffness_n_per_m = 6.0e5", "stiffness_n_per_m = -1.0"),
            ("friction_mu = 0.6", "friction_mu = -0.1"),
            ("deploy_s = 2.0", "deploy_s = 0.0"),
            ("foot_radius_m = 9.0", "foot_radius_m = 1.0"),
            ("foot_below_nozzle_m = 0.5", "foot_below_nozzle_m = -0.5"),
            ("leg_max_load_n = 3.4e5", "leg_max_load_n = nan"),
            ("probe_spacing_m = 5.0", "probe_spacing_m = 0.0"),
        ];
        for (from, to) in cases {
            assert!(t.contains(from), "missing {from}");
            let r = t.replacen(from, to, 1).parse::<VehicleConfig>();
            assert!(matches!(r, Err(ConfigError::Invalid(_))), "{to}: {r:?}");
        }
    }

    #[test]
    fn missing_file_is_io_error() {
        let e = VehicleConfig::load(Path::new("nonexistent.toml")).unwrap_err();
        assert!(matches!(e, ConfigError::Io(_)));
    }
}
