//! Vehicle configuration read from TOML. Angles in the file are in degrees.

use super::aero::TableAero;
use super::cluster::EngineMount;
use super::engine::LinearEngine;
use super::fins::{FINS, GridFins};
use super::gear::{GearActuator, LandingGear, LandingGearConfig};
use super::gimbal::GimbalActuator;
use super::mass::MassModel;
use super::rcs::{RcsModel, RcsThruster};
use super::throttle::ThrottleActuator;
use crate::sensors::{
    FinPositionSensor, GearSensor, Gnss, GnssConfig, Imu, ImuConfig, RadarAltimeter, RadarConfig,
    SensorModel,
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

/// `[cluster]` section: engine 0 is the centre engine on the axis, the
/// others sit on a circle and copy `[engine]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterConfig {
    /// Total number of engines, centre included.
    pub count: usize,
    /// Radius of the outer engines' circle, m.
    pub outer_radius_m: f64,
    /// Azimuths of engines 1.., from body +y towards +z, deg.
    pub outer_azimuths_deg: Vec<f64>,
}

/// One RCS thruster of `[[rcs.thrusters]]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RcsThrusterConfig {
    /// Position, m, body axes.
    pub pos_m: [f64; 3],
    /// Unit force direction, body axes.
    pub dir: [f64; 3],
    pub thrust_n: f64,
}

/// `[rcs]` section: cold-gas thrusters (bit j of the valve mask = thruster j).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RcsConfig {
    pub isp_s: f64,
    pub gas_mass_kg: f64,
    pub thrusters: Vec<RcsThrusterConfig>,
}

/// `[grid_fins]` section (angles in degrees).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridFinsConfig {
    pub azimuths_deg: Vec<f64>,
    pub hinge_x_m: f64,
    pub span_radius_m: f64,
    pub area_m2: f64,
    pub cn_delta_per_rad: f64,
    pub max_deflection_deg: f64,
    pub max_rate_deg_s: f64,
    pub tau_s: f64,
    pub deploy_s: f64,
    pub drag_area_m2: f64,
    pub eff_mach: Vec<f64>,
    pub eff: Vec<f64>,
}

/// Fin azimuths the FSW allocation relies on, deg.
const FIN_AZIMUTHS_DEG: [f64; FINS] = [0.0, 90.0, 180.0, 270.0];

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
    #[serde(default)]
    pub cluster: Option<ClusterConfig>,
    #[serde(default)]
    pub rcs: Option<RcsConfig>,
    #[serde(default)]
    pub grid_fins: Option<GridFinsConfig>,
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
    /// `[sensors]` section, plus the grid-fin position sensor when the
    /// vehicle has `[grid_fins]`. The IMU bias is drawn at every `reset`.
    pub fn sensor_models(&self) -> Vec<Box<dyn SensorModel>> {
        let s = &self.sensors;
        let mut v: Vec<Box<dyn SensorModel>> = vec![
            Box::new(Imu::from_config(s.imu.clone())),
            Box::new(Gnss::from_config(s.gnss.clone())),
            Box::new(RadarAltimeter::from_config(s.radar.clone())),
            Box::new(GearSensor),
        ];
        if self.grid_fins.is_some() {
            v.push(Box::new(FinPositionSensor));
        }
        v
    }

    /// Engine mount points: `[centre]` without `[cluster]`, else the centre
    /// engine (index 0, gimballed) then the outer ring (fixed).
    pub fn engine_mounts(&self) -> Vec<EngineMount> {
        let centre = EngineMount {
            pos_b: Vector3::zeros(),
            gimballed: true,
        };
        let mut mounts = vec![centre];
        if let Some(c) = &self.cluster {
            for az in &c.outer_azimuths_deg {
                let (s, co) = az.to_radians().sin_cos();
                mounts.push(EngineMount {
                    pos_b: Vector3::new(0.0, c.outer_radius_m * co, c.outer_radius_m * s),
                    gimballed: false,
                });
            }
        }
        mounts
    }

    /// Cold-gas RCS, if the vehicle has a `[rcs]` section.
    pub fn rcs_model(&self) -> Option<RcsModel> {
        let r = self.rcs.as_ref()?;
        Some(RcsModel {
            thrusters: r
                .thrusters
                .iter()
                .map(|t| RcsThruster {
                    pos_b: Vector3::from(t.pos_m),
                    dir_b: Vector3::from(t.dir),
                    thrust_n: t.thrust_n,
                })
                .collect(),
            isp_s: r.isp_s,
            gas_mass_kg: r.gas_mass_kg,
        })
    }

    /// Grid fins with angles in radians, if the vehicle has `[grid_fins]`.
    pub fn grid_fins(&self) -> Option<GridFins> {
        let g = self.grid_fins.as_ref()?;
        let mut azimuths = [0.0; FINS];
        for (a, d) in azimuths.iter_mut().zip(&g.azimuths_deg) {
            *a = d.to_radians();
        }
        Some(GridFins {
            azimuths,
            hinge_x_m: g.hinge_x_m,
            span_radius_m: g.span_radius_m,
            area_m2: g.area_m2,
            cn_delta_per_rad: g.cn_delta_per_rad,
            max_deflection: g.max_deflection_deg.to_radians(),
            max_rate: g.max_rate_deg_s.to_radians(),
            tau_s: g.tau_s,
            deploy_s: g.deploy_s,
            drag_area_m2: g.drag_area_m2,
            eff_mach: g.eff_mach.clone(),
            eff: g.eff.clone(),
        })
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
        if let Some(c) = &self.cluster {
            if !(1..=16).contains(&c.count) {
                return bad("cluster.count", "must be in 1..=16");
            }
            if c.outer_azimuths_deg.len() != c.count - 1 {
                return bad("cluster.outer_azimuths_deg", "must have count - 1 entries");
            }
            pos("cluster.outer_radius_m", c.outer_radius_m)?;
            for &a in &c.outer_azimuths_deg {
                finite("cluster.outer_azimuths_deg", a)?;
            }
        }
        if let Some(r) = &self.rcs {
            pos("rcs.isp_s", r.isp_s)?;
            pos("rcs.gas_mass_kg", r.gas_mass_kg)?;
            if r.thrusters.len() > 8 {
                return bad("rcs.thrusters", "at most 8 thrusters (one mask bit each)");
            }
            for t in &r.thrusters {
                for p in t.pos_m {
                    finite("rcs.thrusters.pos_m", p)?;
                }
                let n = Vector3::from(t.dir).norm();
                if !(n.is_finite() && (n - 1.0).abs() <= 1e-9) {
                    return bad("rcs.thrusters.dir", "must be a unit vector (+-1e-9)");
                }
                pos("rcs.thrusters.thrust_n", t.thrust_n)?;
            }
        }
        if let Some(g) = &self.grid_fins {
            if g.azimuths_deg[..] != FIN_AZIMUTHS_DEG[..] {
                return bad(
                    "grid_fins.azimuths_deg",
                    "must be exactly [0, 90, 180, 270]",
                );
            }
            pos("grid_fins.hinge_x_m", g.hinge_x_m)?;
            pos("grid_fins.span_radius_m", g.span_radius_m)?;
            pos("grid_fins.area_m2", g.area_m2)?;
            pos("grid_fins.cn_delta_per_rad", g.cn_delta_per_rad)?;
            pos("grid_fins.max_deflection_deg", g.max_deflection_deg)?;
            pos("grid_fins.max_rate_deg_s", g.max_rate_deg_s)?;
            pos("grid_fins.tau_s", g.tau_s)?;
            pos("grid_fins.deploy_s", g.deploy_s)?;
            pos("grid_fins.drag_area_m2", g.drag_area_m2)?;
            if g.eff_mach.is_empty() {
                return bad("grid_fins.eff_mach", "must not be empty");
            }
            if g.eff.len() != g.eff_mach.len() {
                return bad("grid_fins.eff", "must have the length of eff_mach");
            }
            for &m in &g.eff_mach {
                finite("grid_fins.eff_mach", m)?;
            }
            if g.eff_mach.windows(2).any(|w| w[1] <= w[0]) {
                return bad("grid_fins.eff_mach", "must be strictly increasing");
            }
            for &e in &g.eff {
                nonneg("grid_fins.eff", e)?;
            }
        }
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
        assert_eq!(names, ["imu", "gnss", "radar", "gear", "fins"]);
        let rates: Vec<_> = s.iter().map(|m| m.rate_hz()).collect();
        assert_eq!(rates, [100.0, 10.0, 20.0, 100.0, 100.0]);
        let lat: Vec<_> = s.iter().map(|m| m.latency_s()).collect();
        assert_eq!(lat, [0.002, 0.05, 0.01, 0.0, 0.01]);
        assert_eq!(s[4].seed_id(), 0x46494E);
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
    fn booster_toml_has_cluster_rcs_fins() {
        let c = VehicleConfig::load(Path::new(PATH)).unwrap();
        let m = c.engine_mounts();
        assert_eq!(m.len(), 9);
        assert_eq!(c.cluster.as_ref().unwrap().count, 9);
        assert!(m[0].gimballed && m[0].pos_b == Vector3::zeros());
        assert!(m[1..].iter().all(|e| !e.gimballed));
        assert!((m[1].pos_b - Vector3::new(0.0, 1.25, 0.0)).norm() < 1e-12);
        assert!((m[5].pos_b - Vector3::new(0.0, -1.25, 0.0)).norm() < 1e-12);
        assert_eq!(m[5].pos_b.x, 0.0);
        let r = c.rcs_model().unwrap();
        assert_eq!(r.thrusters.len(), 8);
        assert_eq!((r.isp_s, r.gas_mass_kg), (70.0, 300.0));
        let g = c.grid_fins().unwrap();
        assert_eq!(g.azimuths.len(), 4);
        assert_eq!(
            (g.hinge_x_m, g.span_radius_m, g.area_m2, g.drag_area_m2),
            (38.5, 2.6, 1.5, 1.58)
        );
        assert_eq!(g.eff_mach, [0.0, 0.8, 1.0, 1.4, 2.0, 7.0]);
        assert_eq!(g.eff, [1.0, 1.0, 0.5, 0.5, 0.8, 0.6]);
        // [aero] is unchanged: 12 Mach nodes ending at Mach 5.
        assert_eq!(c.aero.mach.len(), 12);
        assert_eq!(*c.aero.mach.last().unwrap(), 5.0);
        c.aero().unwrap();
    }

    #[test]
    fn m2_sections_are_optional() {
        let mut t = booster_text().replace("\r\n", "\n");
        let a = t.find("[cluster]").unwrap();
        let b = t.find("[landing_gear]").unwrap();
        assert!(a < b, "the M2 sections sit before [landing_gear]");
        let start = t[..a].rfind("\n\n").unwrap() + 1;
        let end = t[..b].rfind("\n\n").unwrap() + 1;
        t.replace_range(start..end, "");
        let c: VehicleConfig = t.parse().unwrap();
        assert!(c.cluster.is_none() && c.rcs.is_none() && c.grid_fins.is_none());
        assert_eq!(c.engine_mounts().len(), 1);
        assert!(c.engine_mounts()[0].gimballed);
        assert!(c.rcs_model().is_none() && c.grid_fins().is_none());
        // Without grid fins there is no fin sensor.
        let names: Vec<String> = c
            .sensor_models()
            .iter()
            .map(|m| m.name().to_string())
            .collect();
        assert_eq!(names, ["imu", "gnss", "radar", "gear"]);
    }

    #[test]
    fn validate_rejects_bad_sections() {
        let t = booster_text().replace("\r\n", "\n");
        let cases = [
            ("count = 9", "count = 0", "cluster.count"),
            ("count = 9", "count = 17", "cluster.count"),
            ("count = 9", "count = 8", "cluster.outer_azimuths_deg"),
            (
                "outer_radius_m = 1.25",
                "outer_radius_m = 0.0",
                "cluster.outer_radius_m",
            ),
            ("isp_s = 70.0", "isp_s = 0.0", "rcs.isp_s"),
            (
                "gas_mass_kg = 300.0",
                "gas_mass_kg = nan",
                "rcs.gas_mass_kg",
            ),
            (
                "dir = [0.0, -1.0, 0.0]",
                "dir = [0.0, -1.1, 0.0]",
                "rcs.thrusters.dir",
            ),
            (
                "thrust_n = 2000.0",
                "thrust_n = 0.0",
                "rcs.thrusters.thrust_n",
            ),
            (
                "pos_m = [39.0, 1.83, 0.0]",
                "pos_m = [inf, 1.83, 0.0]",
                "rcs.thrusters.pos_m",
            ),
            (
                "azimuths_deg = [0.0, 90.0, 180.0, 270.0]",
                "azimuths_deg = [45.0, 135.0, 225.0, 315.0]",
                "grid_fins.azimuths_deg",
            ),
            (
                "azimuths_deg = [0.0, 90.0, 180.0, 270.0]",
                "azimuths_deg = [0.0, 90.0, 180.0]",
                "grid_fins.azimuths_deg",
            ),
            ("hinge_x_m = 38.5", "hinge_x_m = nan", "grid_fins.hinge_x_m"),
            (
                "span_radius_m = 2.6",
                "span_radius_m = -2.6",
                "grid_fins.span_radius_m",
            ),
            ("area_m2 = 1.5", "area_m2 = 0.0", "grid_fins.area_m2"),
            (
                "cn_delta_per_rad = 2.5",
                "cn_delta_per_rad = 0.0",
                "grid_fins.cn_delta_per_rad",
            ),
            (
                "max_deflection_deg = 20.0",
                "max_deflection_deg = 0.0",
                "grid_fins.max_deflection_deg",
            ),
            (
                "max_rate_deg_s = 35.0",
                "max_rate_deg_s = -35.0",
                "grid_fins.max_rate_deg_s",
            ),
            ("tau_s = 0.05", "tau_s = inf", "grid_fins.tau_s"),
            ("deploy_s = 1.0", "deploy_s = 0.0", "grid_fins.deploy_s"),
            (
                "drag_area_m2 = 1.58",
                "drag_area_m2 = 0.0",
                "grid_fins.drag_area_m2",
            ),
            (
                "eff_mach = [0.0, 0.8, 1.0, 1.4, 2.0, 7.0]",
                "eff_mach = [0.0, 0.8, 0.8, 1.4, 2.0, 7.0]",
                "grid_fins.eff_mach",
            ),
            (
                "eff = [1.0, 1.0, 0.5, 0.5, 0.8, 0.6]",
                "eff = [1.0, 1.0, 0.5, 0.5, 0.8]",
                "grid_fins.eff",
            ),
            (
                "eff = [1.0, 1.0, 0.5, 0.5, 0.8, 0.6]",
                "eff = [1.0, 1.0, 0.5, 0.5, 0.8, -0.6]",
                "grid_fins.eff",
            ),
        ];
        for (from, to, key) in cases {
            assert!(t.contains(from), "missing {from}");
            match t.replacen(from, to, 1).parse::<VehicleConfig>() {
                Err(ConfigError::Invalid(msg)) => assert!(msg.contains(key), "{to}: {msg}"),
                r => panic!("{to}: {r:?}"),
            }
        }
        // More than 8 thrusters: one mask bit each.
        let i = t.find("[[rcs.thrusters]]").unwrap();
        let j = t[i..].find("\n\n").map_or(t.len(), |j| i + j + 1);
        let block = t[i..j].to_string();
        let mut more = t.clone();
        more.insert_str(j, &block);
        assert_eq!(more.matches("[[rcs.thrusters]]").count(), 9);
        match more.parse::<VehicleConfig>() {
            Err(ConfigError::Invalid(msg)) => assert!(msg.contains("rcs.thrusters"), "{msg}"),
            r => panic!("9 thrusters: {r:?}"),
        }
        // Unknown keys are rejected in every new section.
        for (from, to) in [
            ("count = 9", "count = 9\nradius = 1.0"),
            ("isp_s = 70.0", "isp_s = 70.0\nlag_s = 0.0"),
            ("hinge_x_m = 38.5", "hinge_x_m = 38.5\nchord_m = 1.0"),
        ] {
            let r = t.replacen(from, to, 1).parse::<VehicleConfig>();
            assert!(matches!(r, Err(ConfigError::Parse(_))), "{to}: {r:?}");
        }
    }

    #[test]
    fn missing_file_is_io_error() {
        let e = VehicleConfig::load(Path::new("nonexistent.toml")).unwrap_err();
        assert!(matches!(e, ConfigError::Io(_)));
    }
}
