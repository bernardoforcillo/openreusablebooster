//! Simulation scenario read from TOML. Angles in the file are in degrees.

use serde::{Deserialize, Serialize};
use sim_models::faults::FaultSpec;
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum ScenarioError {
    Io(std::io::Error),
    Parse(toml::de::Error),
    Invalid(String),
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "read error: {e}"),
            Self::Parse(e) => write!(f, "TOML error: {e}"),
            Self::Invalid(s) => write!(f, "invalid scenario: {s}"),
        }
    }
}

impl std::error::Error for ScenarioError {}

/// Initial conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialConfig {
    /// Geometric altitude above the sphere of radius RE, m. Must be > 0.
    pub alt_m: f64,
    /// Ground-relative velocity in the pad-local ENU frame, m/s.
    pub vel_enu_mps: [f64; 3],
    /// Tilt of the body +x axis (nose) from the local vertical, degrees.
    pub tilt_deg: f64,
    /// Direction the nose is tilted towards, degrees from north towards east.
    pub tilt_azimuth_deg: f64,
    pub prop_mass_kg: f64,
    /// Inertial angular velocity in body axes, rad/s.
    pub omega_b: [f64; 3],
    /// Initial position displaced by (E, N) metres from the pad, on the sphere at
    /// the same altitude.
    #[serde(default)]
    pub offset_en_m: [f64; 2],
    /// Initial gear position in [0, 1] (0 = stowed, default); 1 starts locked.
    #[serde(default)]
    pub gear_pos: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvConfig {
    /// `false` = vacuum: no aerodynamic force, ambient pressure 0.
    pub atmosphere: bool,
    /// Constant wind in the local ENU frame, m/s.
    pub wind_enu_mps: [f64; 3],
}

/// Loop rates, integer Hz. `fsw_hz`, `telemetry_hz` and the sensor rates
/// must divide `physics_hz`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RatesConfig {
    pub physics_hz: u32,
    pub fsw_hz: u32,
    pub telemetry_hz: u32,
}

impl Default for RatesConfig {
    fn default() -> Self {
        Self {
            physics_hz: 1000,
            fsw_hz: 100,
            telemetry_hz: 100,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    pub seed: u64,
    pub duration_s: f64,
    pub pad_lat_deg: f64,
    pub pad_lon_deg: f64,
    pub initial: InitialConfig,
    pub env: EnvConfig,
    #[serde(default)]
    pub rates: RatesConfig,
    /// Injected faults (at most one per target).
    #[serde(default)]
    pub faults: Vec<FaultSpec>,
}

impl Scenario {
    pub fn load(path: &Path) -> Result<Scenario, ScenarioError> {
        let text = std::fs::read_to_string(path).map_err(ScenarioError::Io)?;
        text.parse()
    }

    /// Checks finite values, ranges and divisibility of the `[rates]`
    /// rates (the sensor rates are checked by `Simulation::new`).
    pub fn validate(&self) -> Result<(), ScenarioError> {
        fn bad(name: &str, why: &str) -> Result<(), ScenarioError> {
            Err(ScenarioError::Invalid(format!("{name}: {why}")))
        }
        fn finite(name: &str, v: f64) -> Result<(), ScenarioError> {
            if v.is_finite() {
                Ok(())
            } else {
                bad(name, "must be finite")
            }
        }
        if !(self.duration_s.is_finite() && self.duration_s > 0.0) {
            return bad("duration_s", "must be finite and > 0");
        }
        if !(self.pad_lat_deg.is_finite() && self.pad_lat_deg.abs() <= 90.0) {
            return bad("pad_lat_deg", "must be in [-90, 90]");
        }
        finite("pad_lon_deg", self.pad_lon_deg)?;
        let i = &self.initial;
        // Rule: the run always starts above the ground. Ground contact is
        // detected as a crossing from altitude > 0 to <= 0, so a start at
        // altitude <= 0 would never produce it and the vehicle would fly through
        // the ground.
        if !(i.alt_m.is_finite() && i.alt_m > 0.0) {
            return bad("initial.alt_m", "must be finite and > 0 (above the ground)");
        }
        for v in i.vel_enu_mps.iter().chain(&i.omega_b) {
            finite("initial.vel_enu_mps/omega_b", *v)?;
        }
        finite("initial.tilt_deg", i.tilt_deg)?;
        finite("initial.tilt_azimuth_deg", i.tilt_azimuth_deg)?;
        if !(i.prop_mass_kg.is_finite() && i.prop_mass_kg >= 0.0) {
            return bad("initial.prop_mass_kg", "must be finite and >= 0");
        }
        for v in i.offset_en_m {
            finite("initial.offset_en_m", v)?;
        }
        if !(0.0..=1.0).contains(&i.gear_pos) {
            return bad("initial.gear_pos", "must be in [0, 1]");
        }
        self.validate_faults()?;
        for v in self.env.wind_enu_mps {
            finite("env.wind_enu_mps", v)?;
        }
        let r = &self.rates;
        if r.physics_hz == 0 || r.physics_hz > 1_000_000_000 {
            return bad("rates.physics_hz", "must be in [1, 1e9]");
        }
        for (name, hz) in [
            ("rates.fsw_hz", r.fsw_hz),
            ("rates.telemetry_hz", r.telemetry_hz),
        ] {
            if hz == 0 || !r.physics_hz.is_multiple_of(hz) {
                return bad(name, "must be > 0 and divide physics_hz");
            }
        }
        if self.duration_s * f64::from(r.physics_hz) > 1.0e12 {
            return bad("duration_s", "too many ticks");
        }
        Ok(())
    }
}

impl Scenario {
    fn validate_faults(&self) -> Result<(), ScenarioError> {
        let bad = |what: String| Err(ScenarioError::Invalid(what));
        let mut targets: Vec<&'static str> = Vec::new();
        for f in &self.faults {
            let onset = f.onset_s();
            if !(onset.is_finite() && (0.0..=self.duration_s).contains(&onset)) {
                return bad(format!(
                    "faults.onset_s: must be finite and in [0, duration_s], found {onset}"
                ));
            }
            let target = match f {
                FaultSpec::SensorStuck { sensor, .. } => sensor.name(),
                FaultSpec::SensorNoise { sensor, factor, .. } => {
                    if !(factor.is_finite() && *factor >= 1.0) {
                        return bad(format!(
                            "faults.factor (sensor_noise): must be finite and >= 1, found {factor}"
                        ));
                    }
                    sensor.name()
                }
                FaultSpec::ThrustLoss { factor, .. } => {
                    if !(factor.is_finite() && *factor > 0.0 && *factor <= 1.0) {
                        return bad(format!(
                            "faults.factor (thrust_loss): must be in (0, 1], found {factor}"
                        ));
                    }
                    "thrust"
                }
            };
            if targets.contains(&target) {
                return bad(format!("faults: more than one fault on target {target}"));
            }
            targets.push(target);
        }
        Ok(())
    }
}

impl std::str::FromStr for Scenario {
    type Err = ScenarioError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let sc: Scenario = toml::from_str(s).map_err(ScenarioError::Parse)?;
        sc.validate()?;
        Ok(sc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_models::faults::SensorId;

    const DROP: &str = include_str!("../../../scenarios/drop_5km.toml");

    #[test]
    fn scenario_toml_roundtrip() {
        let mut s: Scenario = DROP.parse().unwrap();
        s.initial.offset_en_m = [12.5, -300.0];
        s.initial.gear_pos = 0.25;
        s.faults = vec![
            FaultSpec::SensorStuck {
                sensor: SensorId::Gnss,
                onset_s: 2.0,
            },
            FaultSpec::SensorNoise {
                sensor: SensorId::Imu,
                onset_s: 3.5,
                factor: 12.0,
            },
            FaultSpec::ThrustLoss {
                onset_s: 4.0,
                factor: 0.6,
            },
        ];
        let text = toml::to_string(&s).unwrap();
        let back: Scenario = text.parse().unwrap();
        assert_eq!(back, s);
    }

    #[test]
    fn fault_validation_rejects_bad_values() {
        let cases: [(&str, &str); 6] = [
            (
                "kind = \"sensor_stuck\"\nsensor = \"imu\"\nonset_s = -1.0",
                "onset_s",
            ),
            (
                "kind = \"thrust_loss\"\nonset_s = 1.0\nfactor = 1.5",
                "factor",
            ),
            (
                "kind = \"sensor_noise\"\nsensor = \"imu\"\nonset_s = 1.0\nfactor = 0.5",
                "factor",
            ),
            (
                "kind = \"sensor_stuck\"\nsensor = \"imu\"\nonset_s = 1.0\n\n[[faults]]\nkind = \"sensor_noise\"\nsensor = \"imu\"\nonset_s = 2.0\nfactor = 3.0",
                "imu",
            ),
            ("kind = \"melt\"\nonset_s = 1.0", "unknown variant"),
            (
                "kind = \"thrust_loss\"\nonset_s = 1.0\nfactr = 0.5",
                "unknown field",
            ),
        ];
        for (frag, expect) in cases {
            let text = format!("{DROP}\n[[faults]]\n{frag}\n");
            let err = text.parse::<Scenario>().expect_err(frag).to_string();
            assert!(err.contains(expect), "{expect:?} not in {err:?}");
        }
        // onset beyond the duration and non-finite offset.
        let late =
            format!("{DROP}\n[[faults]]\nkind = \"thrust_loss\"\nonset_s = 500.0\nfactor = 0.5\n");
        assert!(late.parse::<Scenario>().is_err());
        let mut s: Scenario = DROP.parse().unwrap();
        s.initial.offset_en_m = [f64::NAN, 0.0];
        assert!(s.validate().is_err());
    }

    #[test]
    fn gear_pos_must_be_in_0_1() {
        let mut s: Scenario = DROP.parse().unwrap();
        for ok in [0.0, 0.5, 1.0] {
            s.initial.gear_pos = ok;
            assert!(s.validate().is_ok(), "{ok}");
        }
        for bad in [-1e-9, 1.0 + 1e-9, f64::NAN, f64::INFINITY] {
            s.initial.gear_pos = bad;
            let err = s.validate().expect_err("accepted").to_string();
            assert!(err.contains("gear_pos"), "{err}");
        }
    }

    #[test]
    fn old_scenarios_still_parse() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenarios");
        let mut n = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            // Campaign files (`*_campaign.toml`) live next to the scenarios
            // but are not scenarios.
            let campaign = p
                .file_stem()
                .is_some_and(|s| s.to_string_lossy().ends_with("_campaign"));
            if p.extension().is_some_and(|x| x == "toml") && !campaign {
                let s = Scenario::load(&p).unwrap();
                assert_eq!(s.initial.offset_en_m, [0.0, 0.0]);
                assert_eq!(s.initial.gear_pos, 0.0);
                assert!(s.faults.is_empty());
                n += 1;
            }
        }
        assert!(n >= 2);
    }
}
