//! Campaign configuration (`scenarios/m1_campaign.toml`) and per-run seeds.

use crate::outcome::Tolerances;
use fsw::config::LateralLaw;
use serde::Deserialize;
use sim_core::scenario::Scenario;
use std::path::{Path, PathBuf};

/// Seed ID of the dispersion draws (`run_seed ^ DISPERSION_SEED_ID`).
pub const DISPERSION_SEED_ID: u64 = 0x4449_5350_0000_0006;

/// SplitMix64 finalizer: one output of the generator whose state is `x`.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of run `i` of a campaign.
pub fn run_seed(campaign_seed: u64, i: u64) -> u64 {
    splitmix64(campaign_seed.wrapping_add(i))
}

/// Lateral guidance law of the campaign (`fsw` stays without serde).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LateralCfg {
    Cascade,
    ZemZev,
}

impl From<LateralCfg> for LateralLaw {
    fn from(l: LateralCfg) -> LateralLaw {
        match l {
            LateralCfg::Cascade => LateralLaw::Cascade,
            LateralCfg::ZemZev => LateralLaw::ZemZev,
        }
    }
}

/// Initial-state envelope (Decision 7). Ranges are `[min, max]`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    /// Initial altitude, m.
    pub alt_m: [f64; 2],
    /// Vertical descent speed, m/s.
    pub descent_mps: [f64; 2],
    /// Radius of the disk of initial (E, N) offsets from the pad, m.
    pub offset_radius_m: f64,
    /// Radius of the disk of ballistic impact points around the pad, m.
    pub iip_error_radius_m: f64,
    /// Maximum total tilt, degrees.
    pub tilt_max_deg: f64,
    /// Radius of the disk of attitude disturbances around -v, degrees.
    pub tilt_jitter_deg: f64,
    /// Transverse angular rate bound, uniform in `[-max, max]`, deg/s.
    pub omega_max_deg_s: f64,
    /// Propellant base, kg ...
    pub prop_base_kg: f64,
    /// ... plus this fraction of the dry mass.
    pub prop_margin_frac: [f64; 2],
}

/// Injected faults (Decision 9).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaultsCfg {
    /// Earliest onset, s.
    pub onset_min_s: f64,
    /// Latest onset after the predicted ignition, s.
    pub onset_after_ignition_s: f64,
    /// Radar faults start below this altitude, m.
    pub radar_onset_below_m: f64,
    pub thrust_factor: [f64; 2],
    pub imu_noise_factor: [f64; 2],
    pub gnss_noise_factor: [f64; 2],
    pub radar_noise_factor: [f64; 2],
}

/// M1 targets, percentages (Decision 10).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Targets {
    pub min_landing_pct: f64,
    pub min_detection_pct: f64,
    pub max_false_abort_pct: f64,
}

/// A Monte Carlo campaign.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignConfig {
    /// Campaign kind: absent or `"m1"` (see [`crate::campaign::campaign_kind`]).
    #[serde(default)]
    pub kind: Option<String>,
    pub name: String,
    /// Base scenario, relative to the folder of the campaign file.
    pub base_scenario: PathBuf,
    pub runs: u64,
    pub seed: u64,
    /// Probability that a run has a fault.
    pub fault_fraction: f64,
    pub lateral: LateralCfg,
    pub envelope: Envelope,
    pub faults: FaultsCfg,
    pub success: Tolerances,
    pub targets: Targets,
}

impl CampaignConfig {
    /// Checks finite values and ordered ranges.
    pub fn validate(&self) -> Result<(), String> {
        fn range(name: &str, r: [f64; 2], min: f64, max: f64) -> Result<(), String> {
            if r.iter().all(|v| v.is_finite()) && min <= r[0] && r[0] <= r[1] && r[1] <= max {
                Ok(())
            } else {
                Err(format!(
                    "{name}: expected min <= max within [{min}, {max}], found {r:?}"
                ))
            }
        }
        fn non_neg(name: &str, v: f64) -> Result<(), String> {
            range(name, [v, v], 0.0, f64::MAX)
        }
        if self.runs == 0 {
            return Err("runs: must be > 0".into());
        }
        if self.kind.as_deref().is_some_and(|k| k != "m1") {
            return Err(format!("kind: expected \"m1\", found {:?}", self.kind));
        }
        range("fault_fraction", [self.fault_fraction; 2], 0.0, 1.0)?;
        let e = &self.envelope;
        range("envelope.alt_m", e.alt_m, f64::MIN_POSITIVE, f64::MAX)?;
        range("envelope.descent_mps", e.descent_mps, 0.0, f64::MAX)?;
        non_neg("envelope.offset_radius_m", e.offset_radius_m)?;
        non_neg("envelope.iip_error_radius_m", e.iip_error_radius_m)?;
        range("envelope.tilt_max_deg", [e.tilt_max_deg; 2], 0.0, 180.0)?;
        non_neg("envelope.tilt_jitter_deg", e.tilt_jitter_deg)?;
        non_neg("envelope.omega_max_deg_s", e.omega_max_deg_s)?;
        non_neg("envelope.prop_base_kg", e.prop_base_kg)?;
        range(
            "envelope.prop_margin_frac",
            e.prop_margin_frac,
            0.0,
            f64::MAX,
        )?;
        let f = &self.faults;
        non_neg("faults.onset_min_s", f.onset_min_s)?;
        non_neg("faults.onset_after_ignition_s", f.onset_after_ignition_s)?;
        non_neg("faults.radar_onset_below_m", f.radar_onset_below_m)?;
        range(
            "faults.thrust_factor",
            f.thrust_factor,
            f64::MIN_POSITIVE,
            1.0,
        )?;
        range("faults.imu_noise_factor", f.imu_noise_factor, 1.0, f64::MAX)?;
        range(
            "faults.gnss_noise_factor",
            f.gnss_noise_factor,
            1.0,
            f64::MAX,
        )?;
        range(
            "faults.radar_noise_factor",
            f.radar_noise_factor,
            1.0,
            f64::MAX,
        )?;
        Ok(())
    }
}

/// Reads a campaign and its base scenario, resolved against the folder of the
/// campaign file.
pub fn load(path: &Path) -> Result<(CampaignConfig, Scenario), String> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
    let cfg: CampaignConfig = toml::from_str(&text).map_err(|e| at(&e))?;
    cfg.validate().map_err(|e| at(&e))?;
    let base_path = path
        .parent()
        .unwrap_or(Path::new(""))
        .join(&cfg.base_scenario);
    let base = Scenario::load(&base_path).map_err(|e| format!("{}: {e}", base_path.display()))?;
    Ok((cfg, base))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outcome::Tolerances;
    use std::path::Path;

    fn m1_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/m1_campaign.toml")
    }

    #[test]
    fn splitmix64_known_values() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(1), 0x910A_2DEC_8902_5CC1);
        assert_eq!(run_seed(2026, 3), splitmix64(2029));
    }

    #[test]
    fn m1_config_tolerances_match_const() {
        let (cfg, base) = load(&m1_path()).unwrap();
        assert_eq!(cfg.success, Tolerances::M1);
        assert_eq!(cfg.lateral, LateralCfg::Cascade);
        assert_eq!((cfg.runs, cfg.seed, cfg.fault_fraction), (1000, 2026, 0.3));
        assert_eq!(cfg.envelope.prop_margin_frac, [0.05, 0.15]);
        assert_eq!(cfg.targets.min_landing_pct, 95.0);
        assert_eq!(base.name, "landing_nominal");

        let text = std::fs::read_to_string(m1_path()).unwrap();
        let zem: CampaignConfig =
            toml::from_str(&text.replace("\"cascade\"", "\"zem_zev\"")).unwrap();
        assert_eq!(zem.lateral, LateralCfg::ZemZev);
        assert_eq!(LateralLaw::from(zem.lateral), LateralLaw::ZemZev);
        assert_eq!(LateralLaw::from(LateralCfg::Cascade), LateralLaw::Cascade);
    }

    #[test]
    fn unknown_fields_are_rejected_in_every_table() {
        // Checkout with core.autocrlf=true: normalize line endings.
        let text = std::fs::read_to_string(m1_path())
            .unwrap()
            .replace("\r\n", "\n");
        for (anchor, extra) in [
            ("runs = 1000", "runz = 1\n"),
            ("[envelope]\n", "alt_mm = 1.0\n"),
            ("[faults]\n", "onset_max_s = 1.0\n"),
            ("[success]\n", "max_speed = 1.0\n"),
            ("[targets]\n", "min_pct = 1.0\n"),
        ] {
            assert!(text.contains(anchor), "{anchor:?}");
            let bad = text.replacen(anchor, &format!("{anchor}\n{extra}"), 1);
            let err = toml::from_str::<CampaignConfig>(&bad)
                .expect_err(extra)
                .to_string();
            assert!(err.contains("unknown field"), "{extra}: {err}");
        }
    }

    #[test]
    fn invalid_values_are_rejected() {
        let text = std::fs::read_to_string(m1_path()).unwrap();
        for (from, to) in [
            ("fault_fraction = 0.3", "fault_fraction = 1.5"),
            ("runs = 1000", "runs = 0"),
            ("alt_m = [3000.0, 6000.0]", "alt_m = [6000.0, 3000.0]"),
            ("thrust_factor = [0.5, 0.75]", "thrust_factor = [0.5, 1.5]"),
            (
                "imu_noise_factor = [10.0, 20.0]",
                "imu_noise_factor = [0.5, 20.0]",
            ),
        ] {
            let cfg: CampaignConfig = toml::from_str(&text.replacen(from, to, 1)).unwrap();
            assert!(cfg.validate().is_err(), "{to}");
        }
        let cfg: CampaignConfig = toml::from_str(&text).unwrap();
        assert!(cfg.validate().is_ok());
    }
}
