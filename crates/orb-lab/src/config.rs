//! Task configuration: TOML schema, validation and the shipped tasks.

use crate::error::LabError;
use orb_lab_gpu::{BatchConfig, Randomization, ResetEnvelope};
use serde::Deserialize;
use std::path::Path;

const LANDING_V0: &str = include_str!("../../../tasks/landing-v0.toml");
const LANDING_HARD_V0: &str = include_str!("../../../tasks/landing-hard-v0.toml");

/// Names of the tasks shipped with the crate.
const BUILTIN_NAMES: [&str; 2] = ["Landing-v0", "Landing-Hard-v0"];

/// A complete task description.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskConfig {
    pub task: TaskSection,
    pub sim: SimConfig,
    pub observations: ObsConfig,
    pub actions: ActionConfig,
    pub rewards: RewardConfig,
    pub terminations: TerminationConfig,
    pub events: EventsConfig,
    pub curriculum: CurriculumConfig,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSection {
    pub name: String,
    pub vehicle: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimConfig {
    pub physics_hz: u32,
    pub decimation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsMode {
    Sensors,
    State,
}

/// One observation term of the policy input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsTerm {
    Pos,
    Vel,
    Quat,
    Omega,
    SpecForce,
    Prop,
    Throttle,
    Gimbal,
    GearPos,
    FootAlt,
    Alt,
    Tilt,
    LegLoad,
    ContactCount,
    Time,
    TimeSinceContact,
    PrevAction,
}

impl ObsTerm {
    /// Number of floats the term contributes.
    pub fn width(self) -> usize {
        match self {
            ObsTerm::Pos | ObsTerm::Vel | ObsTerm::Omega | ObsTerm::SpecForce => 3,
            ObsTerm::Quat | ObsTerm::LegLoad | ObsTerm::PrevAction => 4,
            ObsTerm::Gimbal => 2,
            ObsTerm::Prop
            | ObsTerm::Throttle
            | ObsTerm::GearPos
            | ObsTerm::FootAlt
            | ObsTerm::Alt
            | ObsTerm::Tilt
            | ObsTerm::ContactCount
            | ObsTerm::Time
            | ObsTerm::TimeSinceContact => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsTermConfig {
    pub name: ObsTerm,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsConfig {
    pub mode: ObsMode,
    pub history: u32,
    pub latency_max_steps: u32,
    pub clip: f32,
    pub terms: Vec<ObsTermConfig>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionConfig {
    pub engine_cutoff: f32,
    pub gimbal_scale: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardConfig {
    pub gamma: f32,
    pub terms: Vec<RewardTermConfig>,
}

/// One weighted reward term.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "term", rename_all = "snake_case", deny_unknown_fields)]
pub enum RewardTermConfig {
    Progress {
        weight: f32,
        offset_scale_m: f32,
        vel_scale_mps: f32,
        a_ref_frac: f32,
        v_td_mps: f32,
        v_max_mps: f32,
    },
    Fuel {
        weight: f32,
    },
    Attitude {
        weight: f32,
    },
    AngRate {
        weight: f32,
    },
    ActionRate {
        weight: f32,
    },
    Invalid {
        weight: f32,
    },
    Touchdown {
        weight: f32,
        vz_mps: f32,
        vh_mps: f32,
        tilt_deg: f32,
        rate_deg_s: f32,
        offset_m: f32,
    },
    Landed {
        weight: f32,
        prop_bonus: f32,
        prop_ref_kg: f32,
    },
    Crash {
        weight: f32,
        speed_coeff: f32,
    },
    SettleTimeout {
        weight: f32,
    },
}

impl RewardTermConfig {
    pub fn weight(&self) -> f32 {
        match self {
            RewardTermConfig::Progress { weight, .. }
            | RewardTermConfig::Fuel { weight }
            | RewardTermConfig::Attitude { weight }
            | RewardTermConfig::AngRate { weight }
            | RewardTermConfig::ActionRate { weight }
            | RewardTermConfig::Invalid { weight }
            | RewardTermConfig::Touchdown { weight, .. }
            | RewardTermConfig::Landed { weight, .. }
            | RewardTermConfig::Crash { weight, .. }
            | RewardTermConfig::SettleTimeout { weight } => *weight,
        }
    }

    /// The snake_case tag of the term.
    pub fn name(&self) -> &'static str {
        match self {
            RewardTermConfig::Progress { .. } => "progress",
            RewardTermConfig::Fuel { .. } => "fuel",
            RewardTermConfig::Attitude { .. } => "attitude",
            RewardTermConfig::AngRate { .. } => "ang_rate",
            RewardTermConfig::ActionRate { .. } => "action_rate",
            RewardTermConfig::Invalid { .. } => "invalid",
            RewardTermConfig::Touchdown { .. } => "touchdown",
            RewardTermConfig::Landed { .. } => "landed",
            RewardTermConfig::Crash { .. } => "crash",
            RewardTermConfig::SettleTimeout { .. } => "settle_timeout",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminationConfig {
    pub episode_s: f64,
    pub oob_offset_m: f64,
    pub oob_alt_margin_m: f64,
    pub oob_climb_mps: f64,
    pub landed_max_tilt_deg: f64,
    pub landed_max_offset_m: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventsConfig {
    pub envelope: EnvelopeConfig,
    #[serde(default)]
    pub randomization: RandomizationConfig,
    #[serde(default)]
    pub faults: FaultsConfig,
}

/// Reset sampling ranges (the M1 way: see Decision 12 of the plan).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeConfig {
    pub alt_m: [f64; 2],
    pub descent_mps: [f64; 2],
    pub horiz_speed_max_mps: f64,
    pub offset_radius_m: f64,
    pub iip_error_radius_m: f64,
    pub tilt_max_deg: f64,
    pub tilt_jitter_deg: f64,
    pub omega_max_deg_s: f64,
    pub prop_kg: [f64; 2],
    pub gear_pos: f64,
}

impl EnvelopeConfig {
    /// The shared fields as a `ResetEnvelope`; `iip_error_radius_m` and
    /// `tilt_jitter_deg` are dropped (orb-lab samples from `EnvelopeConfig`).
    pub fn to_envelope(&self) -> ResetEnvelope {
        ResetEnvelope {
            alt_m: self.alt_m,
            descent_mps: self.descent_mps,
            horiz_speed_max_mps: self.horiz_speed_max_mps,
            offset_radius_m: self.offset_radius_m,
            tilt_max_deg: self.tilt_max_deg,
            omega_max_deg_s: self.omega_max_deg_s,
            prop_kg: self.prop_kg,
            gear_pos: self.gear_pos,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RandomizationConfig {
    pub dry_mass_frac: f64,
    pub dry_cg_x_m: f64,
    pub inertia_frac: f64,
    pub thrust_frac: f64,
    pub isp_frac: f64,
    pub aero_frac: f64,
    pub wind_max_mps: f64,
    pub throttle_tau_frac: f64,
    pub ignition_delay_frac: f64,
    pub cmd_delay_max_s: f64,
    pub noise_scale: [f64; 2],
}

impl Default for RandomizationConfig {
    fn default() -> Self {
        RandomizationConfig {
            dry_mass_frac: 0.0,
            dry_cg_x_m: 0.0,
            inertia_frac: 0.0,
            thrust_frac: 0.0,
            isp_frac: 0.0,
            aero_frac: 0.0,
            wind_max_mps: 0.0,
            throttle_tau_frac: 0.0,
            ignition_delay_frac: 0.0,
            cmd_delay_max_s: 0.0,
            noise_scale: [1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FaultsConfig {
    pub fraction: f64,
    pub thrust_loss_weight: f64,
    pub thrust_loss_factor: [f64; 2],
    pub thrust_loss_onset_s: [f64; 2],
    pub sensor_noise_weight: f64,
    pub sensor_noise_factor: [f64; 2],
    pub gear_lock_weight: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurriculumConfig {
    pub enabled: bool,
    pub start_level: f64,
    pub step: f64,
    pub success_threshold: f64,
    pub window: u32,
    pub easy: EnvelopeConfig,
}

fn bad(key: &str, why: &str) -> LabError {
    LabError::Config(format!("invalid \"{key}\": {why}"))
}

fn check(key: &str, ok: bool, why: &str) -> Result<(), LabError> {
    if ok { Ok(()) } else { Err(bad(key, why)) }
}

fn pos32(key: &str, v: f32) -> Result<(), LabError> {
    check(key, v.is_finite() && v > 0.0, "must be finite and > 0")
}

fn pos64(key: &str, v: f64) -> Result<(), LabError> {
    check(key, v.is_finite() && v > 0.0, "must be finite and > 0")
}

fn nonneg64(key: &str, v: f64) -> Result<(), LabError> {
    check(key, v.is_finite() && v >= 0.0, "must be finite and >= 0")
}

fn ordered(key: &str, r: [f64; 2], min: f64, max: f64) -> Result<(), LabError> {
    check(
        key,
        r[0].is_finite() && r[1].is_finite() && r[0] >= min && r[0] <= r[1] && r[1] <= max,
        &format!("must be finite, ordered [min, max] with {min} <= min and max <= {max}"),
    )
}

fn frac(key: &str, v: f64) -> Result<(), LabError> {
    check(
        key,
        v.is_finite() && (0.0..1.0).contains(&v),
        "must be in [0, 1)",
    )
}

impl EnvelopeConfig {
    fn validate(&self, p: &str) -> Result<(), LabError> {
        let k = |n: &str| format!("{p}.{n}");
        ordered(&k("alt_m"), self.alt_m, 0.0, f64::MAX)?;
        ordered(&k("descent_mps"), self.descent_mps, 0.0, f64::MAX)?;
        ordered(&k("prop_kg"), self.prop_kg, 0.0, f64::MAX)?;
        nonneg64(&k("horiz_speed_max_mps"), self.horiz_speed_max_mps)?;
        nonneg64(&k("offset_radius_m"), self.offset_radius_m)?;
        nonneg64(&k("iip_error_radius_m"), self.iip_error_radius_m)?;
        nonneg64(&k("tilt_max_deg"), self.tilt_max_deg)?;
        nonneg64(&k("tilt_jitter_deg"), self.tilt_jitter_deg)?;
        nonneg64(&k("omega_max_deg_s"), self.omega_max_deg_s)?;
        check(
            &k("gear_pos"),
            self.gear_pos.is_finite() && (0.0..=1.0).contains(&self.gear_pos),
            "must be in [0, 1]",
        )
    }
}

impl RewardTermConfig {
    fn validate(&self, i: usize) -> Result<(), LabError> {
        let k = |n: &str| format!("rewards.terms[{i}].{n}");
        let w = self.weight();
        check(&k("weight"), w.is_finite(), "must be finite")?;
        match self {
            RewardTermConfig::Progress {
                offset_scale_m,
                vel_scale_mps,
                a_ref_frac,
                v_td_mps,
                v_max_mps,
                ..
            } => {
                check(
                    &k("a_ref_frac"),
                    a_ref_frac.is_finite() && *a_ref_frac > 0.0 && *a_ref_frac <= 1.0,
                    "must be in (0, 1]",
                )?;
                pos32(&k("offset_scale_m"), *offset_scale_m)?;
                pos32(&k("vel_scale_mps"), *vel_scale_mps)?;
                pos32(&k("v_td_mps"), *v_td_mps)?;
                pos32(&k("v_max_mps"), *v_max_mps)
            }
            RewardTermConfig::Touchdown {
                vz_mps,
                vh_mps,
                tilt_deg,
                rate_deg_s,
                offset_m,
                ..
            } => {
                pos32(&k("vz_mps"), *vz_mps)?;
                pos32(&k("vh_mps"), *vh_mps)?;
                pos32(&k("tilt_deg"), *tilt_deg)?;
                pos32(&k("rate_deg_s"), *rate_deg_s)?;
                pos32(&k("offset_m"), *offset_m)
            }
            RewardTermConfig::Landed {
                prop_bonus,
                prop_ref_kg,
                ..
            } => {
                pos32(&k("prop_bonus"), *prop_bonus)?;
                pos32(&k("prop_ref_kg"), *prop_ref_kg)
            }
            RewardTermConfig::Crash { speed_coeff, .. } => pos32(&k("speed_coeff"), *speed_coeff),
            _ => Ok(()),
        }
    }
}

impl TaskConfig {
    /// Parses and validates a task from TOML text.
    pub fn from_toml_str(text: &str) -> Result<TaskConfig, LabError> {
        let cfg: TaskConfig = toml::from_str(text).map_err(|e| LabError::Config(e.to_string()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reads, parses and validates a task file.
    pub fn load(path: &Path) -> Result<TaskConfig, LabError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| LabError::Io(format!("{}: {e}", path.display())))?;
        Self::from_toml_str(&text)
    }

    /// One of the shipped tasks, by name.
    pub fn builtin(name: &str) -> Result<TaskConfig, LabError> {
        let text = match name {
            "Landing-v0" => LANDING_V0,
            "Landing-Hard-v0" => LANDING_HARD_V0,
            _ => {
                return Err(LabError::Config(format!(
                    "unknown task \"{name}\" (available: {})",
                    BUILTIN_NAMES.join(", ")
                )));
            }
        };
        Self::from_toml_str(text)
    }

    pub fn builtin_names() -> &'static [&'static str] {
        &BUILTIN_NAMES
    }

    /// Checks every value; errors name the dotted key.
    pub fn validate(&self) -> Result<(), LabError> {
        check(
            "task.vehicle",
            self.task.vehicle == "booster",
            "only \"booster\" is supported",
        )?;
        check("sim.physics_hz", self.sim.physics_hz >= 1, "must be >= 1")?;
        check("sim.decimation", self.sim.decimation >= 1, "must be >= 1")?;

        let o = &self.observations;
        check("observations.history", o.history >= 1, "must be >= 1")?;
        pos32("observations.clip", o.clip)?;
        check(
            "observations.terms",
            !o.terms.is_empty(),
            "needs at least one term",
        )?;
        for (i, t) in o.terms.iter().enumerate() {
            check(
                &format!("observations.terms[{i}].scale"),
                t.scale.is_finite() && t.scale != 0.0,
                "must be finite and non-zero",
            )?;
        }

        let a = &self.actions;
        check(
            "actions.engine_cutoff",
            a.engine_cutoff.is_finite() && (0.0..1.0).contains(&a.engine_cutoff),
            "must be in [0, 1)",
        )?;
        check(
            "actions.gimbal_scale",
            a.gimbal_scale.is_finite() && a.gimbal_scale > 0.0 && a.gimbal_scale <= 1.0,
            "must be in (0, 1]",
        )?;

        let r = &self.rewards;
        check(
            "rewards.gamma",
            r.gamma.is_finite() && r.gamma > 0.0 && r.gamma <= 1.0,
            "must be in (0, 1]",
        )?;
        for (i, t) in r.terms.iter().enumerate() {
            t.validate(i)?;
        }

        let t = &self.terminations;
        pos64("terminations.episode_s", t.episode_s)?;
        let ticks = t.episode_s * f64::from(self.sim.physics_hz);
        check(
            "terminations.episode_s",
            (ticks - ticks.round()).abs() <= 1e-6
                && ticks.round() >= 1.0
                && ticks.round() < f64::from(u32::MAX),
            "must be a whole number of physics ticks, between 1 and u32::MAX - 1",
        )?;
        pos64("terminations.oob_offset_m", t.oob_offset_m)?;
        pos64("terminations.oob_alt_margin_m", t.oob_alt_margin_m)?;
        pos64("terminations.oob_climb_mps", t.oob_climb_mps)?;
        pos64("terminations.landed_max_tilt_deg", t.landed_max_tilt_deg)?;
        pos64("terminations.landed_max_offset_m", t.landed_max_offset_m)?;

        self.events.envelope.validate("events.envelope")?;
        let z = &self.events.randomization;
        for (n, v) in [
            ("dry_mass_frac", z.dry_mass_frac),
            ("inertia_frac", z.inertia_frac),
            ("thrust_frac", z.thrust_frac),
            ("isp_frac", z.isp_frac),
            ("aero_frac", z.aero_frac),
            ("throttle_tau_frac", z.throttle_tau_frac),
            ("ignition_delay_frac", z.ignition_delay_frac),
        ] {
            frac(&format!("events.randomization.{n}"), v)?;
        }
        for (n, v) in [
            ("dry_cg_x_m", z.dry_cg_x_m),
            ("wind_max_mps", z.wind_max_mps),
            ("cmd_delay_max_s", z.cmd_delay_max_s),
        ] {
            nonneg64(&format!("events.randomization.{n}"), v)?;
        }
        ordered(
            "events.randomization.noise_scale",
            z.noise_scale,
            0.0,
            f64::MAX,
        )?;

        let f = &self.events.faults;
        check(
            "events.faults.fraction",
            f.fraction.is_finite() && (0.0..=1.0).contains(&f.fraction),
            "must be in [0, 1]",
        )?;
        nonneg64("events.faults.thrust_loss_weight", f.thrust_loss_weight)?;
        nonneg64("events.faults.sensor_noise_weight", f.sensor_noise_weight)?;
        nonneg64("events.faults.gear_lock_weight", f.gear_lock_weight)?;
        if f.fraction > 0.0 {
            let sum = f.thrust_loss_weight + f.sensor_noise_weight + f.gear_lock_weight;
            check(
                "events.faults",
                sum > 0.0,
                "fraction > 0 needs at least one positive fault weight",
            )?;
            ordered(
                "events.faults.thrust_loss_factor",
                f.thrust_loss_factor,
                f64::MIN_POSITIVE,
                1.0,
            )?;
            ordered(
                "events.faults.thrust_loss_onset_s",
                f.thrust_loss_onset_s,
                0.0,
                f64::MAX,
            )?;
            ordered(
                "events.faults.sensor_noise_factor",
                f.sensor_noise_factor,
                1.0,
                f64::MAX,
            )?;
        }

        let c = &self.curriculum;
        check(
            "curriculum.start_level",
            c.start_level.is_finite() && (0.0..=1.0).contains(&c.start_level),
            "must be in [0, 1]",
        )?;
        check(
            "curriculum.step",
            c.step.is_finite() && c.step > 0.0 && c.step <= 1.0,
            "must be in (0, 1]",
        )?;
        check(
            "curriculum.success_threshold",
            c.success_threshold.is_finite()
                && c.success_threshold > 0.0
                && c.success_threshold <= 1.0,
            "must be in (0, 1]",
        )?;
        check("curriculum.window", c.window >= 1, "must be >= 1")?;
        c.easy.validate("curriculum.easy")
    }

    /// `booster_default()` with the task's physics rate and zero randomization.
    pub fn batch_config(&self) -> Result<BatchConfig, LabError> {
        let mut b = BatchConfig::booster_default()?;
        b.physics_hz = self.sim.physics_hz;
        b.randomization = Randomization::default();
        Ok(b)
    }

    /// Seconds per policy step.
    pub fn policy_dt(&self) -> f64 {
        f64::from(self.sim.decimation) / f64::from(self.sim.physics_hz)
    }

    /// Episode length in physics ticks (exact after `validate`).
    pub fn episode_ticks(&self) -> u64 {
        (self.terminations.episode_s * f64::from(self.sim.physics_hz)).round() as u64
    }

    /// Episode length in policy steps, rounded up.
    pub fn max_episode_steps(&self) -> u32 {
        self.episode_ticks()
            .div_ceil(u64::from(self.sim.decimation)) as u32
    }
}
