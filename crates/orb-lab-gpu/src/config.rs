//! Batch configuration types.

use crate::error::BatchError;
use sim_core::Scenario;
use sim_models::vehicle::VehicleConfig;
use std::path::Path;

fn bad(what: &str, why: &str) -> BatchError {
    BatchError::InvalidConfig(format!("{what}: {why}"))
}

fn finite(what: &str, name: &str, v: f64) -> Result<(), BatchError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(bad(what, &format!("{name} must be finite")))
    }
}

fn finite_all(what: &str, name: &str, v: &[f64]) -> Result<(), BatchError> {
    v.iter().try_for_each(|&x| finite(what, name, x))
}

fn check(what: &str, name: &str, v: f64, ok: bool, rule: &str) -> Result<(), BatchError> {
    finite(what, name, v)?;
    if ok {
        Ok(())
    } else {
        Err(bad(what, &format!("{name} must be {rule}")))
    }
}

/// 1-sigma measurement noise of the observation channels.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseSigmas {
    pub pos_m: f64,
    pub vel_mps: f64,
    pub att_rad: f64,
    pub gyro_rps: f64,
    pub accel_mps2: f64,
    pub alt_m: f64,
}

impl NoiseSigmas {
    pub const ZERO: NoiseSigmas = NoiseSigmas {
        pos_m: 0.0,
        vel_mps: 0.0,
        att_rad: 0.0,
        gyro_rps: 0.0,
        accel_mps2: 0.0,
        alt_m: 0.0,
    };
}

impl Default for NoiseSigmas {
    /// The booster.toml GNSS/IMU/radar values.
    fn default() -> Self {
        NoiseSigmas {
            pos_m: 2.0,
            vel_mps: 0.1,
            att_rad: 0.0,
            gyro_rps: 1e-4,
            accel_mps2: 0.01,
            alt_m: 0.5,
        }
    }
}

/// Per-env randomizable parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvParams {
    pub dry_mass_kg: f64,
    pub dry_cg_x_m: f64,
    pub inertia_scale: f64,
    pub thrust_vac_n: f64,
    pub isp_vac_s: f64,
    pub ca_scale: f64,
    pub cn_scale: f64,
    pub wind_enu_mps: [f64; 3],
    pub throttle_tau_s: f64,
    pub ignition_delay_s: f64,
    pub gimbal_tau_s: f64,
    pub thrust_loss_factor: f64,
    pub thrust_loss_onset_s: f64,
    pub cmd_delay_s: f64,
    pub noise: NoiseSigmas,
    /// The landing gear fails to lock on deployment (a fault injected per env).
    pub gear_lock_fails: bool,
}

impl EnvParams {
    pub fn nominal(v: &VehicleConfig) -> EnvParams {
        EnvParams {
            dry_mass_kg: v.mass.dry_mass,
            dry_cg_x_m: v.mass.dry_cg_x,
            inertia_scale: 1.0,
            thrust_vac_n: v.engine.thrust_vac,
            isp_vac_s: v.engine.isp_vac,
            ca_scale: 1.0,
            cn_scale: 1.0,
            wind_enu_mps: [0.0; 3],
            throttle_tau_s: v.engine.throttle_tau,
            ignition_delay_s: v.engine.ignition_delay,
            gimbal_tau_s: v.gimbal.tau,
            thrust_loss_factor: 1.0,
            thrust_loss_onset_s: 1.0e9,
            cmd_delay_s: 0.0,
            noise: NoiseSigmas::default(),
            gear_lock_fails: false,
        }
    }

    pub fn validate(&self) -> Result<(), BatchError> {
        const W: &str = "env params";
        let nn = |n: &str, v: f64| check(W, n, v, v >= 0.0, ">= 0");
        finite(W, "dry_cg_x_m", self.dry_cg_x_m)?;
        check(
            W,
            "dry_mass_kg",
            self.dry_mass_kg,
            self.dry_mass_kg > 0.0,
            "> 0",
        )?;
        check(
            W,
            "inertia_scale",
            self.inertia_scale,
            self.inertia_scale >= 0.5,
            ">= 0.5",
        )?;
        check(
            W,
            "thrust_vac_n",
            self.thrust_vac_n,
            self.thrust_vac_n > 0.0,
            "> 0",
        )?;
        check(W, "isp_vac_s", self.isp_vac_s, self.isp_vac_s > 0.0, "> 0")?;
        nn("ca_scale", self.ca_scale)?;
        nn("cn_scale", self.cn_scale)?;
        finite_all(W, "wind_enu_mps", &self.wind_enu_mps)?;
        nn("throttle_tau_s", self.throttle_tau_s)?;
        nn("ignition_delay_s", self.ignition_delay_s)?;
        nn("gimbal_tau_s", self.gimbal_tau_s)?;
        check(
            W,
            "thrust_loss_factor",
            self.thrust_loss_factor,
            self.thrust_loss_factor > 0.0 && self.thrust_loss_factor <= 1.0,
            "in (0, 1]",
        )?;
        nn("thrust_loss_onset_s", self.thrust_loss_onset_s)?;
        nn("cmd_delay_s", self.cmd_delay_s)?;
        let n = &self.noise;
        nn("noise.pos_m", n.pos_m)?;
        nn("noise.vel_mps", n.vel_mps)?;
        nn("noise.att_rad", n.att_rad)?;
        nn("noise.gyro_rps", n.gyro_rps)?;
        nn("noise.accel_mps2", n.accel_mps2)?;
        nn("noise.alt_m", n.alt_m)?;
        Ok(())
    }
}

/// Initial state of one env, in scenario terms.
#[derive(Debug, Clone, PartialEq)]
pub struct InitialCondition {
    pub alt_m: f64,
    pub offset_en_m: [f64; 2],
    pub vel_enu_mps: [f64; 3],
    pub tilt_deg: f64,
    pub tilt_azimuth_deg: f64,
    pub omega_b: [f64; 3],
    pub prop_mass_kg: f64,
    pub gear_pos: f64,
}

impl InitialCondition {
    pub fn from_scenario(s: &Scenario) -> InitialCondition {
        let i = &s.initial;
        InitialCondition {
            alt_m: i.alt_m,
            offset_en_m: i.offset_en_m,
            vel_enu_mps: i.vel_enu_mps,
            tilt_deg: i.tilt_deg,
            tilt_azimuth_deg: i.tilt_azimuth_deg,
            omega_b: i.omega_b,
            prop_mass_kg: i.prop_mass_kg,
            gear_pos: i.gear_pos,
        }
    }

    /// `base` with `initial` replaced by these values and the given wind.
    pub fn to_scenario(&self, base: &Scenario, wind_enu_mps: [f64; 3]) -> Scenario {
        let mut s = base.clone();
        s.initial.alt_m = self.alt_m;
        s.initial.offset_en_m = self.offset_en_m;
        s.initial.vel_enu_mps = self.vel_enu_mps;
        s.initial.tilt_deg = self.tilt_deg;
        s.initial.tilt_azimuth_deg = self.tilt_azimuth_deg;
        s.initial.omega_b = self.omega_b;
        s.initial.prop_mass_kg = self.prop_mass_kg;
        s.initial.gear_pos = self.gear_pos;
        s.env.wind_enu_mps = wind_enu_mps;
        s
    }

    pub fn validate(&self) -> Result<(), BatchError> {
        const W: &str = "initial condition";
        finite(W, "alt_m", self.alt_m)?;
        finite_all(W, "offset_en_m", &self.offset_en_m)?;
        finite_all(W, "vel_enu_mps", &self.vel_enu_mps)?;
        finite(W, "tilt_deg", self.tilt_deg)?;
        finite(W, "tilt_azimuth_deg", self.tilt_azimuth_deg)?;
        finite_all(W, "omega_b", &self.omega_b)?;
        check(
            W,
            "prop_mass_kg",
            self.prop_mass_kg,
            self.prop_mass_kg >= 0.0,
            ">= 0",
        )?;
        check(
            W,
            "gear_pos",
            self.gear_pos,
            (0.0..=1.0).contains(&self.gear_pos),
            "in [0, 1]",
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnvInit {
    pub ic: InitialCondition,
    pub params: EnvParams,
    pub seed: u64,
}

/// Default reset sampling ranges (the M1 campaign envelope).
#[derive(Debug, Clone, PartialEq)]
pub struct ResetEnvelope {
    pub alt_m: [f64; 2],
    pub descent_mps: [f64; 2],
    pub horiz_speed_max_mps: f64,
    pub offset_radius_m: f64,
    pub tilt_max_deg: f64,
    pub omega_max_deg_s: f64,
    pub prop_kg: [f64; 2],
    pub gear_pos: f64,
}

impl Default for ResetEnvelope {
    fn default() -> Self {
        ResetEnvelope {
            alt_m: [3000.0, 6000.0],
            descent_mps: [200.0, 350.0],
            horiz_speed_max_mps: 0.0,
            offset_radius_m: 500.0,
            tilt_max_deg: 10.0,
            omega_max_deg_s: 0.5,
            prop_kg: [2500.0 + 0.05 * 22200.0, 2500.0 + 0.15 * 22200.0],
            gear_pos: 0.0,
        }
    }
}

impl ResetEnvelope {
    fn validate(&self) -> Result<(), BatchError> {
        const W: &str = "envelope";
        let range = |n: &str, r: [f64; 2], lo: f64| {
            finite_all(W, n, &r)?;
            if r[0] < lo || r[0] > r[1] {
                return Err(bad(W, &format!("{n} must be ordered with min >= {lo}")));
            }
            Ok(())
        };
        range("alt_m", self.alt_m, 0.0)?;
        range("descent_mps", self.descent_mps, 0.0)?;
        range("prop_kg", self.prop_kg, 0.0)?;
        let nn = |n: &str, v: f64| check(W, n, v, v >= 0.0, ">= 0");
        nn("horiz_speed_max_mps", self.horiz_speed_max_mps)?;
        nn("offset_radius_m", self.offset_radius_m)?;
        nn("tilt_max_deg", self.tilt_max_deg)?;
        nn("omega_max_deg_s", self.omega_max_deg_s)?;
        check(
            W,
            "gear_pos",
            self.gear_pos,
            (0.0..=1.0).contains(&self.gear_pos),
            "in [0, 1]",
        )
    }
}

/// Domain randomization half-widths; all zero by default.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Randomization {
    pub dry_mass_frac: f64,
    pub thrust_frac: f64,
    pub isp_frac: f64,
    pub aero_frac: f64,
    pub wind_max_mps: f64,
    pub throttle_tau_frac: f64,
    pub cmd_delay_max_s: f64,
}

impl Randomization {
    fn validate(&self) -> Result<(), BatchError> {
        const W: &str = "randomization";
        let frac = |n: &str, v: f64| check(W, n, v, (0.0..1.0).contains(&v), "in [0, 1)");
        frac("dry_mass_frac", self.dry_mass_frac)?;
        frac("thrust_frac", self.thrust_frac)?;
        frac("isp_frac", self.isp_frac)?;
        frac("aero_frac", self.aero_frac)?;
        frac("throttle_tau_frac", self.throttle_tau_frac)?;
        check(
            W,
            "wind_max_mps",
            self.wind_max_mps,
            self.wind_max_mps >= 0.0,
            ">= 0",
        )?;
        check(
            W,
            "cmd_delay_max_s",
            self.cmd_delay_max_s,
            self.cmd_delay_max_s >= 0.0,
            ">= 0",
        )
    }
}

/// Kernel switches that change how the physics is computed but never its
/// per-env results: each option on or off gives bit-identical rollouts
/// (Piano 5b-perf Decision 6). They exist for the bit-identity tests and the
/// A/B measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelOpts {
    /// Skip the locked-gear contact in the RK4 stages of a tick when a speed
    /// and spin bound proves it exactly zero (both backends; the GPU reads it
    /// from the table as `TAB_STAGE_GATE`).
    pub stage_contact_gate: bool,
    /// GPU only: run the envs that may need contact sub-steps at the front of
    /// the step dispatch. The CPU backend ignores it.
    pub split_schedule: bool,
}

impl Default for KernelOpts {
    fn default() -> Self {
        KernelOpts {
            stage_contact_gate: true,
            split_schedule: true,
        }
    }
}

/// The gear is `vehicle.landing_gear`; there is no separate gear struct.
#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub vehicle: VehicleConfig,
    pub pad_lat_deg: f64,
    pub pad_lon_deg: f64,
    pub physics_hz: u32,
    pub atmosphere: bool,
    pub seed: u64,
    pub nominal: EnvParams,
    pub envelope: ResetEnvelope,
    pub randomization: Randomization,
    /// Freeze an env at its end tick once the episode monitor latches an end reason.
    pub freeze_on_end: bool,
    /// Kernel switches; every setting gives the same per-env results.
    pub kernel: KernelOpts,
}

impl BatchConfig {
    pub fn from_vehicle(vehicle: VehicleConfig, pad_lat_deg: f64, pad_lon_deg: f64) -> BatchConfig {
        let nominal = EnvParams::nominal(&vehicle);
        BatchConfig {
            vehicle,
            pad_lat_deg,
            pad_lon_deg,
            physics_hz: 1000,
            atmosphere: true,
            seed: 0,
            nominal,
            envelope: ResetEnvelope::default(),
            randomization: Randomization::default(),
            freeze_on_end: false,
            kernel: KernelOpts::default(),
        }
    }

    pub fn booster_default() -> Result<BatchConfig, BatchError> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");
        let v = VehicleConfig::load(Path::new(path))
            .map_err(|e| BatchError::InvalidConfig(format!("{path}: {e}")))?;
        Ok(BatchConfig::from_vehicle(v, 28.5, -80.6))
    }

    pub fn validate(&self) -> Result<(), BatchError> {
        if self.physics_hz < 1 {
            return Err(bad("batch config", "physics_hz must be >= 1"));
        }
        finite("batch config", "pad_lat_deg", self.pad_lat_deg)?;
        finite("batch config", "pad_lon_deg", self.pad_lon_deg)?;
        self.vehicle
            .validate()
            .map_err(|e| BatchError::InvalidConfig(format!("vehicle: {e}")))?;
        self.vehicle
            .landing_gear
            .validate()
            .map_err(|e| BatchError::InvalidConfig(format!("vehicle: {e}")))?;
        if self
            .vehicle
            .mass
            .dry_inertia
            .iter()
            .any(|&i| !i.is_finite() || i <= 0.0)
        {
            return Err(bad("vehicle", "dry_inertia must be > 0"));
        }
        self.nominal.validate()?;
        self.envelope.validate()?;
        self.randomization.validate()
    }

    pub fn dt(&self) -> f64 {
        1.0 / self.physics_hz as f64
    }
}
