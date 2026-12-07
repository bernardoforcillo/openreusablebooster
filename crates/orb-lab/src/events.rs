//! Event manager: per-reset sampling of the initial condition, the domain
//! randomization, the injected fault and the observation latency, on the
//! host in f64 (Decisions 6 and 12).
//!
//! Every draw comes from Philox blocks `uniforms4(key, counter(env_id,
//! episode, 0, PURPOSE_EVENT, b))` (faults: `PURPOSE_FAULT`, block 0), with
//! `key = key_from_seed(seed)`, so a sample depends only on the seed, the env
//! and the episode. The block mapping is binding:
//!
//! | Block | Lane 0 | Lane 1 | Lane 2 | Lane 3 |
//! |---|---|---|---|---|
//! | b0 | alt | descent | offset radius (`R·sqrt(u)`) | offset azimuth |
//! | b1 | aim radius (`R_iip·sqrt(u)`) | aim azimuth | tilt jitter radius (`J·sqrt(u)`) | tilt jitter azimuth |
//! | b2 | ωy | ωz (each `U(−ω, ω)`; `ωx = 0`) | prop | extra horizontal speed (`H·sqrt(u)`) |
//! | b3 | dry mass | dry cg_x (`+U(−d, d)`) | inertia (clamped `>= 0.5`) | thrust |
//! | b4 | isp | ca | cn | wind speed (`W·sqrt(u)`) |
//! | b5 | wind azimuth | throttle tau | ignition delay | cmd delay (`U(0, max)`) |
//! | b6 | noise scale | latency (`floor(u·(L + 1))` clamped to L) | extra horizontal azimuth | unused |
//!
//! Azimuths are `2πu` from north towards east (`[E, N] = r·[sin, cos]`).
//! Ranges are `lerp(r, u) = r0 + (r1 − r0)·u`; fractional factors are
//! `nominal·(1 + f·(2u − 1))`.

use crate::config::{EnvelopeConfig, EventsConfig, ObsMode};
use crate::error::LabError;
use crate::fall::FallModel;
use orb_lab_gpu::layout::{PURPOSE_EVENT, PURPOSE_FAULT};
use orb_lab_gpu::rng::{counter, key_from_seed, uniforms4};
use orb_lab_gpu::{EnvInit, EnvParams, InitialCondition, NoiseSigmas};
use sim_models::vehicle::VehicleConfig;
use std::f64::consts::TAU;

/// Philox blocks of `PURPOSE_EVENT` one sample draws.
const EVENT_BLOCKS: usize = 7;

/// The fault injected into one episode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fault {
    None = 0,
    ThrustLoss = 1,
    SensorNoise = 2,
    GearLock = 3,
}

impl Fault {
    pub fn name(self) -> &'static str {
        match self {
            Fault::None => "none",
            Fault::ThrustLoss => "thrust_loss",
            Fault::SensorNoise => "sensor_noise",
            Fault::GearLock => "gear_lock",
        }
    }
}

/// Everything one reset needs.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSetup {
    pub init: EnvInit,
    /// Observation latency of the episode, policy steps.
    pub latency_steps: u32,
    pub fault: Fault,
}

/// Inputs of `EventManager::new`.
pub struct EventSetup<'a> {
    pub cfg: &'a EventsConfig,
    pub vehicle: &'a VehicleConfig,
    pub nominal: &'a EnvParams,
    pub obs_mode: ObsMode,
    pub latency_max_steps: u32,
    pub seed: u64,
}

/// The event manager of a task.
pub struct EventManager {
    cfg: EventsConfig,
    nominal: EnvParams,
    obs_mode: ObsMode,
    latency_max_steps: u32,
    seed: u64,
    key: [u32; 2],
    fall: FallModel,
}

fn lerp(r: [f64; 2], u: f64) -> f64 {
    r[0] + (r[1] - r[0]) * u
}

/// Scale factor `1 + f·(2u − 1)`, in `[1 − f, 1 + f)`.
fn sc(f: f64, u: f64) -> f64 {
    1.0 + f * (2.0 * u - 1.0)
}

/// `[E, N]` of a point at distance `r` and azimuth `2πu` (from N towards E).
fn polar(r: f64, u: f64) -> [f64; 2] {
    let a = TAU * u;
    [r * a.sin(), r * a.cos()]
}

impl EventManager {
    /// Builds the manager and its drag-including fall model.
    pub fn new(s: EventSetup<'_>) -> Result<Self, LabError> {
        Ok(EventManager {
            cfg: s.cfg.clone(),
            nominal: s.nominal.clone(),
            obs_mode: s.obs_mode,
            latency_max_steps: s.latency_max_steps,
            seed: s.seed,
            key: key_from_seed(s.seed),
            fall: FallModel::new(s.vehicle, s.nominal, true)?,
        })
    }

    /// Samples episode `episode` of env `env_id` from `envelope` (the
    /// curriculum's current envelope). Pure: it reads `&self` only.
    pub fn sample(&self, env_id: u32, episode: u32, envelope: &EnvelopeConfig) -> EpisodeSetup {
        let u: [[f64; 4]; EVENT_BLOCKS] = std::array::from_fn(|b| {
            uniforms4(
                self.key,
                counter(env_id, episode, 0, PURPOSE_EVENT, b as u32),
            )
            .map(f64::from)
        });
        let e = envelope;
        let rnd = &self.cfg.randomization;
        let nom = &self.nominal;

        // Altitude, descent, offset, aim point, propellant.
        let alt_m = lerp(e.alt_m, u[0][0]);
        let descent = lerp(e.descent_mps, u[0][1]);
        let offset = polar(e.offset_radius_m * u[0][2].sqrt(), u[0][3]);
        let aim = polar(e.iip_error_radius_m * u[1][0].sqrt(), u[1][1]);
        let prop_mass_kg = lerp(e.prop_kg, u[2][2]);

        // Horizontal velocity towards the aim point (one fall with the
        // horizontal drag tracer), plus the extra horizontal velocity.
        let to_aim = [aim[0] - offset[0], aim[1] - offset[1]];
        let dist = to_aim[0].hypot(to_aim[1]);
        let mut vh = [0.0, 0.0];
        if dist > 0.0 {
            let reach_s = self.fall.reach(alt_m, descent, prop_mass_kg).reach_s;
            // A start at or below the base height has no fall to aim with.
            if reach_s.is_finite() && reach_s > 0.0 {
                let s = dist / reach_s;
                vh = [s * to_aim[0] / dist, s * to_aim[1] / dist];
            }
        }
        let extra = polar(e.horiz_speed_max_mps * u[2][3].sqrt(), u[6][2]);
        let vel_enu_mps = [vh[0] + extra[0], vh[1] + extra[1], -descent];

        // Tilt: nose along -v_h by atan(v_h/descent), plus the jitter, capped.
        let jitter = polar(e.tilt_jitter_deg * u[1][2].sqrt(), u[1][3]);
        let vh_norm = vel_enu_mps[0].hypot(vel_enu_mps[1]);
        let theta_v = vh_norm.atan2(descent).to_degrees();
        let away = if vh_norm > 0.0 {
            [-vel_enu_mps[0] / vh_norm, -vel_enu_mps[1] / vh_norm]
        } else {
            [0.0, 0.0]
        };
        let tilt_en = [theta_v * away[0] + jitter[0], theta_v * away[1] + jitter[1]];
        let tilt_deg = tilt_en[0].hypot(tilt_en[1]).min(e.tilt_max_deg);
        let tilt_azimuth_deg = tilt_en[0].atan2(tilt_en[1]).to_degrees();

        let w = e.omega_max_deg_s.to_radians();
        let omega_b = [0.0, w * (2.0 * u[2][0] - 1.0), w * (2.0 * u[2][1] - 1.0)];

        // Domain randomization, scaled from the nominal values.
        let wind = polar(rnd.wind_max_mps * u[4][3].sqrt(), u[5][0]);
        let noise_scale = lerp(rnd.noise_scale, u[6][0]);
        let mut params = EnvParams {
            dry_mass_kg: nom.dry_mass_kg * sc(rnd.dry_mass_frac, u[3][0]),
            dry_cg_x_m: nom.dry_cg_x_m + rnd.dry_cg_x_m * (2.0 * u[3][1] - 1.0),
            inertia_scale: (nom.inertia_scale * sc(rnd.inertia_frac, u[3][2])).max(0.5),
            thrust_vac_n: nom.thrust_vac_n * sc(rnd.thrust_frac, u[3][3]),
            isp_vac_s: nom.isp_vac_s * sc(rnd.isp_frac, u[4][0]),
            ca_scale: nom.ca_scale * sc(rnd.aero_frac, u[4][1]),
            cn_scale: nom.cn_scale * sc(rnd.aero_frac, u[4][2]),
            wind_enu_mps: [wind[0], wind[1], 0.0],
            throttle_tau_s: nom.throttle_tau_s * sc(rnd.throttle_tau_frac, u[5][1]),
            ignition_delay_s: nom.ignition_delay_s * sc(rnd.ignition_delay_frac, u[5][2]),
            cmd_delay_s: rnd.cmd_delay_max_s * u[5][3],
            noise: scale_noise(&nom.noise, noise_scale),
            ..nom.clone()
        };
        let l = self.latency_max_steps;
        let latency_steps = ((u[6][1] * (f64::from(l) + 1.0)).floor() as u32).min(l);

        let fault = self.apply_fault(env_id, episode, &mut params);
        if self.obs_mode == ObsMode::State {
            params.noise = NoiseSigmas::ZERO;
        }

        EpisodeSetup {
            init: EnvInit {
                ic: InitialCondition {
                    alt_m,
                    offset_en_m: offset,
                    vel_enu_mps,
                    tilt_deg,
                    tilt_azimuth_deg,
                    omega_b,
                    prop_mass_kg,
                    gear_pos: e.gear_pos,
                },
                params,
                seed: self.seed.wrapping_add(u64::from(env_id)),
            },
            latency_steps,
            fault,
        }
    }

    /// Draws the fault of the episode (`PURPOSE_FAULT` block 0: lane 0
    /// against the fraction, lane 1 the kind by weight, lane 2 the factor,
    /// lane 3 the onset) and applies it to `p`.
    fn apply_fault(&self, env_id: u32, episode: u32, p: &mut EnvParams) -> Fault {
        let f = &self.cfg.faults;
        let u = uniforms4(self.key, counter(env_id, episode, 0, PURPOSE_FAULT, 0)).map(f64::from);
        if u[0] >= f.fraction {
            return Fault::None;
        }
        let weights = [
            (Fault::ThrustLoss, f.thrust_loss_weight),
            (Fault::SensorNoise, f.sensor_noise_weight),
            (Fault::GearLock, f.gear_lock_weight),
        ];
        let total: f64 = weights.iter().map(|w| w.1).sum();
        if total <= 0.0 {
            return Fault::None;
        }
        let x = u[1] * total;
        let mut acc = 0.0;
        // The last kind with a positive weight takes any rounding remainder.
        let mut kind = Fault::None;
        for (k, w) in weights {
            if w <= 0.0 {
                continue;
            }
            kind = k;
            acc += w;
            if x < acc {
                break;
            }
        }
        match kind {
            Fault::ThrustLoss => {
                p.thrust_loss_factor = lerp(f.thrust_loss_factor, u[2]);
                p.thrust_loss_onset_s = lerp(f.thrust_loss_onset_s, u[3]);
            }
            Fault::SensorNoise => {
                p.noise = scale_noise(&p.noise, lerp(f.sensor_noise_factor, u[2]));
            }
            Fault::GearLock => p.gear_lock_fails = true,
            Fault::None => {}
        }
        kind
    }
}

fn scale_noise(n: &NoiseSigmas, k: f64) -> NoiseSigmas {
    NoiseSigmas {
        pos_m: n.pos_m * k,
        vel_mps: n.vel_mps * k,
        att_rad: n.att_rad * k,
        gyro_rps: n.gyro_rps * k,
        accel_mps2: n.accel_mps2 * k,
        alt_m: n.alt_m * k,
    }
}
