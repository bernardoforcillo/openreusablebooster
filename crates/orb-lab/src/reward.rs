//! Reward manager: weighted terms with potential-based progress shaping.
//!
//! Each policy step and env, `reward_env` writes the weighted value
//! (`weight·value`) of every configured term and returns their sum. A
//! non-finite weighted term, or sum, becomes 0. Definitions (rows are the
//! 32-float obs row and the 24-float noise-free signal row; `dt` is the
//! policy step):
//!
//! - progress: `γ·Φ(s′) − Φ(s_prev)`, on every step including the terminal one;
//! - fuel: `−SIG_MDOT/mdot_max·dt`;
//! - attitude: `−SIG_TILT²·dt`; ang_rate: `−SIG_RATE_T²·dt`;
//! - action_rate: `−Σ(a − a_prev)²·dt`;
//! - invalid: `−(OBS_INVALID − invalid_prev)`, the new invalid slots;
//! - touchdown: paid once, at the first step with `SIG_FIRST_CONTACT_T >= 0`,
//!   `Π max(0, 1 − x_i/tol_i)` over `(|td_vz|, td_vh, td_tilt deg,
//!   td_rate_t deg/s, td_offset)`, times `(td_prop > 0)`;
//! - landed: `1 + prop_bonus·min(SIG_PROP/prop_ref_kg, 1)` when the outcome is landed;
//! - crash: `−(1 + speed_coeff·|SIG_VEL|)` when `reason.is_crash()` (a
//!   non-finite speed counts as 0);
//! - settle_timeout: `−1` on reason 6.
//!
//! The potential (plan Decision 13) uses `up = (0, 0, 1)`, valid within
//! ±3 km of the pad (error below 5e-4 rad):
//! `Φ = −(offset/offset_scale + |SIG_VEL − (0, 0, −vz_ref(h))|/vel_scale)`,
//! with `offset = hypot(SIG_POS.x, SIG_POS.y)`, `h = max(SIG_FOOT_ALT, 0)`,
//! `vz_ref(h) = min(v_max, v_td + sqrt(2·a_ref·h))` and
//! `a_ref = max(a_ref_frac·(thrust_vac/(dry_mass + max(SIG_PROP, 0)) − g0), 1)`.

use crate::config::{RewardConfig, RewardTermConfig};
use crate::termination::{EndReason, Outcome};
use orb_lab_gpu::EnvParams;
use orb_lab_gpu::layout;
use sim_models::vehicle::engine::G0;

const OBS_INVALID: usize = layout::OBS_INVALID as usize;
const SIG_POS: usize = layout::SIG_POS as usize;
const SIG_VEL: usize = layout::SIG_VEL as usize;
const SIG_TILT: usize = layout::SIG_TILT as usize;
const SIG_RATE_T: usize = layout::SIG_RATE_T as usize;
const SIG_FOOT_ALT: usize = layout::SIG_FOOT_ALT as usize;
const SIG_PROP: usize = layout::SIG_PROP as usize;
const SIG_MDOT: usize = layout::SIG_MDOT as usize;
const SIG_FIRST_CONTACT_T: usize = layout::SIG_FIRST_CONTACT_T as usize;
const SIG_TD_VZ: usize = layout::SIG_TD_VZ as usize;
const SIG_TD_VH: usize = layout::SIG_TD_VH as usize;
const SIG_TD_TILT: usize = layout::SIG_TD_TILT as usize;
const SIG_TD_RATE_T: usize = layout::SIG_TD_RATE_T as usize;
const SIG_TD_OFFSET: usize = layout::SIG_TD_OFFSET as usize;
const SIG_TD_PROP: usize = layout::SIG_TD_PROP as usize;

/// Standard gravity in f32, m/s^2.
const G0_F32: f32 = G0 as f32;

/// Nominal vehicle values the reward terms use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardVehicle {
    /// Full-throttle mass flow, kg/s.
    pub mdot_max_kg_s: f32,
    pub thrust_vac_n: f32,
    pub dry_mass_kg: f32,
}

impl RewardVehicle {
    /// From the (nominal) env parameters: `mdot_max = thrust_vac/(isp_vac·g0)`.
    pub fn from_env_params(p: &EnvParams) -> RewardVehicle {
        RewardVehicle {
            mdot_max_kg_s: (p.thrust_vac_n / (p.isp_vac_s * G0)) as f32,
            thrust_vac_n: p.thrust_vac_n as f32,
            dry_mass_kg: p.dry_mass_kg as f32,
        }
    }
}

/// The configured terms with the values they share.
#[derive(Debug, Clone, PartialEq)]
pub struct RewardSet {
    terms: Vec<RewardTermConfig>,
    gamma: f32,
    dt: f32,
    veh: RewardVehicle,
}

impl RewardSet {
    pub fn new(cfg: &RewardConfig, policy_dt: f32, veh: RewardVehicle) -> RewardSet {
        RewardSet {
            terms: cfg.terms.clone(),
            gamma: cfg.gamma,
            dt: policy_dt,
            veh,
        }
    }

    pub fn n_terms(&self) -> usize {
        self.terms.len()
    }

    /// Term names, in configuration order (the order of `terms_out`).
    pub fn names(&self) -> Vec<&'static str> {
        self.terms.iter().map(RewardTermConfig::name).collect()
    }

    /// Parameters of the potential: those of the first progress term.
    /// Every progress term shares this potential and `phi_prev`.
    fn progress(&self) -> Option<ProgressParams> {
        self.terms
            .iter()
            .find_map(|t| ProgressParams::from_term(t, &self.veh))
    }
}

/// Per-env reward state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardEnvState {
    /// Potential of the previous step (of the reset row after a reset).
    pub phi_prev: f32,
    pub touchdown_paid: bool,
    /// `OBS_INVALID` of the previous step.
    pub invalid_prev: f32,
}

/// One env's rows for one policy step.
#[derive(Debug, Clone, Copy)]
pub struct RewardInput<'a> {
    pub obs: &'a [f32],
    pub sig: &'a [f32],
    /// The clipped policy action of this step and of the previous one.
    pub action: &'a [f32],
    pub prev_action: &'a [f32],
    pub outcome: Outcome,
}

/// Parameters of the progress potential.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressParams {
    pub offset_scale_m: f32,
    pub vel_scale_mps: f32,
    pub a_ref_frac: f32,
    pub v_td_mps: f32,
    pub v_max_mps: f32,
    pub thrust_vac_n: f32,
    pub dry_mass_kg: f32,
}

impl ProgressParams {
    /// `Some` only for a progress term.
    pub fn from_term(t: &RewardTermConfig, veh: &RewardVehicle) -> Option<ProgressParams> {
        match *t {
            RewardTermConfig::Progress {
                offset_scale_m,
                vel_scale_mps,
                a_ref_frac,
                v_td_mps,
                v_max_mps,
                ..
            } => Some(ProgressParams {
                offset_scale_m,
                vel_scale_mps,
                a_ref_frac,
                v_td_mps,
                v_max_mps,
                thrust_vac_n: veh.thrust_vac_n,
                dry_mass_kg: veh.dry_mass_kg,
            }),
            _ => None,
        }
    }

    /// Reference braking deceleration with `prop_kg` left, at least 1 m/s^2.
    pub fn a_ref(&self, prop_kg: f32) -> f32 {
        let a_max = self.thrust_vac_n / (self.dry_mass_kg + prop_kg.max(0.0)) - G0_F32;
        (self.a_ref_frac * a_max).max(1.0)
    }

    /// Reference descent speed at foot altitude `h_m` (>= 0).
    pub fn vz_ref(&self, h_m: f32, prop_kg: f32) -> f32 {
        let s = (2.0 * self.a_ref(prop_kg) * h_m).sqrt();
        self.v_max_mps.min(self.v_td_mps + s)
    }
}

/// The potential Φ of one signal row (see the module docs).
pub fn potential(p: &ProgressParams, sig: &[f32]) -> f32 {
    let offset = sig[SIG_POS].hypot(sig[SIG_POS + 1]);
    let h = sig[SIG_FOOT_ALT].max(0.0);
    let vz_ref = p.vz_ref(h, sig[SIG_PROP]);
    let (vx, vy, vz) = (sig[SIG_VEL], sig[SIG_VEL + 1], sig[SIG_VEL + 2] + vz_ref);
    let dv = (vx * vx + vy * vy + vz * vz).sqrt();
    -(offset / p.offset_scale_m + dv / p.vel_scale_mps)
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Reward state after a reset to the rows `obs`, `sig`.
pub fn reset_reward_state(set: &RewardSet, obs: &[f32], sig: &[f32]) -> RewardEnvState {
    RewardEnvState {
        phi_prev: set
            .progress()
            .map_or(0.0, |p| finite_or_zero(potential(&p, sig))),
        touchdown_paid: false,
        invalid_prev: obs[OBS_INVALID],
    }
}

/// `Π max(0, 1 − x_i/tol_i)`, times `(td_prop > 0)`.
fn touchdown_value(t: &RewardTermConfig, sig: &[f32]) -> f32 {
    let RewardTermConfig::Touchdown {
        vz_mps,
        vh_mps,
        tilt_deg,
        rate_deg_s,
        offset_m,
        ..
    } = *t
    else {
        return 0.0;
    };
    // A NaN propellant pays nothing.
    let has_prop = sig[SIG_TD_PROP] > 0.0;
    if !has_prop {
        return 0.0;
    }
    [
        (sig[SIG_TD_VZ].abs(), vz_mps),
        (sig[SIG_TD_VH], vh_mps),
        (sig[SIG_TD_TILT].to_degrees(), tilt_deg),
        (sig[SIG_TD_RATE_T].to_degrees(), rate_deg_s),
        (sig[SIG_TD_OFFSET], offset_m),
    ]
    .iter()
    .map(|&(x, tol)| (1.0 - x / tol).max(0.0))
    .product()
}

/// Rewards one env for one policy step: writes each weighted term into
/// `terms_out` (`set.n_terms()` long) and returns their sum. Updates `st`.
pub fn reward_env(
    set: &RewardSet,
    st: &mut RewardEnvState,
    inp: &RewardInput<'_>,
    terms_out: &mut [f32],
) -> f32 {
    assert_eq!(terms_out.len(), set.terms.len(), "terms_out length");
    let (obs, sig) = (inp.obs, inp.sig);
    let dt = set.dt;
    let reason = inp.outcome.reason;

    // Raw (possibly non-finite) potential: a non-finite step gets a NaN progress
    // term that `finite_or_zero` turns into 0, not a bonus of -phi_prev.
    let phi = set.progress().map(|p| potential(&p, sig));
    let invalid = obs[OBS_INVALID];
    let contact = sig[SIG_FIRST_CONTACT_T] >= 0.0 && !st.touchdown_paid;

    let mut sum = 0.0f32;
    for (t, out) in set.terms.iter().zip(terms_out.iter_mut()) {
        let value = match t {
            RewardTermConfig::Progress { .. } => set.gamma * phi.unwrap_or(0.0) - st.phi_prev,
            RewardTermConfig::Fuel { .. } => -sig[SIG_MDOT] / set.veh.mdot_max_kg_s * dt,
            RewardTermConfig::Attitude { .. } => -sig[SIG_TILT] * sig[SIG_TILT] * dt,
            RewardTermConfig::AngRate { .. } => -sig[SIG_RATE_T] * sig[SIG_RATE_T] * dt,
            RewardTermConfig::ActionRate { .. } => {
                let s: f32 = inp
                    .action
                    .iter()
                    .zip(inp.prev_action)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                -s * dt
            }
            RewardTermConfig::Invalid { .. } => -(invalid - st.invalid_prev),
            RewardTermConfig::Touchdown { .. } => {
                if contact {
                    touchdown_value(t, sig)
                } else {
                    0.0
                }
            }
            RewardTermConfig::Landed {
                prop_bonus,
                prop_ref_kg,
                ..
            } => {
                if inp.outcome.landed {
                    1.0 + prop_bonus * (sig[SIG_PROP] / prop_ref_kg).min(1.0)
                } else {
                    0.0
                }
            }
            RewardTermConfig::Crash { speed_coeff, .. } => {
                if reason.is_crash() {
                    let v = &sig[SIG_VEL..SIG_VEL + 3];
                    let speed = finite_or_zero((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                    -(1.0 + speed_coeff * speed)
                } else {
                    0.0
                }
            }
            RewardTermConfig::SettleTimeout { .. } => {
                if reason == EndReason::SettleTimeout {
                    -1.0
                } else {
                    0.0
                }
            }
        };
        *out = finite_or_zero(t.weight() * value);
        sum += *out;
    }

    if let Some(phi) = phi.filter(|p| p.is_finite()) {
        st.phi_prev = phi;
    }
    if contact {
        st.touchdown_paid = true;
    }
    if invalid.is_finite() {
        st.invalid_prev = invalid;
    }
    finite_or_zero(sum)
}
