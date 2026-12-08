//! The device task: actions, terminations, rewards and observations of an
//! ORB Lab task evaluated on the GPU, next to the batch physics.
//!
//! [`DeviceTaskSpec`] is plain data. `orb-lab` builds it from its task
//! configuration with the same values its host managers use
//! (`orb-lab/src/{action,obs,reward,termination}.rs` define every value; this
//! module adds none of its own). It is encoded into a `u32` table
//! ([`DeviceTaskSpec::encode`]) that one fixed WGSL module
//! (`wgsl/task.wgsl`) interprets, so no WGSL is generated from configuration.
//!
//! The device writes one compact row per env, `[obs_dim + 2]` 32-bit words:
//! the policy observation and the reward as f32 bit patterns, then a status
//! word written as a `u32` (`WORD_*` bits). The host reads the rows as `u32`
//! and decodes the floats with `f32::from_bits`, so no float operation ever
//! touches the status word (an f32 subnormal pattern could be flushed).

use crate::error::BatchError;
use crate::layout::OBS_DIM;

/// Words after the observation in a compact row: the reward and the status.
pub const TASK_OUT_EXTRA: u32 = 2;
/// Status word: the episode ended by the dynamics (every end but Timeout).
pub const WORD_TERMINATED: u32 = 1;
/// Status word: the episode was cut by the timeout.
pub const WORD_TRUNCATED: u32 = 2;
/// Status word: the end reason code (0-8) sits at bits 2-5.
pub const WORD_REASON_SHIFT: u32 = 2;
pub const WORD_REASON_MASK: u32 = 0xF;
/// Status word: the landed verdict (only ever set with Settled).
pub const WORD_LANDED: u32 = 1 << 6;
/// Status word: `SIG_FIRST_CONTACT_T >= 0` (the episode had first contact).
pub const WORD_CONTACT: u32 = 1 << 7;

/// At most this many observation slots.
pub const MAX_OBS_SLOTS: usize = 32;
/// At most this many reward terms.
pub const MAX_REWARD_TERMS: usize = 16;
/// At most this many words in one env's frame ring
/// (`(history + latency_max)·frame_dim`).
pub const MAX_RING_WORDS: u32 = 1024;
/// Floats in a policy action (`[throttle, gimbal_pitch, gimbal_yaw, gear]`).
pub const POLICY_ACT_DIM: u32 = 4;

macro_rules! task_consts {
    ($($name:ident = $val:expr;)*) => {
        $(#[doc(hidden)] pub const $name: u32 = $val;)*
        /// The table, state and code constants shared with `task.wgsl`.
        #[doc(hidden)]
        pub const TASK_CONSTS: &[(&str, u32)] = &[$((stringify!($name), $name)),*];
    };
}

task_consts! {
    // Table header (word offsets).
    T_N_SLOTS = 0;
    T_FRAME_DIM = 1;
    T_HISTORY = 2;
    T_LAT_MAX = 3;
    T_RING_LEN = 4;
    T_OBS_DIM = 5;
    T_OUT_DIM = 6;
    T_N_TERMS = 7;
    T_CLIP = 8;
    T_CUTOFF = 9;
    T_GIMBAL = 10;
    T_GAMMA = 11;
    T_DT = 12;
    T_MDOT_MAX = 13;
    T_THRUST_VAC = 14;
    T_DRY_MASS = 15;
    T_MAX_STEPS = 16;
    // Index of the first progress term (its parameters define the
    // potential), or `T_NONE`.
    T_PROGRESS = 17;
    T_SLOTS = 18;
    T_TERMS = 19;
    T_THRESH = 20;
    // Always +0.0: the XOR key of `opaque` (see `task.wgsl`).
    T_OPAQUE_ZERO = 21;
    T_HEADER = 22;
    T_NONE = 0xFFFF_FFFF;
    // Slot record: kind, raw column, len, frame offset, scale (f32 bits).
    SLOT_KIND = 0;
    SLOT_COLUMN = 1;
    SLOT_LEN = 2;
    SLOT_OFFSET = 3;
    SLOT_SCALE = 4;
    SLOT_WORDS = 5;
    SRC_RAW = 0;
    SRC_PREV_ACTION = 1;
    SRC_TIME_SINCE_CONTACT = 2;
    // Term record: code, weight (f32 bits), up to 6 parameters (f32 bits).
    TERM_CODE = 0;
    TERM_WEIGHT = 1;
    TERM_P = 2;
    TERM_WORDS = 8;
    TERM_PROGRESS = 0;
    TERM_FUEL = 1;
    TERM_ATTITUDE = 2;
    TERM_ANG_RATE = 3;
    TERM_ACTION_RATE = 4;
    TERM_INVALID = 5;
    TERM_TOUCHDOWN = 6;
    TERM_LANDED = 7;
    TERM_CRASH = 8;
    TERM_SETTLE_TIMEOUT = 9;
    // Thresholds (f32 bits), Decision 11 of Piano 5b-perf.
    TH_OOB_OFFSET = 0;
    TH_ALT_M_HI = 1;
    TH_ALT_M_LO = 2;
    TH_OOB_CLIMB = 3;
    TH_LANDED_TILT = 4;
    TH_LANDED_OFFSET = 5;
    TH_WORDS = 6;
    // Per-env state, field-major (`field·N + e`), u32 (floats as bits).
    S_STEPS = 0;
    S_ALT0 = 1;
    S_PHI_PREV = 2;
    S_TD_PAID = 3;
    S_INVALID_PREV = 4;
    S_HEAD = 5;
    S_LATENCY = 6;
    S_ACT = 7;
    S_PREV_ACT = 11;
    // Then the term sums (hi at S_FIXED + t, lo at S_FIXED + n_terms + t)
    // and the ring (S_FIXED + 2·n_terms + slot·frame_dim + k).
    S_FIXED = 15;
    // End reason codes (`orb_lab::termination::EndReason`).
    REASON_RUNNING = 0;
    REASON_TIMEOUT = 1;
    REASON_SETTLED = 2;
    REASON_TIPPED_OVER = 3;
    REASON_LEG_FAILURE = 4;
    REASON_STRUCTURAL_IMPACT = 5;
    REASON_SETTLE_TIMEOUT = 6;
    REASON_OUT_OF_BOUNDS = 7;
    REASON_NON_FINITE = 8;
    W_TERMINATED = WORD_TERMINATED;
    W_TRUNCATED = WORD_TRUNCATED;
    W_REASON_SHIFT = WORD_REASON_SHIFT;
    W_LANDED = WORD_LANDED;
    W_CONTACT = WORD_CONTACT;
    P_ACT_DIM = POLICY_ACT_DIM;
}

/// WGSL declarations of [`TASK_CONSTS`]: one `const NAME: u32 = Vu;` each.
#[doc(hidden)]
pub fn wgsl_consts() -> String {
    TASK_CONSTS
        .iter()
        .map(|(name, v)| format!("const {name}: u32 = {v}u;\n"))
        .collect()
}

/// Where the values of one observation slot come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObsSource {
    /// `len` consecutive columns of the 32-float raw observation row,
    /// starting at `column`.
    Raw { column: u32 },
    /// The clipped policy action of this step (`len` 4).
    PrevAction,
    /// `SIG_T − SIG_FIRST_CONTACT_T` after the first contact, else 0 (`len` 1).
    TimeSinceContact,
}

/// One term of the frame, in frame order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObsSlotSpec {
    pub source: ObsSource,
    pub len: u32,
    pub scale: f32,
}

/// The policy observation: `history` frames of the slots, newest first,
/// delivered `latency` (per env, at most `latency_max`) steps late.
#[derive(Debug, Clone, PartialEq)]
pub struct ObsSpec {
    pub slots: Vec<ObsSlotSpec>,
    pub clip: f32,
    pub history: u32,
    pub latency_max: u32,
}

impl ObsSpec {
    /// Floats per frame.
    pub fn frame_dim(&self) -> u32 {
        self.slots.iter().map(|s| s.len).sum()
    }
}

/// The action mapping of `orb_lab::action::ActionManager`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionSpec {
    pub engine_cutoff: f32,
    /// `gimbal_scale·max_gimbal_rad`, the host's own f32.
    pub gimbal_rad: f32,
}

/// One weighted reward term, with the f32 parameters of the host's
/// `RewardTermConfig` variant of the same name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RewardTermSpec {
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

impl RewardTermSpec {
    pub fn weight(&self) -> f32 {
        match *self {
            RewardTermSpec::Progress { weight, .. }
            | RewardTermSpec::Fuel { weight }
            | RewardTermSpec::Attitude { weight }
            | RewardTermSpec::AngRate { weight }
            | RewardTermSpec::ActionRate { weight }
            | RewardTermSpec::Invalid { weight }
            | RewardTermSpec::Touchdown { weight, .. }
            | RewardTermSpec::Landed { weight, .. }
            | RewardTermSpec::Crash { weight, .. }
            | RewardTermSpec::SettleTimeout { weight } => weight,
        }
    }

    /// The term code and its parameters (zero-padded), as encoded.
    fn record(&self) -> (u32, [f32; 6]) {
        match *self {
            RewardTermSpec::Progress {
                offset_scale_m,
                vel_scale_mps,
                a_ref_frac,
                v_td_mps,
                v_max_mps,
                ..
            } => (
                TERM_PROGRESS,
                [
                    offset_scale_m,
                    vel_scale_mps,
                    a_ref_frac,
                    v_td_mps,
                    v_max_mps,
                    0.0,
                ],
            ),
            RewardTermSpec::Fuel { .. } => (TERM_FUEL, [0.0; 6]),
            RewardTermSpec::Attitude { .. } => (TERM_ATTITUDE, [0.0; 6]),
            RewardTermSpec::AngRate { .. } => (TERM_ANG_RATE, [0.0; 6]),
            RewardTermSpec::ActionRate { .. } => (TERM_ACTION_RATE, [0.0; 6]),
            RewardTermSpec::Invalid { .. } => (TERM_INVALID, [0.0; 6]),
            RewardTermSpec::Touchdown {
                vz_mps,
                vh_mps,
                tilt_deg,
                rate_deg_s,
                offset_m,
                ..
            } => (
                TERM_TOUCHDOWN,
                [vz_mps, vh_mps, tilt_deg, rate_deg_s, offset_m, 0.0],
            ),
            RewardTermSpec::Landed {
                prop_bonus,
                prop_ref_kg,
                ..
            } => (TERM_LANDED, [prop_bonus, prop_ref_kg, 0.0, 0.0, 0.0, 0.0]),
            RewardTermSpec::Crash { speed_coeff, .. } => {
                (TERM_CRASH, [speed_coeff, 0.0, 0.0, 0.0, 0.0, 0.0])
            }
            RewardTermSpec::SettleTimeout { .. } => (TERM_SETTLE_TIMEOUT, [0.0; 6]),
        }
    }
}

/// The reward set of `orb_lab::reward::RewardSet`.
#[derive(Debug, Clone, PartialEq)]
pub struct RewardSpec {
    pub gamma: f32,
    /// The policy step, s.
    pub dt: f32,
    pub mdot_max_kg_s: f32,
    pub thrust_vac_n: f32,
    pub dry_mass_kg: f32,
    pub terms: Vec<RewardTermSpec>,
}

/// The terminations of `orb_lab::termination::evaluate`, with the host's
/// f64 thresholds as they are (the encoding rounds them, Decision 11).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermSpec {
    pub max_steps: u32,
    pub oob_offset_m: f64,
    pub oob_alt_margin_m: f64,
    pub oob_climb_mps: f64,
    /// The host's own f32, `landed_max_tilt_deg.to_radians() as f32`.
    pub landed_max_tilt_rad: f32,
    pub landed_max_offset_m: f64,
}

/// Everything the device task needs.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceTaskSpec {
    pub obs: ObsSpec,
    pub action: ActionSpec,
    pub reward: RewardSpec,
    pub term: TermSpec,
}

/// The largest f32 not above `x` (`x` rounded toward −∞). For every f32
/// `y`, `y > x ⇔ y > f32_round_down(x)` and `y <= x ⇔ y <=
/// f32_round_down(x)`, so an f32 comparison against the rounded value
/// decides the f64 comparison exactly. NaN stays NaN; values beyond the f32
/// range give `±f32::MAX` or `−inf`.
pub fn f32_round_down(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) > x { f.next_down() } else { f }
}

fn invalid(field: impl Into<String>, why: &str) -> BatchError {
    BatchError::InvalidConfig(format!("device task {}: {why}", field.into()))
}

impl DeviceTaskSpec {
    /// Floats per env of the policy observation: `frame_dim·history`.
    pub fn obs_dim(&self) -> u32 {
        self.obs.frame_dim() * self.obs.history
    }

    /// Words per compact row: `obs_dim + 2`.
    pub fn out_dim(&self) -> u32 {
        self.obs_dim() + TASK_OUT_EXTRA
    }

    pub fn n_terms(&self) -> u32 {
        self.reward.terms.len() as u32
    }

    /// Words in one env's frame ring.
    fn ring_words(&self) -> u64 {
        (u64::from(self.obs.history) + u64::from(self.obs.latency_max))
            * u64::from(self.obs.frame_dim())
    }

    /// State fields (u32) per env.
    #[doc(hidden)]
    pub fn state_fields(&self) -> u32 {
        S_FIXED + 2 * self.n_terms() + self.ring_words() as u32
    }

    /// `InvalidConfig` naming the first field that breaks a limit.
    pub fn validate(&self) -> Result<(), BatchError> {
        let o = &self.obs;
        if !(o.clip.is_finite() && o.clip > 0.0) {
            return Err(invalid("obs.clip", "must be finite and > 0"));
        }
        if o.history == 0 {
            return Err(invalid("obs.history", "must be >= 1"));
        }
        if o.slots.is_empty() || o.slots.len() > MAX_OBS_SLOTS {
            return Err(invalid(
                "obs.slots",
                &format!("needs 1..={MAX_OBS_SLOTS} slots, got {}", o.slots.len()),
            ));
        }
        for (i, s) in o.slots.iter().enumerate() {
            let at = |f: &str| format!("obs.slots[{i}].{f}");
            if !s.scale.is_finite() {
                return Err(invalid(at("scale"), "must be finite"));
            }
            let ok_len = match s.source {
                ObsSource::Raw { column } => {
                    if s.len == 0 || u64::from(column) + u64::from(s.len) > u64::from(OBS_DIM) {
                        return Err(invalid(
                            at("column"),
                            &format!("column + len must be <= {OBS_DIM}"),
                        ));
                    }
                    true
                }
                ObsSource::PrevAction => s.len == POLICY_ACT_DIM,
                ObsSource::TimeSinceContact => s.len == 1,
            };
            if !ok_len {
                return Err(invalid(at("len"), "does not match the source"));
            }
        }
        if self.ring_words() > u64::from(MAX_RING_WORDS) {
            return Err(invalid(
                "obs.ring",
                &format!(
                    "(history + latency_max)·frame_dim = {} > {MAX_RING_WORDS}",
                    self.ring_words()
                ),
            ));
        }
        let a = &self.action;
        if !a.engine_cutoff.is_finite() {
            return Err(invalid("action.engine_cutoff", "must be finite"));
        }
        if !(a.gimbal_rad.is_finite() && a.gimbal_rad > 0.0) {
            return Err(invalid("action.gimbal_rad", "must be finite and > 0"));
        }
        let r = &self.reward;
        if r.terms.len() > MAX_REWARD_TERMS {
            return Err(invalid(
                "reward.terms",
                &format!("at most {MAX_REWARD_TERMS} terms, got {}", r.terms.len()),
            ));
        }
        for (name, v) in [
            ("reward.gamma", r.gamma),
            ("reward.dt", r.dt),
            ("reward.mdot_max_kg_s", r.mdot_max_kg_s),
            ("reward.thrust_vac_n", r.thrust_vac_n),
            ("reward.dry_mass_kg", r.dry_mass_kg),
        ] {
            if !v.is_finite() {
                return Err(invalid(name, "must be finite"));
            }
        }
        for (i, t) in r.terms.iter().enumerate() {
            if !t.weight().is_finite() {
                return Err(invalid(
                    format!("reward.terms[{i}].weight"),
                    "must be finite",
                ));
            }
            if t.record().1.iter().any(|p| !p.is_finite()) {
                return Err(invalid(
                    format!("reward.terms[{i}]"),
                    "parameters must be finite",
                ));
            }
        }
        let t = &self.term;
        for (name, v) in [
            ("term.oob_offset_m", t.oob_offset_m),
            ("term.oob_alt_margin_m", t.oob_alt_margin_m),
            ("term.oob_climb_mps", t.oob_climb_mps),
            ("term.landed_max_offset_m", t.landed_max_offset_m),
            ("term.landed_max_tilt_rad", f64::from(t.landed_max_tilt_rad)),
        ] {
            if v.is_nan() {
                return Err(invalid(name, "must not be NaN"));
            }
        }
        Ok(())
    }

    /// The `u32` table `task.wgsl` reads: the header (counts, scalars and
    /// the offsets of the records), the slot records, the term records and
    /// the thresholds. Floats are stored as their bits. Call `validate`
    /// first.
    pub fn encode(&self) -> Vec<u32> {
        let o = &self.obs;
        let r = &self.reward;
        let mut t = vec![0u32; T_HEADER as usize];
        let slots_at = T_HEADER;
        let terms_at = slots_at + SLOT_WORDS * o.slots.len() as u32;
        let thresh_at = terms_at + TERM_WORDS * r.terms.len() as u32;
        let progress = r
            .terms
            .iter()
            .position(|t| matches!(t, RewardTermSpec::Progress { .. }))
            .map_or(T_NONE, |i| i as u32);
        let header = [
            (T_N_SLOTS, o.slots.len() as u32),
            (T_FRAME_DIM, o.frame_dim()),
            (T_HISTORY, o.history),
            (T_LAT_MAX, o.latency_max),
            (T_RING_LEN, o.history + o.latency_max),
            (T_OBS_DIM, self.obs_dim()),
            (T_OUT_DIM, self.out_dim()),
            (T_N_TERMS, self.n_terms()),
            (T_CLIP, o.clip.to_bits()),
            (T_CUTOFF, self.action.engine_cutoff.to_bits()),
            (T_GIMBAL, self.action.gimbal_rad.to_bits()),
            (T_GAMMA, r.gamma.to_bits()),
            (T_DT, r.dt.to_bits()),
            (T_MDOT_MAX, r.mdot_max_kg_s.to_bits()),
            (T_THRUST_VAC, r.thrust_vac_n.to_bits()),
            (T_DRY_MASS, r.dry_mass_kg.to_bits()),
            (T_MAX_STEPS, self.term.max_steps),
            (T_PROGRESS, progress),
            (T_SLOTS, slots_at),
            (T_TERMS, terms_at),
            (T_THRESH, thresh_at),
            (T_OPAQUE_ZERO, 0.0f32.to_bits()),
        ];
        for (k, v) in header {
            t[k as usize] = v;
        }
        let mut offset = 0;
        for s in &o.slots {
            let (kind, column) = match s.source {
                ObsSource::Raw { column } => (SRC_RAW, column),
                ObsSource::PrevAction => (SRC_PREV_ACTION, 0),
                ObsSource::TimeSinceContact => (SRC_TIME_SINCE_CONTACT, 0),
            };
            t.extend([kind, column, s.len, offset, s.scale.to_bits()]);
            offset += s.len;
        }
        for term in &r.terms {
            let (code, p) = term.record();
            t.extend([code, term.weight().to_bits()]);
            t.extend(p.iter().map(|v| v.to_bits()));
        }
        let th = &self.term;
        let m_hi = th.oob_alt_margin_m as f32;
        let m_lo = (th.oob_alt_margin_m - f64::from(m_hi)) as f32;
        t.extend([
            f32_round_down(th.oob_offset_m).to_bits(),
            m_hi.to_bits(),
            m_lo.to_bits(),
            f32_round_down(th.oob_climb_mps).to_bits(),
            th.landed_max_tilt_rad.to_bits(),
            f32_round_down(th.landed_max_offset_m).to_bits(),
        ]);
        debug_assert_eq!(t.len() as u32, thresh_at + TH_WORDS);
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consts_are_distinct_where_it_matters() {
        let s = wgsl_consts();
        assert!(s.contains("const T_HEADER: u32 = 22u;"));
        assert_eq!(s.lines().count(), TASK_CONSTS.len());
        assert_eq!(S_PREV_ACT, S_ACT + POLICY_ACT_DIM);
        assert_eq!(S_FIXED, S_PREV_ACT + POLICY_ACT_DIM);
        for (r, code) in [
            (sim_core::EndReason::Settled, REASON_SETTLED),
            (sim_core::EndReason::TippedOver, REASON_TIPPED_OVER),
            (sim_core::EndReason::LegFailure, REASON_LEG_FAILURE),
            (
                sim_core::EndReason::StructuralImpact,
                REASON_STRUCTURAL_IMPACT,
            ),
            (sim_core::EndReason::SettleTimeout, REASON_SETTLE_TIMEOUT),
        ] {
            assert_eq!(r.code(), code);
        }
    }
}
