//! Termination manager: end reasons, their priority and the landed verdict.
//!
//! Codes 1-6 equal `sim_core::EndReason::code()`; 7 (OutOfBounds) and 8
//! (NonFinite) exist only in ORB Lab. The priority order (plan Decision 3) is
//! NonFinite > the monitor's reason > OutOfBounds > Timeout. Timeout is the
//! only truncation. Propellant exhaustion is not a termination.
//!
//! `evaluate` reads one 32-float obs row and one 24-float signal row. With
//! `freeze_on_end` (Decision 11) the rows of an ended env hold its end-tick
//! state, so the verdict uses the end-tick tilt, foot offset and propellant.

use crate::config::TerminationConfig;
use orb_lab_gpu::layout;

const OBS_FLAGS: usize = layout::OBS_FLAGS as usize;
const SIG_POS: usize = layout::SIG_POS as usize;
const SIG_VEL: usize = layout::SIG_VEL as usize;
const SIG_TILT: usize = layout::SIG_TILT as usize;
const SIG_ALT: usize = layout::SIG_ALT as usize;
const SIG_FOOT_OFFSET: usize = layout::SIG_FOOT_OFFSET as usize;
const SIG_END_REASON: usize = layout::SIG_END_REASON as usize;
const SIG_TD_PROP: usize = layout::SIG_TD_PROP as usize;
const SIG_DIM: usize = layout::SIG_DIM as usize;

/// Why an episode ended (0 while it runs).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EndReason {
    Running = 0,
    Timeout = 1,
    Settled = 2,
    TippedOver = 3,
    LegFailure = 4,
    StructuralImpact = 5,
    SettleTimeout = 6,
    OutOfBounds = 7,
    NonFinite = 8,
}

impl EndReason {
    /// Every reason, in code order (`ALL[c].code() == c`).
    pub const ALL: [EndReason; 9] = [
        EndReason::Running,
        EndReason::Timeout,
        EndReason::Settled,
        EndReason::TippedOver,
        EndReason::LegFailure,
        EndReason::StructuralImpact,
        EndReason::SettleTimeout,
        EndReason::OutOfBounds,
        EndReason::NonFinite,
    ];

    pub const fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Option<EndReason> {
        EndReason::ALL.get(usize::from(code)).copied()
    }

    /// The variant name.
    pub const fn name(self) -> &'static str {
        match self {
            EndReason::Running => "Running",
            EndReason::Timeout => "Timeout",
            EndReason::Settled => "Settled",
            EndReason::TippedOver => "TippedOver",
            EndReason::LegFailure => "LegFailure",
            EndReason::StructuralImpact => "StructuralImpact",
            EndReason::SettleTimeout => "SettleTimeout",
            EndReason::OutOfBounds => "OutOfBounds",
            EndReason::NonFinite => "NonFinite",
        }
    }

    /// `true` only for Timeout: the episode was cut, not ended by the dynamics.
    pub const fn is_truncation(self) -> bool {
        matches!(self, EndReason::Timeout)
    }

    /// `true` for the reasons that pay the crash term: 3, 4, 5, 7 and 8.
    pub const fn is_crash(self) -> bool {
        matches!(
            self,
            EndReason::TippedOver
                | EndReason::LegFailure
                | EndReason::StructuralImpact
                | EndReason::OutOfBounds
                | EndReason::NonFinite
        )
    }
}

/// Per-env state the termination manager needs besides the rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermEnvState {
    /// `SIG_ALT` at the reset, m.
    pub alt0_m: f32,
    /// Policy steps taken in the current episode (this one included).
    pub steps: u32,
}

/// Result of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    pub reason: EndReason,
    /// The M1 verdict (`sim_runner::outcome::landed`); only ever `true` with Settled.
    pub landed: bool,
}

impl Outcome {
    /// A running env: no reason, not landed.
    pub const RUNNING: Outcome = Outcome {
        reason: EndReason::Running,
        landed: false,
    };
}

/// The monitor's latched reason (codes 2..=6), if any.
fn monitor_reason(code: f32) -> Option<EndReason> {
    if !(2.0..=6.0).contains(&code) {
        return None;
    }
    EndReason::from_code(code.round() as u8)
}

/// Termination of one env: `obs` is a row of 32 floats, `sig` a row of 24.
///
/// A row is NonFinite when `FLAG_NONFINITE` is set or any signal is
/// non-finite (the flag can lag a NaN that reached the signals).
pub fn evaluate(
    cfg: &TerminationConfig,
    max_steps: u32,
    st: &TermEnvState,
    obs: &[f32],
    sig: &[f32],
) -> Outcome {
    let sig = &sig[..SIG_DIM];
    // A NaN flag value casts to 0.
    let flags = obs[OBS_FLAGS] as u32;
    let reason = if flags & layout::FLAG_NONFINITE != 0 || sig.iter().any(|v| !v.is_finite()) {
        EndReason::NonFinite
    } else if let Some(r) = monitor_reason(sig[SIG_END_REASON]) {
        r
    } else if out_of_bounds(cfg, st, sig) {
        EndReason::OutOfBounds
    } else if st.steps >= max_steps {
        EndReason::Timeout
    } else {
        EndReason::Running
    };
    let landed = reason == EndReason::Settled && landed_verdict(cfg, flags, sig);
    Outcome { reason, landed }
}

/// Offset beyond `oob_offset_m`, altitude above `alt0 + oob_alt_margin_m`, or
/// climbing faster than `oob_climb_mps` (`up = (0, 0, 1)`).
fn out_of_bounds(cfg: &TerminationConfig, st: &TermEnvState, sig: &[f32]) -> bool {
    let offset = f64::from(sig[SIG_POS].hypot(sig[SIG_POS + 1]));
    let alt = f64::from(sig[SIG_ALT]);
    let climb = f64::from(sig[SIG_VEL + 2]);
    offset > cfg.oob_offset_m
        || alt > f64::from(st.alt0_m) + cfg.oob_alt_margin_m
        || climb > cfg.oob_climb_mps
}

/// `sim_runner::outcome::landed` on the end-tick rows: tilt strictly below
/// `landed_max_tilt_deg`, no failed leg, foot offset within
/// `landed_max_offset_m` and propellant left at touchdown. The tilt is
/// compared in f32 radians, the unit of `SIG_TILT`, so a tilt written as the
/// threshold angle itself is not below it.
fn landed_verdict(cfg: &TerminationConfig, flags: u32, sig: &[f32]) -> bool {
    let max_tilt_rad = cfg.landed_max_tilt_deg.to_radians() as f32;
    sig[SIG_TILT] < max_tilt_rad
        && flags & layout::FLAG_ANY_LEG_FAILED == 0
        && f64::from(sig[SIG_FOOT_OFFSET]) <= cfg.landed_max_offset_m
        && sig[SIG_TD_PROP] > 0.0
}
