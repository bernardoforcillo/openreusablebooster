//! CPU twin of `monitor.wgsl`: the per-tick episode monitor, Piano 4's
//! `sim_core::contact::ContactMonitor` in integer ticks (Piano 5b
//! Decision 4).
//!
//! Nothing ends before the first tick with `FLAG_GROUND`. From then on, the
//! first reason that holds latches with its tick, in priority order:
//! LegFailure (4) > StructuralImpact (5) > TippedOver (3) > Settled (2) >
//! SettleTimeout (6). The codes are `sim_core::EndReason::code()`.

use crate::layout::{FLAG_ANY_LEG_FAILED, FLAG_GROUND, FLAG_STRUCTURAL, TICK_NONE};
use sim_core::EndReason;
use sim_core::contact::{
    SETTLE_HOLD_S, SETTLE_RATE_DEG_S, SETTLE_SPEED_MPS, SETTLE_TIMEOUT_S, TIP_OVER_DEG,
};

/// Monitor state of one env (`SU_FIRST_CONTACT`, `SU_STILL_SINCE`,
/// `SU_END_REASON`, `SU_END_TICK` on the GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorState {
    /// Tick of the first post-step state with `FLAG_GROUND`.
    pub first_contact_tick: u32,
    /// First tick of the current uninterrupted still run.
    pub still_since_tick: u32,
    /// 0 while running, else the latched `EndReason` code.
    pub end_reason: u32,
    /// Tick at which `end_reason` latched.
    pub end_tick: u32,
}

impl MonitorState {
    /// A fresh episode: no contact, not still, running.
    pub const NEW: MonitorState = MonitorState {
        first_contact_tick: TICK_NONE,
        still_since_tick: TICK_NONE,
        end_reason: 0,
        end_tick: TICK_NONE,
    };
}

/// The post-step quantities of one tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorInput {
    /// Tick number of the post-step state (`tick + 1`).
    pub tick_next: u32,
    /// Env flags after this tick's contact events.
    pub flags: u32,
    /// Angle between body x and the local up, rad.
    pub tilt_rad: f64,
    /// `|v|`, Earth-relative, m/s.
    pub speed_mps: f64,
    /// `|ω_b − earth_rate_body|`, rad/s.
    pub rate_rad_s: f64,
    /// This tick's thrust is `<= 0`.
    pub engine_off: bool,
}

/// The monitor times in ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorTicks {
    /// `round(SETTLE_HOLD_S·hz)`.
    pub hold: u32,
    /// `round(SETTLE_TIMEOUT_S·hz)`.
    pub timeout: u32,
}

impl MonitorTicks {
    pub fn new(physics_hz: u32) -> MonitorTicks {
        let hz = f64::from(physics_hz);
        // `as` saturates; a validated config gives small positive values.
        MonitorTicks {
            hold: (SETTLE_HOLD_S * hz).round() as u32,
            timeout: (SETTLE_TIMEOUT_S * hz).round() as u32,
        }
    }
}

/// Advances the monitor by one tick (skipped once a reason has latched):
/// - the first `FLAG_GROUND` tick sets `first_contact_tick`; nothing ends
///   before it;
/// - still ⇔ speed `< SETTLE_SPEED_MPS`, rate `< SETTLE_RATE_DEG_S` and the
///   engine off; `still_since_tick` is set on the first still tick and
///   cleared on any other;
/// - then, in priority order: `flags & FLAG_ANY_LEG_FAILED` (4),
///   `flags & FLAG_STRUCTURAL` (5), a non-finite tilt or one above
///   `TIP_OVER_DEG` (3), still for `hold` ticks (2), and
///   `tick_next − first_contact_tick >= timeout` (6).
pub fn monitor_update(s: &mut MonitorState, i: &MonitorInput, t: &MonitorTicks) {
    if s.end_reason != 0 {
        return;
    }
    if s.first_contact_tick == TICK_NONE {
        if i.flags & FLAG_GROUND == 0 {
            return;
        }
        s.first_contact_tick = i.tick_next;
    }
    let still = i.speed_mps < SETTLE_SPEED_MPS
        && i.rate_rad_s < SETTLE_RATE_DEG_S.to_radians()
        && i.engine_off;
    let settled = if still {
        if s.still_since_tick == TICK_NONE {
            s.still_since_tick = i.tick_next;
        }
        i.tick_next.wrapping_sub(s.still_since_tick) >= t.hold
    } else {
        s.still_since_tick = TICK_NONE;
        false
    };
    let reason = if i.flags & FLAG_ANY_LEG_FAILED != 0 {
        Some(EndReason::LegFailure)
    } else if i.flags & FLAG_STRUCTURAL != 0 {
        Some(EndReason::StructuralImpact)
    } else if !i.tilt_rad.is_finite() || i.tilt_rad > TIP_OVER_DEG.to_radians() {
        Some(EndReason::TippedOver)
    } else if settled {
        Some(EndReason::Settled)
    } else if i.tick_next.wrapping_sub(s.first_contact_tick) >= t.timeout {
        Some(EndReason::SettleTimeout)
    } else {
        None
    };
    if let Some(r) = reason {
        s.end_reason = r.code();
        s.end_tick = i.tick_next;
    }
}
