//! Landing gear deploy logic.
//!
//! The legs deploy during the landing burn when the estimated foot-plane
//! height drops below [`GEAR_DEPLOY_MAX_H_M`] or the time-to-go below
//! [`GEAR_DEPLOY_MAX_TGO_S`] (spec defaults). Once the deploy command is
//! given it is latched: the FSW never stows again. Below
//! [`GEAR_NO_STOW_BELOW_M`] a gear report showing the legs out (from a
//! scenario that starts with the legs moving or deployed) also latches the
//! deploy: the legs are never stowed close to the ground. Above that height,
//! and before the burn, the command is `Stow`.
//!
//! `time_to_go` is the phase-B time-to-go of the lateral guidance
//! (`2h / (v_d + V_TD)`, constant deceleration down to `V_TD`). At the
//! 300 m gate the descent is already in the terminal phase, so the
//! altitude rule normally fires first; the time-to-go rule covers a fast,
//! low descent (an ignition late in the envelope) where 2 s of deploy time
//! must still fit before contact.

use crate::guidance::vertical::V_TD;
use msgs::{FswMode, GearCommand, GearReport};

/// Deploy when the estimated foot-plane height is below this value, m.
pub const GEAR_DEPLOY_MAX_H_M: f64 = 300.0;
/// ... or when the time-to-go is below this value, s.
pub const GEAR_DEPLOY_MAX_TGO_S: f64 = 8.0;
/// Below this height a gear already out is never stowed, m.
pub const GEAR_NO_STOW_BELOW_M: f64 = 500.0;

/// Time-to-go to the ground at constant deceleration from the descent
/// speed `v_d` to `V_TD`: `2 h / (v_d + V_TD)` for `h >= 0` and `v_d > 0`,
/// otherwise `+inf` (NaN inputs give `+inf`), s.
pub fn time_to_go(h: f64, v_d: f64) -> f64 {
    if h >= 0.0 && v_d > 0.0 {
        2.0 * h / (v_d + V_TD)
    } else {
        f64::INFINITY
    }
}

/// Latched gear deploy decision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GearLogic {
    latched: bool,
}

impl GearLogic {
    /// Gear stowed, nothing latched.
    pub const fn new() -> Self {
        GearLogic { latched: false }
    }

    /// Latches `Deploy` when (mode is `LandingBurn` or `Touchdown`) and
    /// (`h < 300 m` or `time_to_go < 8 s`), or when `h < 500 m` and the last
    /// report shows the gear out (`position > 0`). Once latched it never
    /// stows. Returns `Deploy` if latched, else `Stow`. `h` is the estimated
    /// foot-plane height, `v_d` the descent speed (positive down). Every
    /// comparison is false for NaN: NaN inputs never deploy.
    pub fn update(
        &mut self,
        mode: FswMode,
        h: f64,
        v_d: f64,
        report: Option<GearReport>,
    ) -> GearCommand {
        let landing = matches!(mode, FswMode::LandingBurn | FswMode::Touchdown);
        let gate = h < GEAR_DEPLOY_MAX_H_M || time_to_go(h, v_d) < GEAR_DEPLOY_MAX_TGO_S;
        let gear_out = report.is_some_and(|r| r.position > 0.0);
        if (landing && gate) || (h < GEAR_NO_STOW_BELOW_M && gear_out) {
            self.latched = true;
        }
        if self.latched {
            GearCommand::Deploy
        } else {
            GearCommand::Stow
        }
    }

    /// The deploy command is latched.
    pub fn deployed(&self) -> bool {
        self.latched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::{FswMode, GearCommand, GearReport};

    const OUT: GearReport = GearReport {
        position: 0.3,
        locked: false,
    };

    #[test]
    fn stays_stowed_high_in_coast() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Coast, 2000.0, 250.0, None),
            GearCommand::Stow
        );
        assert!(!g.deployed());
    }

    #[test]
    fn deploys_below_300_m_in_landing_burn() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 299.0, 5.0, None),
            GearCommand::Deploy
        );
        assert!(g.deployed());
        // tgo = 2 * 301 / 6 = 100 s.
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 301.0, 5.0, None),
            GearCommand::Stow
        );
    }

    #[test]
    fn deploys_when_time_to_go_below_8_s() {
        // tgo = 800 / 121 = 6.6 s.
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 400.0, 120.0, None),
            GearCommand::Deploy
        );
        // tgo = 800 / 91 = 8.79 s.
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 400.0, 90.0, None),
            GearCommand::Stow
        );
    }

    #[test]
    fn touchdown_mode_also_deploys() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Touchdown, 1.0, 0.0, None),
            GearCommand::Deploy
        );
    }

    #[test]
    fn coast_never_deploys_on_time_to_go() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Coast, 400.0, 120.0, None),
            GearCommand::Stow
        );
        // Nor on altitude alone.
        assert_eq!(
            g.update(FswMode::Coast, 250.0, 120.0, None),
            GearCommand::Stow
        );
        assert_eq!(
            g.update(FswMode::Ignition, 250.0, 120.0, None),
            GearCommand::Stow
        );
    }

    #[test]
    fn deploy_is_latched() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 200.0, 30.0, None),
            GearCommand::Deploy
        );
        assert_eq!(
            g.update(FswMode::Abort, 2000.0, 50.0, None),
            GearCommand::Deploy
        );
        assert_eq!(
            g.update(FswMode::Coast, 3000.0, 50.0, None),
            GearCommand::Deploy
        );
        assert!(g.deployed());
    }

    #[test]
    fn never_stows_below_500_m_when_gear_out() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Coast, 450.0, 50.0, Some(OUT)),
            GearCommand::Deploy
        );
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Coast, 600.0, 50.0, Some(OUT)),
            GearCommand::Stow
        );
        // A stowed report below 500 m does not deploy.
        let stowed = GearReport {
            position: 0.0,
            locked: false,
        };
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::Coast, 450.0, 50.0, Some(stowed)),
            GearCommand::Stow
        );
    }

    #[test]
    fn no_gear_report_still_deploys_on_altitude() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, 250.0, 40.0, None),
            GearCommand::Deploy
        );
    }

    #[test]
    fn nan_never_deploys() {
        let mut g = GearLogic::new();
        assert_eq!(
            g.update(FswMode::LandingBurn, f64::NAN, f64::NAN, None),
            GearCommand::Stow
        );
        let nan_report = GearReport {
            position: f64::NAN,
            locked: false,
        };
        assert_eq!(
            g.update(FswMode::Coast, 450.0, 50.0, Some(nan_report)),
            GearCommand::Stow
        );
        assert_eq!(time_to_go(f64::NAN, 1.0), f64::INFINITY);
        assert_eq!(time_to_go(1.0, f64::NAN), f64::INFINITY);
    }

    #[test]
    fn time_to_go_formula() {
        assert_eq!(time_to_go(100.0, 9.0), 20.0);
        assert_eq!(time_to_go(100.0, 0.0), f64::INFINITY);
        assert_eq!(time_to_go(100.0, -3.0), f64::INFINITY);
        assert_eq!(time_to_go(-1.0, 9.0), f64::INFINITY);
        assert_eq!(time_to_go(0.0, 9.0), 0.0);
    }
}
