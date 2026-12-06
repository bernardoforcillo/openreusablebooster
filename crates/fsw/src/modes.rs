//! Flight mode manager.
//!
//! ```text
//! Coast ──(h_stop_design <= H_IGN, v_d > 20 m/s, nav healthy, no fault)──> Ignition
//! Ignition ──(thrust detected)──> LandingBurn
//! LandingBurn ──(contact, stopped near the ground, or rising below 5 m)──> Touchdown
//! any mode except Touchdown ──(fault_code != 0)──> Abort
//! ```
//!
//! In `LandingBurn` the transition to `Touchdown` is evaluated before the
//! fault rule: both cut the engine, and the contact transient (accelerometer
//! spike, radar below its minimum range) must not become an abort.
//! Touchdown and Abort are terminal (latched). There is no transition on the
//! estimated altitude alone (Decision 13): shutting down at a fixed estimated
//! height drops the vehicle by that height plus the navigation error.

use crate::guidance::predictor::H_IGN;
use msgs::FswMode;

/// Minimum descent speed for the ignition decision, m/s.
pub const IGNITION_MIN_V_D: f64 = 20.0;
/// Stop rule: descent speed below this value, m/s ...
pub const STOP_MAX_V_D: f64 = 0.2;
/// ... and estimated altitude below this value, m.
pub const STOP_MAX_H: f64 = 1.0;
/// Rising (`v_d < 0`) below this estimated altitude also ends the burn, m.
pub const RISING_MAX_H: f64 = 5.0;

/// Inputs of one mode update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeInputs {
    pub nav_healthy: bool,
    pub fault_code: u16,
    /// Estimated height of the base point (foot plane of the deployed
    /// landing gear) above the pad, m.
    pub h: f64,
    /// Estimated descent speed (positive downwards), m/s.
    pub v_d: f64,
    /// Stop altitude of the design ignition prediction, m.
    pub h_stop_design: f64,
    /// Measured specific force shows the engine is lit.
    pub thrust_detected: bool,
    /// Ground contact detected from the IMU (touchdown detector).
    pub contact: bool,
}

/// Mode state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeManager {
    mode: FswMode,
}

impl ModeManager {
    /// Starts in `Coast`.
    pub const fn new() -> Self {
        ModeManager {
            mode: FswMode::Coast,
        }
    }

    pub fn mode(&self) -> FswMode {
        self.mode
    }

    /// Applies at most one transition and returns the new mode. Comparisons
    /// are written so that NaN inputs never trigger a transition.
    pub fn update(&mut self, i: &ModeInputs) -> FswMode {
        use FswMode::{Abort, Coast, Ignition, LandingBurn, Touchdown};
        let landed = i.contact
            || (i.v_d < STOP_MAX_V_D && i.h < STOP_MAX_H)
            || (i.v_d < 0.0 && i.h < RISING_MAX_H);
        if self.mode == LandingBurn && landed {
            self.mode = Touchdown;
            return self.mode;
        }
        if i.fault_code != 0 && self.mode != Touchdown {
            self.mode = Abort;
            return self.mode;
        }
        self.mode = match self.mode {
            Coast
                if i.h_stop_design <= H_IGN
                    && i.v_d > IGNITION_MIN_V_D
                    && i.nav_healthy
                    && i.fault_code == 0 =>
            {
                Ignition
            }
            Ignition if i.thrust_detected => LandingBurn,
            m => m,
        };
        self.mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs() -> ModeInputs {
        ModeInputs {
            nav_healthy: true,
            fault_code: 0,
            h: 3000.0,
            v_d: 250.0,
            h_stop_design: 500.0,
            thrust_detected: false,
            contact: false,
        }
    }

    fn in_mode(target: FswMode) -> ModeManager {
        let mut m = ModeManager::new();
        let steps = [
            (
                FswMode::Ignition,
                ModeInputs {
                    h_stop_design: 0.0,
                    ..inputs()
                },
            ),
            (
                FswMode::LandingBurn,
                ModeInputs {
                    thrust_detected: true,
                    ..inputs()
                },
            ),
            (
                FswMode::Touchdown,
                ModeInputs {
                    h: 0.5,
                    v_d: 0.0,
                    ..inputs()
                },
            ),
        ];
        for (mode, i) in steps {
            if m.mode() == target {
                break;
            }
            assert_eq!(m.update(&i), mode);
        }
        assert_eq!(m.mode(), target);
        m
    }

    #[test]
    fn coast_waits_for_stop_altitude() {
        let cases: [(f64, f64, bool, FswMode); 4] = [
            (50.0, 250.0, true, FswMode::Coast),
            (10.0, 250.0, true, FswMode::Ignition),
            (10.0, 250.0, false, FswMode::Coast),
            (10.0, 15.0, true, FswMode::Coast),
        ];
        for (h_stop, v_d, healthy, expect) in cases {
            let mut m = ModeManager::new();
            let i = ModeInputs {
                h_stop_design: h_stop,
                v_d,
                nav_healthy: healthy,
                ..inputs()
            };
            assert_eq!(
                m.update(&i),
                expect,
                "h_stop {h_stop}, v_d {v_d}, {healthy}"
            );
            assert_eq!(m.mode(), expect);
        }
        // NaN prediction: no ignition.
        let mut m = ModeManager::new();
        let i = ModeInputs {
            h_stop_design: f64::NAN,
            ..inputs()
        };
        assert_eq!(m.update(&i), FswMode::Coast);
    }

    #[test]
    fn ignition_to_burn_on_thrust() {
        let mut m = in_mode(FswMode::Ignition);
        for _ in 0..100 {
            assert_eq!(m.update(&inputs()), FswMode::Ignition);
        }
        let i = ModeInputs {
            thrust_detected: true,
            ..inputs()
        };
        assert_eq!(m.update(&i), FswMode::LandingBurn);
    }

    #[test]
    fn burn_to_touchdown_only_when_stopped() {
        let cases: [(f64, f64, FswMode); 5] = [
            (0.2, 1.0, FswMode::LandingBurn),
            (0.8, 0.1, FswMode::Touchdown),
            (0.8, 1.0, FswMode::LandingBurn),
            (4.0, -0.1, FswMode::Touchdown),
            (6.0, -0.1, FswMode::LandingBurn),
        ];
        for (h, v_d, expect) in cases {
            let mut m = in_mode(FswMode::LandingBurn);
            let i = ModeInputs { h, v_d, ..inputs() };
            assert_eq!(m.update(&i), expect, "h {h}, v_d {v_d}");
        }
    }

    #[test]
    fn abort_is_latched_from_any_mode() {
        for start in [FswMode::Coast, FswMode::Ignition, FswMode::LandingBurn] {
            let mut m = in_mode(start);
            let i = ModeInputs {
                fault_code: 0x0080,
                ..inputs()
            };
            assert_eq!(m.update(&i), FswMode::Abort, "from {start:?}");
            // Even inputs that would otherwise trigger transitions.
            for i in [
                inputs(),
                ModeInputs {
                    h_stop_design: 0.0,
                    thrust_detected: true,
                    h: 0.5,
                    v_d: 0.0,
                    ..inputs()
                },
            ] {
                assert_eq!(m.update(&i), FswMode::Abort, "from {start:?}");
            }
        }
    }

    #[test]
    fn touchdown_is_terminal() {
        let mut m = in_mode(FswMode::Touchdown);
        let i = ModeInputs {
            fault_code: 0x0004,
            ..inputs()
        };
        assert_eq!(m.update(&i), FswMode::Touchdown);
        assert_eq!(m.update(&inputs()), FswMode::Touchdown);
    }

    #[test]
    fn burn_to_touchdown_on_contact() {
        let mut m = in_mode(FswMode::LandingBurn);
        let i = ModeInputs {
            h: 1.8,
            v_d: 1.0,
            contact: true,
            ..inputs()
        };
        assert_eq!(m.update(&i), FswMode::Touchdown);
    }

    #[test]
    fn touchdown_beats_a_fault_in_the_same_step() {
        let mut m = in_mode(FswMode::LandingBurn);
        let i = ModeInputs {
            h: 1.8,
            v_d: 1.0,
            contact: true,
            fault_code: 0x0010,
            ..inputs()
        };
        assert_eq!(m.update(&i), FswMode::Touchdown);
        assert_eq!(m.update(&i), FswMode::Touchdown);
        let f = ModeInputs {
            fault_code: 0x0010,
            ..inputs()
        };
        assert_eq!(m.update(&f), FswMode::Touchdown);
    }

    #[test]
    fn contact_outside_the_burn_is_ignored() {
        for start in [FswMode::Ignition, FswMode::Coast] {
            let mut m = in_mode(start);
            let i = ModeInputs {
                h: 1.8,
                v_d: 1.0,
                contact: true,
                ..inputs()
            };
            assert_eq!(m.update(&i), start, "from {start:?}");
        }
    }
}
