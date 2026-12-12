//! RTLS mode manager, divert rules and pad-commit gate.
//!
//! ```text
//! Separation ──(vacuum: coast done, nav healthy, q <= Q_FLIP_MAX)──> Flip
//! Separation ──(aero: coast done, nav healthy, rising, attitude and rate
//!               ready, miss > reach)──> Boostback (retrograde)
//! Separation ──(aero: coast done, nav healthy, descending or miss <= reach)──> BallisticCoast
//! Flip ──(attitude error <= BB_IGNITE_ERR)──> Boostback
//! Boostback ──(cutoff)──> BallisticCoast
//! BallisticCoast ──(entry_should_start, aoa error <= ENTRY_IGNITE_AOA_ERR)──> EntryBurn
//! BallisticCoast ──(descending, q >= Q_AERO, entry burn not needed or too low)──> AeroDescent
//! EntryBurn ──(entry_should_stop)──> AeroDescent
//! AeroDescent ──(M1 ignition rule, aoa >= IGN_MIN_AOA)──> Ignition
//! Ignition ──(thrust detected)──> LandingBurn
//! LandingBurn ──(contact, stopped near the ground, or rising below 5 m)──> Touchdown
//! any mode except Touchdown and Abort ──(NAV-class fault)──> Abort
//! ```
//!
//! At most one transition per update, and comparisons are written so that NaN
//! never passes one. As in M1, `LandingBurn` evaluates the Touchdown rule
//! before the fault rule. A non-NAV fault never changes the mode: it latches a
//! divert to the sea point (in `rtls.rs`, through [`divert_on_fault`] and
//! [`select_target`]) and the vehicle flies the same phases there.

use crate::guidance::predictor::H_IGN;
use crate::modes::{IGNITION_MIN_V_D, RISING_MAX_H, STOP_MAX_H, STOP_MAX_V_D};
use crate::rtls_consts::{
    AERO_BRANCH_ALT_M, BB_IGNITE_ERR_RAD, ENTRY_IGNITE_AOA_ERR_RAD, ENTRY_MIN_ALT_M,
    ENTRY_START_ALT_M, ENTRY_V_FLOOR_MPS, HEAT_ENTRY_START_W_M2, IGN_MIN_AOA_RAD,
    LAND_NEED_DV_MARGIN_MPS, LAND_NEED_V_CAP_MPS, LAND_NEED_VE_MPS, NAV_CLASS, Q_AERO_PA,
    Q_ENTRY_START_PA, Q_FLIP_MAX_PA, RETRO_OMEGA_MAX, SEP_COAST_S,
};
use msgs::FswMode;

/// Inputs of one RTLS mode update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtlsModeInputs {
    /// Time spent in the current mode, s.
    pub time_in_mode_s: f64,
    pub nav_healthy: bool,
    pub fault_code: u32,
    /// Branch latched at the first healthy Separation cycle ([`aero_branch`]).
    pub aero_branch: bool,
    /// Estimated altitude above the pad, m.
    pub altitude_m: f64,
    /// Estimated vertical speed (positive upwards), m/s.
    pub v_up: f64,
    /// Estimated height of the base point above the pad (M1 rules), m.
    pub h: f64,
    /// Estimated descent speed (positive downwards), m/s.
    pub v_d: f64,
    /// Stop altitude of the design ignition prediction, m.
    pub h_stop_design: f64,
    /// Measured specific force shows the landing engine is lit.
    pub thrust_detected: bool,
    /// Ground contact detected from the IMU.
    pub contact: bool,
    /// Attitude error to the current mode's target, rad.
    pub att_err_rad: f64,
    /// Body rate magnitude, rad/s.
    pub omega_rad_s: f64,
    /// Boostback cutoff reached (the boostback guidance decides).
    pub bb_cutoff: bool,
    /// Estimated dynamic pressure, Pa.
    pub q_pa: f64,
    /// Peak dynamic pressure of the unpowered prediction, Pa.
    pub q_peak_unpowered_pa: f64,
    /// Peak heating proxy of the unpowered prediction, W/m^2.
    pub heat_peak_unpowered: f64,
    /// Estimated air speed, m/s.
    pub speed_air: f64,
    /// Angle of attack (180 deg engine-first), rad.
    pub aoa_rad: f64,
    /// Horizontal miss of the predicted impact to the current target, m.
    pub miss_m: f64,
    /// Reach estimate, m.
    pub reach_m: f64,
}

/// RTLS mode state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtlsModeManager {
    mode: FswMode,
}

impl Default for RtlsModeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl RtlsModeManager {
    /// Starts in `Separation`.
    pub const fn new() -> Self {
        RtlsModeManager {
            mode: FswMode::Separation,
        }
    }

    pub fn mode(&self) -> FswMode {
        self.mode
    }

    /// Applies at most one transition and returns the new mode. NaN inputs
    /// never trigger a transition.
    pub fn update(&mut self, i: &RtlsModeInputs) -> FswMode {
        use FswMode::{
            Abort, AeroDescent, BallisticCoast, Boostback, EntryBurn, Flip, Ignition, LandingBurn,
            Separation, Touchdown,
        };
        if self.mode == LandingBurn && landed(i) {
            self.mode = Touchdown;
            return self.mode;
        }
        if is_nav_class(i.fault_code) && !matches!(self.mode, Touchdown | Abort) {
            self.mode = Abort;
            return self.mode;
        }
        let coast_done = i.time_in_mode_s >= SEP_COAST_S && i.nav_healthy;
        self.mode = match self.mode {
            Separation if coast_done && !i.aero_branch && i.q_pa <= Q_FLIP_MAX_PA => Flip,
            Separation
                if coast_done
                    && i.aero_branch
                    && i.v_up > 0.0
                    && i.att_err_rad <= BB_IGNITE_ERR_RAD
                    && i.omega_rad_s <= RETRO_OMEGA_MAX
                    && i.miss_m > i.reach_m =>
            {
                Boostback
            }
            Separation
                if coast_done && i.aero_branch && (i.v_up <= 0.0 || i.miss_m <= i.reach_m) =>
            {
                BallisticCoast
            }
            Flip if i.att_err_rad <= BB_IGNITE_ERR_RAD => Boostback,
            Boostback if i.bb_cutoff => BallisticCoast,
            BallisticCoast
                if entry_should_start(
                    i.altitude_m,
                    i.v_up,
                    i.q_peak_unpowered_pa,
                    i.heat_peak_unpowered,
                ) && i.att_err_rad <= ENTRY_IGNITE_AOA_ERR_RAD =>
            {
                EntryBurn
            }
            BallisticCoast
                if i.v_up < 0.0
                    && i.q_pa >= Q_AERO_PA
                    && (unpowered_peak_low(i.q_peak_unpowered_pa, i.heat_peak_unpowered)
                        || i.altitude_m < ENTRY_MIN_ALT_M) =>
            {
                AeroDescent
            }
            EntryBurn if entry_should_stop(i.speed_air) => AeroDescent,
            AeroDescent
                if i.h_stop_design <= H_IGN
                    && i.v_d > IGNITION_MIN_V_D
                    && i.nav_healthy
                    && i.aoa_rad >= IGN_MIN_AOA_RAD =>
            {
                Ignition
            }
            Ignition if i.thrust_detected => LandingBurn,
            m => m,
        };
        self.mode
    }
}

/// The M1 end-of-burn rule: contact, stopped near the ground, or rising low.
fn landed(i: &RtlsModeInputs) -> bool {
    i.contact || (i.v_d < STOP_MAX_V_D && i.h < STOP_MAX_H) || (i.v_d < 0.0 && i.h < RISING_MAX_H)
}

/// The unpowered prediction exceeds a start threshold of the entry burn.
fn unpowered_peak_high(q_peak_unpowered: f64, heat_peak_unpowered: f64) -> bool {
    q_peak_unpowered > Q_ENTRY_START_PA || heat_peak_unpowered > HEAT_ENTRY_START_W_M2
}

/// The unpowered prediction is at or below both start thresholds of the
/// entry burn. Not the negation of [`unpowered_peak_high`]: a NaN peak (a
/// failed or not yet run prediction) is neither high nor low, so it never
/// lets the coast skip the entry burn.
fn unpowered_peak_low(q_peak_unpowered: f64, heat_peak_unpowered: f64) -> bool {
    q_peak_unpowered <= Q_ENTRY_START_PA && heat_peak_unpowered <= HEAT_ENTRY_START_W_M2
}

/// A fault code with any navigation-class bit (`NAV_CLASS`): `Abort`.
pub fn is_nav_class(fault_code: u32) -> bool {
    fault_code & NAV_CLASS != 0
}

/// Descending, `ENTRY_MIN_ALT_M <= alt <= ENTRY_START_ALT_M`, and
/// (`q_peak_unpowered > Q_ENTRY_START_PA` or
/// `heat_peak_unpowered > HEAT_ENTRY_START_W_M2`).
pub fn entry_should_start(
    alt: f64,
    v_up: f64,
    q_peak_unpowered: f64,
    heat_peak_unpowered: f64,
) -> bool {
    v_up < 0.0
        && (ENTRY_MIN_ALT_M..=ENTRY_START_ALT_M).contains(&alt)
        && unpowered_peak_high(q_peak_unpowered, heat_peak_unpowered)
}

/// `speed_air <= ENTRY_V_FLOOR_MPS` (the only stop rule, modelled by
/// `EntryModel::flown()`).
pub fn entry_should_stop(speed_air: f64) -> bool {
    speed_air <= ENTRY_V_FLOOR_MPS
}

/// Aero branch at the first healthy Separation cycle:
/// `altitude_m < AERO_BRANCH_ALT_M` or `q_pa >= Q_AERO_PA`.
pub fn aero_branch(altitude_m: f64, q_pa: f64) -> bool {
    altitude_m < AERO_BRANCH_ALT_M || q_pa >= Q_AERO_PA
}

/// Inputs of the pad-commit gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommitInputs {
    pub mode: FswMode,
    /// Estimated vertical speed (positive upwards), m/s.
    pub v_up: f64,
    /// Estimated altitude above the pad, m.
    pub altitude_m: f64,
    /// Highest altitude of the commit window, m.
    pub commit_alt_m: f64,
    pub nav_healthy: bool,
    pub fault_code: u32,
    /// The targeting prediction is valid.
    pub pred_ok: bool,
    /// Low estimate of the propellant, `prop_est - 3 sigma_prop`, kg.
    pub prop_lo_kg: f64,
    /// Propellant need: [`land_need_kg`] plus the remaining entry-burn
    /// propellant of the targeting prediction while that burn is ahead or
    /// running, kg.
    pub need_kg: f64,
    /// Horizontal distance from the targeting impact to the pad origin, m.
    pub pad_miss_m: f64,
    /// Reach estimate, m.
    pub reach_m: f64,
}

/// Pad-commit gate. All of these must hold:
/// mode in {BallisticCoast, EntryBurn, AeroDescent}, descending, at or below
/// `commit_alt_m`, navigation healthy, no fault bit, a valid prediction,
/// `prop_lo_kg >= need_kg` and `pad_miss_m <= reach_m`. NaN in any f64 input
/// gives `false`. The caller latches the result; a later divert overrides it
/// through [`select_target`].
pub fn commit_ok(i: &CommitInputs) -> bool {
    use FswMode::{AeroDescent, BallisticCoast, EntryBurn};
    matches!(i.mode, BallisticCoast | EntryBurn | AeroDescent)
        && i.v_up < 0.0
        && i.altitude_m <= i.commit_alt_m
        && i.nav_healthy
        && i.fault_code == 0
        && i.pred_ok
        && i.prop_lo_kg >= i.need_kg
        && i.pad_miss_m <= i.reach_m
}

/// Landing propellant need, kg:
/// `mass (1 - exp(-(min(speed, LAND_NEED_V_CAP_MPS) + LAND_NEED_DV_MARGIN_MPS)
/// / LAND_NEED_VE_MPS))`. A NaN input gives NaN (and so no commit).
pub fn land_need_kg(mass: f64, speed: f64) -> f64 {
    // Written so that a NaN speed propagates (`f64::min` would drop it).
    let v = if speed > LAND_NEED_V_CAP_MPS {
        LAND_NEED_V_CAP_MPS
    } else {
        speed
    };
    mass * (1.0 - libm::exp(-(v + LAND_NEED_DV_MARGIN_MPS) / LAND_NEED_VE_MPS))
}

/// Target of the guidance, pad ENU m: the pad origin when committed and not
/// diverted, the sea point otherwise.
pub fn select_target(committed: bool, diverted: bool, sea_en: [f64; 2]) -> [f64; 2] {
    if committed && !diverted {
        [0.0, 0.0]
    } else {
        sea_en
    }
}

/// A non-NAV fault latches the divert only before landing ignition: true in
/// the RTLS pre-ignition modes (Separation to AeroDescent), false in
/// Ignition, LandingBurn, Touchdown and Abort (and in the M1 Coast, which the
/// RTLS profile never flies).
pub fn divert_on_fault(mode: FswMode) -> bool {
    use FswMode::{AeroDescent, BallisticCoast, Boostback, EntryBurn, Flip, Separation};
    matches!(
        mode,
        Separation | Flip | Boostback | BallisticCoast | EntryBurn | AeroDescent
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::FswMode;
    use msgs::FswMode::{
        Abort, AeroDescent, BallisticCoast, Boostback, Coast, EntryBurn, Flip, Ignition,
        LandingBurn, Separation, Touchdown,
    };
    use msgs::fault;

    const DEG: f64 = core::f64::consts::PI / 180.0;

    const ALL_MODES: [FswMode; 11] = [
        Coast,
        Ignition,
        LandingBurn,
        Touchdown,
        Abort,
        Separation,
        Flip,
        Boostback,
        BallisticCoast,
        EntryBurn,
        AeroDescent,
    ];

    /// Inputs that trigger no transition from any mode.
    fn quiet() -> RtlsModeInputs {
        RtlsModeInputs {
            time_in_mode_s: 0.0,
            nav_healthy: true,
            fault_code: 0,
            aero_branch: false,
            altitude_m: 70_000.0,
            v_up: 500.0,
            h: 70_000.0,
            v_d: -500.0,
            h_stop_design: 50_000.0,
            thrust_detected: false,
            contact: false,
            att_err_rad: 90.0 * DEG,
            omega_rad_s: 0.2,
            bb_cutoff: false,
            q_pa: 1000.0,
            q_peak_unpowered_pa: 10_000.0,
            heat_peak_unpowered: 10_000.0,
            speed_air: 2000.0,
            aoa_rad: 90.0 * DEG,
            miss_m: 50_000.0,
            reach_m: 1000.0,
        }
    }

    /// A manager forced into `mode` (test only).
    fn in_mode(mode: FswMode) -> RtlsModeManager {
        RtlsModeManager { mode }
    }

    /// Applies `i` once from `from` and returns the new mode.
    fn step(from: FswMode, i: &RtlsModeInputs) -> FswMode {
        let mut m = in_mode(from);
        let out = m.update(i);
        assert_eq!(out, m.mode());
        out
    }

    #[test]
    fn starts_in_separation_and_quiet_inputs_hold_every_mode() {
        assert_eq!(RtlsModeManager::new().mode(), Separation);
        assert_eq!(RtlsModeManager::default().mode(), Separation);
        for mode in ALL_MODES {
            assert_eq!(step(mode, &quiet()), mode, "{mode:?}");
        }
    }

    #[test]
    fn vacuum_separation_waits_for_low_q() {
        let base = RtlsModeInputs {
            time_in_mode_s: SEP_COAST_S,
            q_pa: Q_FLIP_MAX_PA,
            ..quiet()
        };
        assert_eq!(step(Separation, &base), Flip);
        let cases = [
            RtlsModeInputs {
                time_in_mode_s: SEP_COAST_S - 0.01,
                ..base
            },
            RtlsModeInputs {
                q_pa: Q_FLIP_MAX_PA + 1.0,
                ..base
            },
            RtlsModeInputs {
                nav_healthy: false,
                ..base
            },
        ];
        for i in cases {
            assert_eq!(step(Separation, &i), Separation, "{i:?}");
        }
        // The vacuum rule belongs to the vacuum branch only: the same inputs
        // on the aero branch (ascending, out of reach, attitude not ready)
        // stay in Separation.
        let aero = RtlsModeInputs {
            aero_branch: true,
            ..base
        };
        assert_eq!(step(Separation, &aero), Separation);
    }

    fn aero_sep() -> RtlsModeInputs {
        RtlsModeInputs {
            time_in_mode_s: SEP_COAST_S,
            aero_branch: true,
            altitude_m: 3000.0,
            v_up: 150.0,
            q_pa: 13_000.0,
            att_err_rad: BB_IGNITE_ERR_RAD,
            omega_rad_s: RETRO_OMEGA_MAX,
            miss_m: 2000.0,
            reach_m: 500.0,
            ..quiet()
        }
    }

    #[test]
    fn aero_separation_burns_retrograde_when_out_of_reach() {
        assert_eq!(step(Separation, &aero_sep()), Boostback);
        // Each condition alone holds Separation (out of reach and ascending,
        // so no coast either).
        let cases = [
            RtlsModeInputs {
                time_in_mode_s: SEP_COAST_S - 0.01,
                ..aero_sep()
            },
            RtlsModeInputs {
                nav_healthy: false,
                ..aero_sep()
            },
            RtlsModeInputs {
                att_err_rad: BB_IGNITE_ERR_RAD + 1e-6,
                ..aero_sep()
            },
            RtlsModeInputs {
                omega_rad_s: RETRO_OMEGA_MAX + 1e-6,
                ..aero_sep()
            },
        ];
        for i in cases {
            assert_eq!(step(Separation, &i), Separation, "{i:?}");
        }
        // The aero rule belongs to the aero branch only.
        let vac = RtlsModeInputs {
            aero_branch: false,
            ..aero_sep()
        };
        assert_eq!(step(Separation, &vac), Separation);
    }

    #[test]
    fn aero_separation_coasts_when_in_reach_or_descending() {
        let in_reach = RtlsModeInputs {
            miss_m: 500.0,
            ..aero_sep()
        };
        assert_eq!(step(Separation, &in_reach), BallisticCoast);
        // Descending: coast even when out of reach and the attitude is off.
        let descending = RtlsModeInputs {
            v_up: 0.0,
            att_err_rad: 60.0 * DEG,
            ..aero_sep()
        };
        assert_eq!(step(Separation, &descending), BallisticCoast);
        let descending = RtlsModeInputs {
            v_up: -10.0,
            ..aero_sep()
        };
        assert_eq!(step(Separation, &descending), BallisticCoast);
        // Not before the separation coast, nor with navigation unhealthy.
        for i in [
            RtlsModeInputs {
                time_in_mode_s: SEP_COAST_S - 0.01,
                ..in_reach
            },
            RtlsModeInputs {
                nav_healthy: false,
                ..in_reach
            },
        ] {
            assert_eq!(step(Separation, &i), Separation, "{i:?}");
        }
    }

    #[test]
    fn flip_needs_15deg() {
        let ok = RtlsModeInputs {
            att_err_rad: 15.0 * DEG,
            ..quiet()
        };
        assert_eq!(step(Flip, &ok), Boostback);
        let late = RtlsModeInputs {
            att_err_rad: 15.1 * DEG,
            ..quiet()
        };
        assert_eq!(step(Flip, &late), Flip);
    }

    #[test]
    fn boostback_ends_on_cutoff() {
        assert_eq!(step(Boostback, &quiet()), Boostback);
        let cut = RtlsModeInputs {
            bb_cutoff: true,
            ..quiet()
        };
        assert_eq!(step(Boostback, &cut), BallisticCoast);
    }

    fn coast_high_peak() -> RtlsModeInputs {
        RtlsModeInputs {
            altitude_m: 50_000.0,
            v_up: -800.0,
            q_pa: 500.0,
            att_err_rad: ENTRY_IGNITE_AOA_ERR_RAD,
            q_peak_unpowered_pa: Q_ENTRY_START_PA + 1.0,
            heat_peak_unpowered: 0.0,
            ..quiet()
        }
    }

    #[test]
    fn coast_to_entry_burn_uses_unpowered_peak() {
        assert_eq!(step(BallisticCoast, &coast_high_peak()), EntryBurn);
        // Heating alone also starts it.
        let heat = RtlsModeInputs {
            q_peak_unpowered_pa: 0.0,
            heat_peak_unpowered: HEAT_ENTRY_START_W_M2 + 1.0,
            ..coast_high_peak()
        };
        assert_eq!(step(BallisticCoast, &heat), EntryBurn);
        // The altitude window is inclusive.
        for alt in [ENTRY_MIN_ALT_M, ENTRY_START_ALT_M] {
            let i = RtlsModeInputs {
                altitude_m: alt,
                ..coast_high_peak()
            };
            assert_eq!(step(BallisticCoast, &i), EntryBurn, "{alt}");
        }
        // Held: attitude not ready, above the window, not descending, peaks
        // at the thresholds (the comparison is strict).
        let cases = [
            RtlsModeInputs {
                att_err_rad: ENTRY_IGNITE_AOA_ERR_RAD + 1e-6,
                ..coast_high_peak()
            },
            RtlsModeInputs {
                altitude_m: ENTRY_START_ALT_M + 1.0,
                ..coast_high_peak()
            },
            RtlsModeInputs {
                v_up: 0.0,
                ..coast_high_peak()
            },
            RtlsModeInputs {
                q_peak_unpowered_pa: Q_ENTRY_START_PA,
                heat_peak_unpowered: HEAT_ENTRY_START_W_M2,
                ..coast_high_peak()
            },
        ];
        for i in cases {
            assert_eq!(step(BallisticCoast, &i), BallisticCoast, "{i:?}");
        }
        // Below the window the burn is skipped: aero descent once q is high.
        let low = RtlsModeInputs {
            altitude_m: ENTRY_MIN_ALT_M - 1.0,
            q_pa: Q_AERO_PA,
            ..coast_high_peak()
        };
        assert_eq!(step(BallisticCoast, &low), AeroDescent);
        assert!(entry_should_start(40_000.0, -1.0, 9e4, 0.0));
        assert!(!entry_should_start(40_000.0, 1.0, 9e4, 0.0));
        assert!(!entry_should_start(24_000.0, -1.0, 9e4, 2e5));
    }

    #[test]
    fn coast_skips_entry_when_unpowered_peak_low() {
        let low_peak = RtlsModeInputs {
            altitude_m: 20_000.0,
            v_up: -300.0,
            q_pa: Q_AERO_PA,
            q_peak_unpowered_pa: Q_ENTRY_START_PA,
            heat_peak_unpowered: HEAT_ENTRY_START_W_M2,
            ..quiet()
        };
        assert_eq!(step(BallisticCoast, &low_peak), AeroDescent);
        // Low peak inside the entry window: aero descent as well.
        let in_window = RtlsModeInputs {
            altitude_m: 40_000.0,
            ..low_peak
        };
        assert_eq!(step(BallisticCoast, &in_window), AeroDescent);
        // A NaN peak (failed or not yet run prediction) inside the window is
        // not a low peak: hold the coast rather than skip the entry burn.
        for (q_peak, heat_peak) in [
            (f64::NAN, f64::NAN),
            (f64::NAN, HEAT_ENTRY_START_W_M2),
            (Q_ENTRY_START_PA, f64::NAN),
        ] {
            let i = RtlsModeInputs {
                q_peak_unpowered_pa: q_peak,
                heat_peak_unpowered: heat_peak,
                ..in_window
            };
            assert_eq!(step(BallisticCoast, &i), BallisticCoast, "{i:?}");
        }
        // Needs descent and q >= Q_AERO_PA.
        for i in [
            RtlsModeInputs {
                v_up: 0.0,
                ..low_peak
            },
            RtlsModeInputs {
                q_pa: Q_AERO_PA - 1.0,
                ..low_peak
            },
        ] {
            assert_eq!(step(BallisticCoast, &i), BallisticCoast, "{i:?}");
        }
        // High peak inside the window: wait for the entry burn, no descent.
        let high = RtlsModeInputs {
            q_peak_unpowered_pa: Q_ENTRY_START_PA + 1.0,
            att_err_rad: 90.0 * DEG,
            ..in_window
        };
        assert_eq!(step(BallisticCoast, &high), BallisticCoast);
    }

    #[test]
    fn entry_burn_ends_at_the_speed_floor() {
        let fast = RtlsModeInputs {
            speed_air: ENTRY_V_FLOOR_MPS + 1.0,
            ..quiet()
        };
        assert_eq!(step(EntryBurn, &fast), EntryBurn);
        let floor = RtlsModeInputs {
            speed_air: ENTRY_V_FLOOR_MPS,
            ..quiet()
        };
        assert_eq!(step(EntryBurn, &floor), AeroDescent);
        assert!(entry_should_stop(600.0));
        assert!(!entry_should_stop(701.0));
        assert!(!entry_should_stop(f64::NAN));
    }

    fn descent_ready() -> RtlsModeInputs {
        RtlsModeInputs {
            altitude_m: 2000.0,
            v_up: -250.0,
            h: 2000.0,
            v_d: 250.0,
            h_stop_design: crate::guidance::predictor::H_IGN,
            q_pa: 30_000.0,
            aoa_rad: IGN_MIN_AOA_RAD,
            speed_air: 250.0,
            ..quiet()
        }
    }

    #[test]
    fn aero_descent_ignites_engine_first_only() {
        assert_eq!(step(AeroDescent, &descent_ready()), Ignition);
        // A non-NAV fault does not block the (divert) landing ignition.
        let divert = RtlsModeInputs {
            fault_code: fault::ENGINE_OUT | fault::FIN_FAULT,
            ..descent_ready()
        };
        assert_eq!(step(AeroDescent, &divert), Ignition);
        let cases = [
            RtlsModeInputs {
                aoa_rad: IGN_MIN_AOA_RAD - 1e-6,
                ..descent_ready()
            },
            RtlsModeInputs {
                aoa_rad: 90.0 * DEG,
                ..descent_ready()
            },
            RtlsModeInputs {
                h_stop_design: crate::guidance::predictor::H_IGN + 1.0,
                ..descent_ready()
            },
            RtlsModeInputs {
                v_d: crate::modes::IGNITION_MIN_V_D,
                ..descent_ready()
            },
            RtlsModeInputs {
                nav_healthy: false,
                ..descent_ready()
            },
        ];
        for i in cases {
            assert_eq!(step(AeroDescent, &i), AeroDescent, "{i:?}");
        }
    }

    #[test]
    fn ignition_to_landing_burn() {
        assert_eq!(step(Ignition, &descent_ready()), Ignition);
        let lit = RtlsModeInputs {
            thrust_detected: true,
            ..descent_ready()
        };
        assert_eq!(step(Ignition, &lit), LandingBurn);
    }

    #[test]
    fn landing_burn_to_touchdown() {
        let cases: [(f64, f64, bool, FswMode); 6] = [
            (0.2, 1.0, false, LandingBurn),
            (0.8, 0.1, false, Touchdown),
            (0.8, 1.0, false, LandingBurn),
            (4.0, -0.1, false, Touchdown),
            (6.0, -0.1, false, LandingBurn),
            (1.8, 1.0, true, Touchdown),
        ];
        for (h, v_d, contact, expect) in cases {
            let i = RtlsModeInputs {
                h,
                v_d,
                contact,
                ..descent_ready()
            };
            assert_eq!(step(LandingBurn, &i), expect, "h {h}, v_d {v_d}");
        }
        // Touchdown is evaluated before the NAV-class abort, as in M1.
        let i = RtlsModeInputs {
            contact: true,
            fault_code: fault::IMU_NOISY,
            ..descent_ready()
        };
        assert_eq!(step(LandingBurn, &i), Touchdown);
    }

    #[test]
    fn aero_branch_rule() {
        assert!(aero_branch(3000.0, 13_000.0));
        assert!(!aero_branch(62_000.0, 230.0));
        assert!(aero_branch(30_000.0, 2500.0));
        // Each half alone.
        assert!(aero_branch(AERO_BRANCH_ALT_M - 1.0, 0.0));
        assert!(!aero_branch(AERO_BRANCH_ALT_M, Q_AERO_PA - 1.0));
        assert!(aero_branch(80_000.0, Q_AERO_PA));
        assert!(!aero_branch(f64::NAN, f64::NAN));
    }

    #[test]
    fn nan_inputs_never_transition() {
        let nan = f64::NAN;
        let i = RtlsModeInputs {
            time_in_mode_s: nan,
            altitude_m: nan,
            v_up: nan,
            h: nan,
            v_d: nan,
            h_stop_design: nan,
            att_err_rad: nan,
            omega_rad_s: nan,
            q_pa: nan,
            q_peak_unpowered_pa: nan,
            heat_peak_unpowered: nan,
            speed_air: nan,
            aoa_rad: nan,
            miss_m: nan,
            reach_m: nan,
            ..quiet()
        };
        for aero in [false, true] {
            for mode in ALL_MODES {
                let i = RtlsModeInputs {
                    aero_branch: aero,
                    ..i
                };
                assert_eq!(step(mode, &i), mode, "{mode:?}, aero {aero}");
            }
        }
        assert!(!entry_should_start(nan, -1.0, 9e4, 2e5));
        assert!(!entry_should_start(40_000.0, nan, 9e4, 2e5));
        assert!(!entry_should_start(40_000.0, -1.0, nan, nan));
    }

    /// Sets one f64 field of `i` to NaN by name.
    fn with_nan(i: RtlsModeInputs, field: &str) -> RtlsModeInputs {
        let mut i = i;
        let nan = f64::NAN;
        match field {
            "time_in_mode_s" => i.time_in_mode_s = nan,
            "altitude_m" => i.altitude_m = nan,
            "v_up" => i.v_up = nan,
            "h" => i.h = nan,
            "v_d" => i.v_d = nan,
            "h_stop_design" => i.h_stop_design = nan,
            "att_err_rad" => i.att_err_rad = nan,
            "omega_rad_s" => i.omega_rad_s = nan,
            "q_pa" => i.q_pa = nan,
            "q_peak_unpowered_pa" => i.q_peak_unpowered_pa = nan,
            "heat_peak_unpowered" => i.heat_peak_unpowered = nan,
            "speed_air" => i.speed_air = nan,
            "aoa_rad" => i.aoa_rad = nan,
            "miss_m" => i.miss_m = nan,
            "reach_m" => i.reach_m = nan,
            _ => panic!("unknown field {field}"),
        }
        i
    }

    #[test]
    fn single_nan_field_never_transitions() {
        // For each transition: a base that takes it, and the f64 fields its
        // rule depends on (none of them backed up by another true disjunct).
        // NaN in any one of them must hold the mode.
        let vacuum_flip = RtlsModeInputs {
            time_in_mode_s: SEP_COAST_S,
            q_pa: Q_FLIP_MAX_PA,
            ..quiet()
        };
        let aero_descending = RtlsModeInputs {
            v_up: -10.0,
            ..aero_sep()
        };
        let peak_low_in_window = RtlsModeInputs {
            altitude_m: 40_000.0,
            v_up: -300.0,
            q_pa: Q_AERO_PA,
            q_peak_unpowered_pa: Q_ENTRY_START_PA,
            heat_peak_unpowered: HEAT_ENTRY_START_W_M2,
            ..quiet()
        };
        let below_window = RtlsModeInputs {
            altitude_m: ENTRY_MIN_ALT_M - 1.0,
            q_pa: Q_AERO_PA,
            ..coast_high_peak()
        };
        let at_floor = RtlsModeInputs {
            speed_air: ENTRY_V_FLOOR_MPS,
            ..quiet()
        };
        let stopped = RtlsModeInputs {
            h: 0.8,
            v_d: 0.1,
            ..descent_ready()
        };
        let cases: [(FswMode, RtlsModeInputs, FswMode, &[&str]); 9] = [
            (Separation, vacuum_flip, Flip, &["time_in_mode_s", "q_pa"]),
            (
                Separation,
                aero_sep(),
                Boostback,
                &[
                    "time_in_mode_s",
                    "v_up",
                    "att_err_rad",
                    "omega_rad_s",
                    "miss_m",
                    "reach_m",
                ],
            ),
            (
                Separation,
                aero_descending,
                BallisticCoast,
                &["time_in_mode_s", "v_up"],
            ),
            (
                Flip,
                RtlsModeInputs {
                    att_err_rad: BB_IGNITE_ERR_RAD,
                    ..quiet()
                },
                Boostback,
                &["att_err_rad"],
            ),
            (
                BallisticCoast,
                coast_high_peak(),
                EntryBurn,
                &["altitude_m", "v_up", "q_peak_unpowered_pa", "att_err_rad"],
            ),
            (
                BallisticCoast,
                peak_low_in_window,
                AeroDescent,
                &["v_up", "q_pa", "q_peak_unpowered_pa", "heat_peak_unpowered"],
            ),
            (
                BallisticCoast,
                below_window,
                AeroDescent,
                &["altitude_m", "v_up", "q_pa"],
            ),
            (EntryBurn, at_floor, AeroDescent, &["speed_air"]),
            (
                AeroDescent,
                descent_ready(),
                Ignition,
                &["h_stop_design", "v_d", "aoa_rad"],
            ),
        ];
        for (from, base, to, fields) in cases {
            assert_eq!(step(from, &base), to, "{from:?} base");
            for field in fields {
                let i = with_nan(base, field);
                assert_eq!(step(from, &i), from, "{from:?}, NaN {field}");
            }
        }
        // Touchdown: NaN in either h or v_d holds the landing burn.
        assert_eq!(step(LandingBurn, &stopped), Touchdown);
        for field in ["h", "v_d"] {
            let i = with_nan(stopped, field);
            assert_eq!(step(LandingBurn, &i), LandingBurn, "NaN {field}");
        }
    }

    #[test]
    fn nav_lost_fault_aborts_from_any_mode() {
        let nav_bits = [
            fault::IMU_ACCEL_STUCK,
            fault::IMU_GYRO_STUCK,
            fault::IMU_NOISY,
            fault::NAV_DIVERGENCE,
            fault::SENSOR_TIMEOUT,
        ];
        for bit in nav_bits {
            assert!(is_nav_class(bit));
            // Mixed with a non-NAV bit it is still NAV class.
            assert!(is_nav_class(bit | fault::ENGINE_OUT));
            for mode in ALL_MODES {
                let i = RtlsModeInputs {
                    fault_code: bit,
                    ..quiet()
                };
                let expect = if mode == Touchdown { Touchdown } else { Abort };
                assert_eq!(step(mode, &i), expect, "{mode:?}, {bit:#x}");
            }
        }
        for (bit, _) in fault::ALL {
            assert_eq!(is_nav_class(bit), NAV_CLASS & bit != 0, "{bit:#x}");
        }
        assert!(!is_nav_class(0));
    }

    #[test]
    fn divert_fault_keeps_phase_and_sea_target() {
        let non_nav = fault::ALL
            .iter()
            .map(|&(b, _)| b)
            .filter(|&b| !is_nav_class(b));
        for bit in non_nav {
            for mode in ALL_MODES {
                let i = RtlsModeInputs {
                    fault_code: bit,
                    ..quiet()
                };
                assert_eq!(step(mode, &i), mode, "{mode:?}, {bit:#x}");
            }
        }
        let i = RtlsModeInputs {
            fault_code: fault::ENGINE_OUT,
            ..quiet()
        };
        for mode in [
            Separation,
            Boostback,
            BallisticCoast,
            EntryBurn,
            AeroDescent,
        ] {
            assert_eq!(step(mode, &i), mode, "{mode:?}");
        }
        let sea = [-8000.0, 1500.0];
        assert_eq!(select_target(true, true, sea), sea);
        assert_eq!(select_target(false, true, sea), sea);
        assert_eq!(select_target(false, false, sea), sea);
        assert_eq!(select_target(true, false, sea), [0.0, 0.0]);
    }

    #[test]
    fn divert_latches_only_before_ignition() {
        for mode in [
            Separation,
            Flip,
            Boostback,
            BallisticCoast,
            EntryBurn,
            AeroDescent,
        ] {
            assert!((5..=10).contains(&mode.code()), "{mode:?}");
            assert!(divert_on_fault(mode), "{mode:?}");
        }
        for mode in [Ignition, LandingBurn, Touchdown, Abort] {
            assert!(!divert_on_fault(mode), "{mode:?}");
        }
    }

    #[test]
    fn touchdown_and_abort_are_terminal() {
        // Inputs that would trigger a transition from many modes, plus a
        // NAV-class fault.
        let busy = RtlsModeInputs {
            time_in_mode_s: 100.0,
            fault_code: fault::IMU_NOISY,
            att_err_rad: 0.0,
            omega_rad_s: 0.0,
            bb_cutoff: true,
            thrust_detected: true,
            contact: true,
            q_pa: 0.0,
            ..descent_ready()
        };
        for mode in [Touchdown, Abort] {
            let mut m = in_mode(mode);
            for i in [quiet(), descent_ready(), busy] {
                assert_eq!(m.update(&i), mode, "{mode:?}");
            }
        }
    }

    fn commit_base() -> CommitInputs {
        CommitInputs {
            mode: BallisticCoast,
            v_up: -500.0,
            altitude_m: 40_000.0,
            commit_alt_m: 45_000.0,
            nav_healthy: true,
            fault_code: 0,
            pred_ok: true,
            prop_lo_kg: 8000.0,
            need_kg: 6000.0,
            pad_miss_m: 900.0,
            reach_m: 1000.0,
        }
    }

    #[test]
    fn commit_gate_rules() {
        let base = commit_base();
        assert!(commit_ok(&base));
        for mode in [BallisticCoast, EntryBurn, AeroDescent] {
            assert!(commit_ok(&CommitInputs { mode, ..base }), "{mode:?}");
        }
        // Boundaries are inclusive.
        assert!(commit_ok(&CommitInputs {
            altitude_m: base.commit_alt_m,
            prop_lo_kg: base.need_kg,
            pad_miss_m: base.reach_m,
            ..base
        }));
        // Each wrong mode.
        for mode in [
            Coast,
            Ignition,
            LandingBurn,
            Touchdown,
            Abort,
            Separation,
            Flip,
            Boostback,
        ] {
            assert!(!commit_ok(&CommitInputs { mode, ..base }), "{mode:?}");
        }
        let nan = f64::NAN;
        let failing = [
            CommitInputs { v_up: 0.0, ..base },
            CommitInputs { v_up: 10.0, ..base },
            CommitInputs {
                altitude_m: base.commit_alt_m + 1.0,
                ..base
            },
            CommitInputs {
                nav_healthy: false,
                ..base
            },
            CommitInputs {
                pred_ok: false,
                ..base
            },
            CommitInputs {
                prop_lo_kg: base.need_kg - 1.0,
                ..base
            },
            CommitInputs {
                pad_miss_m: base.reach_m + 1.0,
                ..base
            },
            CommitInputs { v_up: nan, ..base },
            CommitInputs {
                altitude_m: nan,
                ..base
            },
            CommitInputs {
                commit_alt_m: nan,
                ..base
            },
            CommitInputs {
                prop_lo_kg: nan,
                ..base
            },
            CommitInputs {
                need_kg: nan,
                ..base
            },
            CommitInputs {
                pad_miss_m: nan,
                ..base
            },
            CommitInputs {
                reach_m: nan,
                ..base
            },
        ];
        for i in failing {
            assert!(!commit_ok(&i), "{i:?}");
        }
        // Any fault bit, NAV class or not.
        for (bit, _) in fault::ALL {
            assert!(
                !commit_ok(&CommitInputs {
                    fault_code: bit,
                    ..base
                }),
                "{bit:#x}"
            );
        }
    }

    #[test]
    fn land_need_values() {
        let want = 30e3 * (1.0 - libm::exp(-340.0 / 2746.0));
        let got = land_need_kg(30e3, 400.0);
        assert!((got - 3494.0).abs() <= 1.0, "{got}");
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        // Below the cap the speed counts in full.
        let slow = land_need_kg(30e3, 100.0);
        assert!((slow - 30e3 * (1.0 - libm::exp(-140.0 / 2746.0))).abs() < 1e-9);
        // The cap is exact at 300 m/s.
        assert_eq!(land_need_kg(30e3, 300.0), land_need_kg(30e3, 1e4));
        assert!(land_need_kg(30e3, f64::NAN).is_nan());
        assert!(land_need_kg(f64::NAN, 100.0).is_nan());
    }
}
