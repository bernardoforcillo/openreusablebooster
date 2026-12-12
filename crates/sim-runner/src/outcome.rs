//! Landing success criteria and the classification of a campaign run. The M1
//! verdict is judged on the settled end state; the first-contact thresholds
//! remain as reported metrics.

use msgs::FswStatus;
use serde::Deserialize;
use sim_core::sim::{EndReason, EndState, Peaks, RunResult, TouchdownState};
use sim_models::faults::{FaultSpec, SensorId};

/// Landing tolerances. The first five are evaluated at the first ground
/// contact (of any foot or probe) and are reported metrics only; the verdict
/// uses `max_settled_tilt_deg` and `max_offset_m` on the end state. The
/// horizontal offset is the foot-plane centre's, the velocities, tilt and rate
/// are the vehicle's (Decision 8, amended by Piano 4).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tolerances {
    pub max_vertical_speed_mps: f64,
    pub max_horizontal_speed_mps: f64,
    pub max_tilt_deg: f64,
    /// Transverse angular rate `hypot(ω_y, ω_z)`, deg/s.
    pub max_rate_deg_s: f64,
    /// Horizontal distance from the pad, m.
    pub max_offset_m: f64,
    /// Tilt at the end of a settled run, deg (strict <).
    pub max_settled_tilt_deg: f64,
}

impl Tolerances {
    /// M1 tolerances, fixed before measuring (Decision 8).
    pub const M1: Tolerances = Tolerances {
        max_vertical_speed_mps: 3.0,
        max_horizontal_speed_mps: 1.5,
        max_tilt_deg: 5.0,
        max_rate_deg_s: 5.0,
        max_offset_m: 10.0,
        max_settled_tilt_deg: 10.0,
    };
}

/// The M1 verdict: `Settled`, end tilt < `max_settled_tilt_deg`, no failed
/// leg, end foot offset <= `max_offset_m`, propellant > 0 at first contact.
/// Written so that a NaN quantity always fails.
pub fn landed(r: &RunSummary, tol: &Tolerances) -> bool {
    let e = &r.end_state;
    r.end == EndReason::Settled
        && e.tilt_deg < tol.max_settled_tilt_deg
        && e.failed_legs == 0
        && e.foot_offset_m <= tol.max_offset_m
        && r.touchdown.as_ref().is_some_and(|td| td.prop_mass > 0.0)
}

/// `true` if every first-contact quantity is within `tol` and propellant is
/// left (reported metric, no longer the verdict). Written so that a NaN
/// quantity always fails.
pub fn first_contact_within(td: &TouchdownState, tol: &Tolerances) -> bool {
    let v = td.vel_enu;
    let rate = td.omega_b.y.hypot(td.omega_b.z).to_degrees();
    v.z.abs() <= tol.max_vertical_speed_mps
        && v.x.hypot(v.y) <= tol.max_horizontal_speed_mps
        && td.tilt_deg <= tol.max_tilt_deg
        && rate <= tol.max_rate_deg_s
        && td.horiz_offset_m <= tol.max_offset_m
        && td.prop_mass > 0.0
}

/// Outcome of a campaign run (Decision 10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Nominal run, touchdown within the tolerances.
    Landed,
    /// Active fault, abort at or after the onset with a fault code that
    /// includes a bit of the faulty target (`sensor_bits`).
    CorrectAbort,
    /// Nominal run that did not land within the tolerances (timeout included).
    Crash,
    /// Abort in a nominal run, or before the fault onset.
    FalseAbort,
    /// Active fault never followed by an abort with a fault code.
    MissedFault,
    /// Active fault, abort at or after the onset, but the fault code has no
    /// bit of the faulty target: the abort blames something else.
    WrongTargetAbort,
}

/// The part of a `RunResult` needed to classify it (no telemetry).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunSummary {
    pub end: EndReason,
    pub touchdown: Option<TouchdownState>,
    pub final_status: FswStatus,
    pub first_abort_t: Option<f64>,
    pub fault_onset_t: Option<f64>,
    pub end_state: EndState,
    /// Largest loads of the run.
    pub peaks: Peaks,
    /// Propellant at the first ground contact, kg (`None` without contact).
    pub prop_at_contact_kg: Option<f64>,
}

impl RunSummary {
    pub fn from_result(r: &RunResult) -> RunSummary {
        RunSummary {
            end: r.end,
            touchdown: r.touchdown,
            final_status: r.final_status,
            first_abort_t: r.first_abort_t,
            fault_onset_t: r.fault_onset_t,
            end_state: r.end_state,
            peaks: r.peaks,
            prop_at_contact_kg: r.touchdown.map(|td| td.prop_mass),
        }
    }
}

/// Classifies a run with the injected fault `fault` (the campaign's fault of
/// the run, `None` for a nominal run).
///
/// - No active fault (`fault_onset_t == None`, even if the scenario has a
///   fault that never started): an abort is a `FalseAbort`; otherwise the run
///   is `Landed` if it ended `Settled` and the first-contact state is within
///   `tol` (interim rule, Plan 4 Task 6), else `Crash` (timeout
///   included).
/// - Active fault: an abort before the onset is a `FalseAbort`; an abort at or
///   after the onset whose fault code includes a bit of the faulty target
///   (`sensor_bits`) is a `CorrectAbort`, one whose code is non-zero but has
///   no bit of the target is a `WrongTargetAbort`; anything else (no abort,
///   or an abort without a fault code) is a `MissedFault`. Without `fault`
///   the target is unknown and any non-zero code counts as isolated.
pub fn classify(r: &RunSummary, fault: Option<&FaultSpec>, tol: &Tolerances) -> Outcome {
    let code = r.final_status.fault_code;
    match (r.fault_onset_t, r.first_abort_t) {
        (None, Some(_)) => Outcome::FalseAbort,
        (None, None) if landed(r, tol) => Outcome::Landed,
        (None, None) => Outcome::Crash,
        (Some(onset), Some(t)) if t < onset => Outcome::FalseAbort,
        (Some(_), Some(_)) if code != 0 => {
            if fault.is_none_or(|f| code & sensor_bits(f) != 0) {
                Outcome::CorrectAbort
            } else {
                Outcome::WrongTargetAbort
            }
        }
        (Some(_), _) => Outcome::MissedFault,
    }
}

/// `fault_code` bits that can be raised by a fault on the target of `f`
/// (used for fault isolation): IMU `0x0013`, GNSS `0x0024`, radar `0x0048`,
/// thrust `0x0080`, engine out `0x0800`, RCS `0x1000`, grid fin `0x2000`.
pub fn sensor_bits(f: &FaultSpec) -> u32 {
    use msgs::fault::*;
    match f {
        FaultSpec::SensorStuck { sensor, .. } | FaultSpec::SensorNoise { sensor, .. } => {
            match sensor {
                SensorId::Imu => IMU_ACCEL_STUCK | IMU_GYRO_STUCK | IMU_NOISY,
                SensorId::Gnss => GNSS_STUCK | GNSS_NOISY,
                SensorId::Radar => RADAR_STUCK | RADAR_NOISY,
            }
        }
        FaultSpec::ThrustLoss { .. } => THRUST_DEFICIT,
        FaultSpec::EngineOut { .. } => ENGINE_OUT,
        FaultSpec::RcsStuckOff { .. } => RCS_FAULT,
        FaultSpec::FinStuck { .. } => FIN_FAULT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::FswMode;
    use nalgebra::Vector3;
    use sim_core::sim::EndState;

    fn good() -> TouchdownState {
        TouchdownState {
            t: 30.0,
            vel_enu: Vector3::new(0.5, -0.5, -2.0),
            tilt_deg: 1.0,
            horiz_offset_m: 3.0,
            prop_mass: 100.0,
            alt: 0.0,
            cg_alt: 13.0,
            omega_b: Vector3::new(0.3, 0.02, -0.02),
        }
    }

    #[test]
    fn m1_values() {
        let t = Tolerances::M1;
        assert_eq!(
            [
                t.max_vertical_speed_mps,
                t.max_horizontal_speed_mps,
                t.max_tilt_deg,
                t.max_rate_deg_s,
                t.max_offset_m,
                t.max_settled_tilt_deg
            ],
            [3.0, 1.5, 5.0, 5.0, 10.0, 10.0]
        );
    }

    #[test]
    fn each_tolerance_is_checked() {
        let tol = Tolerances::M1;
        assert!(first_contact_within(&good(), &tol));
        // Roll rate (omega_x) is not part of the criterion.
        let mut td = good();
        td.omega_b.x = 10.0;
        assert!(first_contact_within(&td, &tol));

        let rate = 5.1f64.to_radians() / 2f64.sqrt();
        let bad: [fn(&mut TouchdownState); 8] = [
            |t| t.vel_enu.z = -3.01,
            |t| t.vel_enu.x = 1.51,
            |t| t.tilt_deg = 5.01,
            |t| t.horiz_offset_m = 10.01,
            |t| t.prop_mass = 0.0,
            |t| t.vel_enu.z = f64::NAN,
            |t| t.tilt_deg = f64::NAN,
            |t| t.omega_b.y = f64::NAN,
        ];
        for (i, f) in bad.iter().enumerate() {
            let mut td = good();
            f(&mut td);
            assert!(!first_contact_within(&td, &tol), "case {i}");
        }
        let mut td = good();
        td.omega_b = Vector3::new(0.0, rate, rate);
        assert!(!first_contact_within(&td, &tol));
        td.omega_b = Vector3::new(0.0, 0.95 * rate, 0.95 * rate);
        assert!(first_contact_within(&td, &tol));
    }

    fn summary(
        td: Option<TouchdownState>,
        end: EndReason,
        first_abort_t: Option<f64>,
        fault_code: u32,
        fault_onset_t: Option<f64>,
    ) -> RunSummary {
        let mode = if first_abort_t.is_some() {
            FswMode::Abort
        } else {
            FswMode::LandingBurn
        };
        RunSummary {
            end,
            touchdown: td,
            final_status: FswStatus { mode, fault_code },
            first_abort_t,
            fault_onset_t,
            ..settled()
        }
    }

    fn settled() -> RunSummary {
        RunSummary {
            end: EndReason::Settled,
            touchdown: Some(good()),
            final_status: FswStatus {
                mode: FswMode::Touchdown,
                fault_code: 0,
            },
            first_abort_t: None,
            fault_onset_t: None,
            end_state: EndState {
                t: 40.0,
                tilt_deg: 1.0,
                foot_offset_m: 3.0,
                failed_legs: 0,
                ..EndState::default()
            },
            peaks: Peaks::default(),
            prop_at_contact_kg: Some(100.0),
        }
    }

    #[test]
    fn landed_requires_settled_upright_intact_near_pad() {
        let tol = Tolerances::M1;
        assert!(landed(&settled(), &tol));
        let bad: [fn(&mut RunSummary); 12] = [
            |r| r.end = EndReason::TippedOver,
            |r| r.end = EndReason::LegFailure,
            |r| r.end = EndReason::SettleTimeout,
            |r| r.end = EndReason::Timeout,
            |r| r.end_state.tilt_deg = 10.0,
            |r| r.end_state.tilt_deg = f64::NAN,
            |r| r.end_state.failed_legs = 0b0001,
            |r| r.end_state.foot_offset_m = 10.01,
            |r| r.end_state.foot_offset_m = f64::NAN,
            |r| r.touchdown = None,
            |r| r.touchdown.as_mut().unwrap().prop_mass = 0.0,
            |r| r.end = EndReason::StructuralImpact,
        ];
        for (i, f) in bad.iter().enumerate() {
            let mut r = settled();
            f(&mut r);
            assert!(!landed(&r, &tol), "case {i}");
        }
    }

    #[test]
    fn hard_first_contact_that_settles_is_landed() {
        let mut r = settled();
        r.touchdown.as_mut().unwrap().vel_enu.z = -4.0;
        assert!(!first_contact_within(
            r.touchdown.as_ref().unwrap(),
            &Tolerances::M1
        ));
        assert_eq!(classify(&r, None, &Tolerances::M1), Outcome::Landed);
    }

    #[test]
    fn timeout_after_contact_is_not_landed() {
        let mut r = settled();
        r.end = EndReason::Timeout;
        assert_eq!(classify(&r, None, &Tolerances::M1), Outcome::Crash);
    }

    #[test]
    fn classifier_table() {
        let tol = Tolerances::M1;
        let gnss = FaultSpec::SensorStuck {
            sensor: SensorId::Gnss,
            onset_s: 10.0,
        };
        let gc = EndReason::Settled;
        let mut hard = good();
        hard.vel_enu.z = -4.0;
        let cases = [
            // Nominal runs.
            (summary(Some(good()), gc, None, 0, None), Outcome::Landed),
            (
                summary(Some(good()), gc, Some(12.0), 0x0100, None),
                Outcome::FalseAbort,
            ),
            (
                summary(Some(hard), EndReason::TippedOver, None, 0, None),
                Outcome::Crash,
            ),
            (
                summary(None, EndReason::Timeout, None, 0, None),
                Outcome::Crash,
            ),
            // Active fault, onset at 10 s.
            (
                summary(Some(hard), gc, Some(10.3), 0x0004, Some(10.0)),
                Outcome::CorrectAbort,
            ),
            (
                summary(Some(hard), gc, Some(10.0), 0x0004, Some(10.0)),
                Outcome::CorrectAbort,
            ),
            (
                summary(Some(hard), gc, Some(9.9), 0x0004, Some(10.0)),
                Outcome::FalseAbort,
            ),
            (
                summary(Some(good()), gc, None, 0, Some(10.0)),
                Outcome::MissedFault,
            ),
            (
                summary(None, EndReason::Timeout, None, 0, Some(10.0)),
                Outcome::MissedFault,
            ),
        ];
        for (i, (s, want)) in cases.iter().enumerate() {
            let fault = s.fault_onset_t.map(|_| &gnss);
            assert_eq!(classify(s, fault, &tol), *want, "case {i}: {s:?}");
        }
    }

    #[test]
    fn abort_must_name_the_faulty_target() {
        use msgs::fault::*;
        let tol = Tolerances::M1;
        let gc = EndReason::Settled;
        let radar = FaultSpec::SensorNoise {
            sensor: SensorId::Radar,
            onset_s: 10.0,
            factor: 10.0,
        };
        let thrust = FaultSpec::ThrustLoss {
            onset_s: 10.0,
            factor: 0.5,
        };
        let cases = [
            // A target bit, alone or with others: isolated.
            (&radar, RADAR_NOISY, Outcome::CorrectAbort),
            (&radar, RADAR_STUCK | NAV_DIVERGENCE, Outcome::CorrectAbort),
            (
                &thrust,
                THRUST_DEFICIT | GUIDANCE_INFEASIBLE,
                Outcome::CorrectAbort,
            ),
            // Only unrelated bits: the abort blames another target.
            (&radar, GNSS_NOISY, Outcome::WrongTargetAbort),
            (
                &radar,
                SENSOR_TIMEOUT | NAV_DIVERGENCE,
                Outcome::WrongTargetAbort,
            ),
            (&thrust, GUIDANCE_INFEASIBLE, Outcome::WrongTargetAbort),
            // No code at all: still a missed fault.
            (&thrust, 0, Outcome::MissedFault),
        ];
        for (i, (fault, code, want)) in cases.into_iter().enumerate() {
            let s = summary(Some(good()), gc, Some(10.5), code, Some(10.0));
            assert_eq!(classify(&s, Some(fault), &tol), want, "case {i}");
        }
        // An abort before the onset stays a false abort whatever the bits.
        let s = summary(Some(good()), gc, Some(9.0), RADAR_NOISY, Some(10.0));
        assert_eq!(classify(&s, Some(&radar), &tol), Outcome::FalseAbort);
        // Unknown target: any code counts.
        let s = summary(Some(good()), gc, Some(10.5), GNSS_NOISY, Some(10.0));
        assert_eq!(classify(&s, None, &tol), Outcome::CorrectAbort);
    }

    #[test]
    fn actuator_faults_map_to_their_bits() {
        use msgs::fault::*;
        let onset_s = 10.0;
        let cases = [
            (FaultSpec::EngineOut { engine: 1, onset_s }, ENGINE_OUT),
            (FaultSpec::RcsStuckOff { onset_s }, RCS_FAULT),
            (FaultSpec::FinStuck { fin: 2, onset_s }, FIN_FAULT),
        ];
        for (f, bit) in cases {
            assert_eq!(sensor_bits(&f), bit, "{f:?}");
        }
        assert_eq!((ENGINE_OUT, RCS_FAULT, FIN_FAULT), (0x0800, 0x1000, 0x2000));
    }

    #[test]
    fn summary_from_result() {
        let r = RunResult {
            telemetry: Default::default(),
            end: EndReason::Settled,
            touchdown: Some(good()),
            final_status: FswStatus {
                mode: FswMode::Abort,
                fault_code: 0x0080,
            },
            first_abort_t: Some(14.5),
            fault_onset_t: Some(13.0),
            end_state: settled().end_state,
            peaks: Default::default(),
        };
        let s = RunSummary::from_result(&r);
        assert_eq!(
            s,
            summary(
                Some(good()),
                EndReason::Settled,
                Some(14.5),
                0x0080,
                Some(13.0)
            )
        );
        let thrust = FaultSpec::ThrustLoss {
            onset_s: 13.0,
            factor: 0.5,
        };
        assert_eq!(
            classify(&s, Some(&thrust), &Tolerances::M1),
            Outcome::CorrectAbort
        );
    }

    #[test]
    fn sensor_bits_cover_fault_codes() {
        use msgs::fault::*;
        use sim_models::faults::SensorId;
        let stuck = |sensor| FaultSpec::SensorStuck {
            sensor,
            onset_s: 1.0,
        };
        let noise = |sensor| FaultSpec::SensorNoise {
            sensor,
            onset_s: 1.0,
            factor: 10.0,
        };
        for (sensor, bits) in [
            (SensorId::Imu, 0x0013),
            (SensorId::Gnss, 0x0024),
            (SensorId::Radar, 0x0048),
        ] {
            assert_eq!(sensor_bits(&stuck(sensor)), bits);
            assert_eq!(sensor_bits(&noise(sensor)), bits);
        }
        assert_eq!(
            sensor_bits(&stuck(SensorId::Imu)),
            IMU_ACCEL_STUCK | IMU_GYRO_STUCK | IMU_NOISY
        );
        assert_eq!(
            sensor_bits(&FaultSpec::ThrustLoss {
                onset_s: 1.0,
                factor: 0.5
            }),
            THRUST_DEFICIT
        );
    }
}
