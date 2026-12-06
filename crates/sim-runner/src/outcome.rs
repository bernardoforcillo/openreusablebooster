//! Landing success criteria, judged on the true state at ground contact, and
//! the classification of a campaign run.

use msgs::FswStatus;
use serde::Deserialize;
use sim_core::sim::{EndReason, RunResult, TouchdownState};
use sim_models::faults::{FaultSpec, SensorId};

/// Touchdown tolerances, all evaluated at ground contact of the base point
/// (nozzle exit plane); the horizontal offset is the base point's, the
/// velocities, tilt and rate are the vehicle's (Decision 8, amended).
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
}

impl Tolerances {
    /// M1 tolerances, fixed before measuring (Decision 8).
    pub const M1: Tolerances = Tolerances {
        max_vertical_speed_mps: 3.0,
        max_horizontal_speed_mps: 1.5,
        max_tilt_deg: 5.0,
        max_rate_deg_s: 5.0,
        max_offset_m: 10.0,
    };
}

/// `true` if every touchdown quantity is within `tol` and propellant is left.
/// Written so that a NaN quantity always fails.
pub fn landed_within(td: &TouchdownState, tol: &Tolerances) -> bool {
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
    /// Active fault, abort with a fault code at or after the onset.
    CorrectAbort,
    /// Nominal run that did not land within the tolerances (timeout included).
    Crash,
    /// Abort in a nominal run, or before the fault onset.
    FalseAbort,
    /// Active fault never followed by a correct abort.
    MissedFault,
}

/// The part of a `RunResult` needed to classify it (no telemetry).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunSummary {
    pub end: EndReason,
    pub touchdown: Option<TouchdownState>,
    pub final_status: FswStatus,
    pub first_abort_t: Option<f64>,
    pub fault_onset_t: Option<f64>,
}

impl RunSummary {
    pub fn from_result(r: &RunResult) -> RunSummary {
        RunSummary {
            end: r.end,
            touchdown: r.touchdown,
            final_status: r.final_status,
            first_abort_t: r.first_abort_t,
            fault_onset_t: r.fault_onset_t,
        }
    }
}

/// Classifies a run.
///
/// - No active fault (`fault_onset_t == None`, even if the scenario has a
///   fault that never started): an abort is a `FalseAbort`; otherwise the run
///   is `Landed` if the touchdown is within `tol`, else `Crash` (timeout
///   included).
/// - Active fault: an abort before the onset is a `FalseAbort`; an abort at or
///   after the onset with a fault code is a `CorrectAbort`; anything else
///   (no abort, or an abort without a fault code) is a `MissedFault`.
pub fn classify(r: &RunSummary, tol: &Tolerances) -> Outcome {
    match (r.fault_onset_t, r.first_abort_t) {
        (None, Some(_)) => Outcome::FalseAbort,
        (None, None) => match &r.touchdown {
            Some(td) if r.end == EndReason::GroundContact && landed_within(td, tol) => {
                Outcome::Landed
            }
            _ => Outcome::Crash,
        },
        (Some(onset), Some(t)) if t < onset => Outcome::FalseAbort,
        (Some(_), Some(_)) if r.final_status.fault_code != 0 => Outcome::CorrectAbort,
        (Some(_), _) => Outcome::MissedFault,
    }
}

/// `fault_code` bits that can be raised by a fault on the target of `f`
/// (used for fault isolation): IMU `0x0013`, GNSS `0x0024`, radar `0x0048`,
/// thrust `0x0080`.
pub fn sensor_bits(f: &FaultSpec) -> u16 {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::FswMode;
    use nalgebra::Vector3;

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
                t.max_offset_m
            ],
            [3.0, 1.5, 5.0, 5.0, 10.0]
        );
    }

    #[test]
    fn each_tolerance_is_checked() {
        let tol = Tolerances::M1;
        assert!(landed_within(&good(), &tol));
        // Roll rate (omega_x) is not part of the criterion.
        let mut td = good();
        td.omega_b.x = 10.0;
        assert!(landed_within(&td, &tol));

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
            assert!(!landed_within(&td, &tol), "case {i}");
        }
        let mut td = good();
        td.omega_b = Vector3::new(0.0, rate, rate);
        assert!(!landed_within(&td, &tol));
        td.omega_b = Vector3::new(0.0, 0.95 * rate, 0.95 * rate);
        assert!(landed_within(&td, &tol));
    }

    fn summary(
        td: Option<TouchdownState>,
        end: EndReason,
        first_abort_t: Option<f64>,
        fault_code: u16,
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
        }
    }

    #[test]
    fn classifier_table() {
        let tol = Tolerances::M1;
        let gc = EndReason::GroundContact;
        let mut hard = good();
        hard.vel_enu.z = -4.0;
        let cases = [
            // Nominal runs.
            (summary(Some(good()), gc, None, 0, None), Outcome::Landed),
            (
                summary(Some(good()), gc, Some(12.0), 0x0100, None),
                Outcome::FalseAbort,
            ),
            (summary(Some(hard), gc, None, 0, None), Outcome::Crash),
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
            assert_eq!(classify(s, &tol), *want, "case {i}: {s:?}");
        }
    }

    #[test]
    fn summary_from_result() {
        let r = RunResult {
            telemetry: Default::default(),
            end: EndReason::GroundContact,
            touchdown: Some(good()),
            final_status: FswStatus {
                mode: FswMode::Abort,
                fault_code: 0x0080,
            },
            first_abort_t: Some(14.5),
            fault_onset_t: Some(13.0),
        };
        let s = RunSummary::from_result(&r);
        assert_eq!(
            s,
            summary(
                Some(good()),
                EndReason::GroundContact,
                Some(14.5),
                0x0080,
                Some(13.0)
            )
        );
        assert_eq!(classify(&s, &Tolerances::M1), Outcome::CorrectAbort);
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
