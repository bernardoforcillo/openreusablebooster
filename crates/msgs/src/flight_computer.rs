use crate::commands::CommandFrame;
use crate::sensors::SensorFrame;
use crate::time::TimeNs;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FswMode {
    #[default]
    Coast = 0,
    Ignition = 1,
    LandingBurn = 2,
    Touchdown = 3,
    Abort = 4,
    /// RTLS: coast after stage separation.
    Separation = 5,
    /// RTLS: RCS flip to the boostback attitude (vacuum branch).
    Flip = 6,
    /// RTLS: burn that moves the impact point back towards the target.
    Boostback = 7,
    /// RTLS: unpowered arc after the boostback.
    BallisticCoast = 8,
    /// RTLS: burn that limits the entry dynamic pressure and heating.
    EntryBurn = 9,
    /// RTLS: grid-fin steered descent before the landing burn.
    AeroDescent = 10,
}

impl FswMode {
    /// Stable numeric code (telemetry).
    pub const fn code(self) -> u32 {
        self as u8 as u32
    }
}

/// Mission flown by the flight software.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum MissionProfile {
    /// M1: landing burn from a descent over the pad.
    #[default]
    Landing = 0,
    /// M2: return to launch site from stage separation.
    Rtls = 1,
}

impl MissionProfile {
    /// Stable numeric code (telemetry): Landing 0, Rtls 1.
    pub const fn code(self) -> u32 {
        self as u8 as u32
    }
}

/// `fault_code` 0 means no fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FswStatus {
    pub mode: FswMode,
    pub fault_code: u32,
}

/// FSW navigation estimate, exposed to the simulator for telemetry only
/// (estimate vs. truth comparison): the simulator never uses it for the
/// physics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavEstimate {
    /// Time the estimate refers to.
    pub t: TimeNs,
    /// Estimated position in ECEF, m.
    pub pos_ecef: [f64; 3],
    /// Estimated Earth-relative velocity, ECEF axes, m/s.
    pub vel_ecef: [f64; 3],
    /// Estimated attitude: quaternion `[w, x, y, z]` rotating vectors from
    /// the body frame to ECEF.
    pub q_ecef_b: [f64; 4],
}

/// FSW diagnostic channel (telemetry only). Absent values are NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FswDebug {
    pub pos_sigma_m: f64,
    pub vel_sigma_mps: f64,
    pub att_sigma_rad: f64,
    /// `h_stop_design`: prediction used for ignition.
    pub h_stop_m: f64,
    pub k_cal: f64,
    pub thrust_ratio: f64,
    pub nav_rejects: u32,
    /// Current guidance target, pad ENU east and north, m.
    pub target_en_m: [f64; 2],
    /// Predicted impact point, pad ENU east and north, m.
    pub impact_en_m: [f64; 2],
    /// Predicted peak dynamic pressure of the coming descent, Pa.
    pub q_peak_pred_pa: f64,
    /// Velocity still to be gained by the current burn, m/s.
    pub dv_go_mps: f64,
    /// `true` once the vehicle is committed to the pad.
    pub committed: bool,
}

impl Default for FswDebug {
    fn default() -> Self {
        Self {
            pos_sigma_m: f64::NAN,
            vel_sigma_mps: f64::NAN,
            att_sigma_rad: f64::NAN,
            h_stop_m: f64::NAN,
            k_cal: f64::NAN,
            thrust_ratio: f64::NAN,
            nav_rejects: 0,
            target_en_m: [f64::NAN; 2],
            impact_en_m: [f64::NAN; 2],
            q_peak_pred_pa: f64::NAN,
            dv_go_mps: f64::NAN,
            committed: false,
        }
    }
}

pub trait FlightComputer {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame;
    fn status(&self) -> FswStatus;
    /// Latest navigation estimate, read by the simulator after each `step`.
    /// `None` (default) if the FSW does not estimate the state.
    fn estimate(&self) -> Option<NavEstimate> {
        None
    }
    /// Diagnostic channel, read by the simulator for telemetry.
    fn debug(&self) -> FswDebug {
        FswDebug::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fault;

    #[test]
    fn mode_codes_are_stable() {
        assert_eq!(
            [
                FswMode::Coast,
                FswMode::Ignition,
                FswMode::LandingBurn,
                FswMode::Touchdown,
                FswMode::Abort
            ]
            .map(FswMode::code),
            [0, 1, 2, 3, 4]
        );
        assert_eq!(
            FswStatus::default(),
            FswStatus {
                mode: FswMode::Coast,
                fault_code: 0
            }
        );
    }

    #[test]
    fn mode_codes_are_stable_including_m2() {
        assert_eq!(
            [
                FswMode::Separation,
                FswMode::Flip,
                FswMode::Boostback,
                FswMode::BallisticCoast,
                FswMode::EntryBurn,
                FswMode::AeroDescent
            ]
            .map(FswMode::code),
            [5, 6, 7, 8, 9, 10]
        );
    }

    #[test]
    fn fault_bits_are_unique_and_cover_16() {
        let mut acc = 0u32;
        for (b, name) in fault::ALL {
            assert!(b.is_power_of_two() && acc & b == 0 && !name.is_empty());
            acc |= b;
        }
        assert_eq!(acc, 0xFFFF);
        assert_eq!(fault::ALL.len(), 16);
        for (i, (_, a)) in fault::ALL.iter().enumerate() {
            for (_, b) in &fault::ALL[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(
            [
                fault::ENGINE_OUT,
                fault::RCS_FAULT,
                fault::FIN_FAULT,
                fault::BOOSTBACK_UNDERPERF,
                fault::PREDICTOR_DIVERGENCE
            ],
            [0x0800, 0x1000, 0x2000, 0x4000, 0x8000]
        );
    }

    #[test]
    fn mission_profile_codes() {
        assert_eq!(MissionProfile::Landing.code(), 0);
        assert_eq!(MissionProfile::Rtls.code(), 1);
        assert_eq!(MissionProfile::default(), MissionProfile::Landing);
    }

    #[test]
    fn debug_default_is_absent() {
        let d = FswDebug::default();
        assert!(d.pos_sigma_m.is_nan() && d.h_stop_m.is_nan() && d.thrust_ratio.is_nan());
        assert_eq!(d.nav_rejects, 0);
        assert!(d.target_en_m.iter().all(|x| x.is_nan()));
        assert!(d.impact_en_m.iter().all(|x| x.is_nan()));
        assert!(d.q_peak_pred_pa.is_nan() && d.dv_go_mps.is_nan());
        assert!(!d.committed);
    }
}
