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
}

impl FswMode {
    /// Stable numeric code (telemetry).
    pub const fn code(self) -> u32 {
        self as u8 as u32
    }
}

/// `fault_code` 0 means no fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FswStatus {
    pub mode: FswMode,
    pub fault_code: u16,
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
    fn fault_bits_are_distinct_powers_of_two() {
        let mut acc = 0u16;
        for (b, name) in fault::ALL {
            assert!(b.is_power_of_two() && acc & b == 0 && !name.is_empty());
            acc |= b;
        }
        assert_eq!(acc, 0x07FF);
    }

    #[test]
    fn debug_default_is_absent() {
        let d = FswDebug::default();
        assert!(d.pos_sigma_m.is_nan() && d.h_stop_m.is_nan() && d.thrust_ratio.is_nan());
        assert_eq!(d.nav_rejects, 0);
    }
}
