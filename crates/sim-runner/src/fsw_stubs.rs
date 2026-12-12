//! Test flight software and the command-line choice of the flight software.

use crate::wiring::fsw_config;
use fsw::GncFsw;
use fsw::config::LateralLaw;
use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, GearCommand, SensorFrame, TimeNs};
use sim_core::sim::Simulation;
use sim_models::vehicle::VehicleConfig;
use std::fmt;
use std::str::FromStr;

/// Always commands `CommandFrame::SAFE` (engine off).
#[derive(Debug, Clone, Copy, Default)]
pub struct NullFsw;

impl FlightComputer for NullFsw {
    fn step(&mut self, _t: TimeNs, _sensors: &SensorFrame) -> CommandFrame {
        CommandFrame::SAFE
    }

    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

/// Engine on at constant throttle, gimbal at 0.
#[derive(Debug, Clone, Copy)]
pub struct ConstantThrottleFsw {
    pub throttle: f64,
}

impl FlightComputer for ConstantThrottleFsw {
    fn step(&mut self, _t: TimeNs, _sensors: &SensorFrame) -> CommandFrame {
        CommandFrame {
            engine_on: true,
            throttle: self.throttle,
            gimbal_pitch_rad: 0.0,
            gimbal_yaw_rad: 0.0,
            gear: GearCommand::Stow,
            ..CommandFrame::SAFE
        }
    }

    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::LandingBurn,
            fault_code: 0,
        }
    }
}

/// Flight software chosen on the command line: `null`, `const:<throttle>`
/// with `throttle` finite in [0, 1], `gnc` (cascade lateral law) or
/// `gnc:zem_zev`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FswChoice {
    Null,
    Const(f64),
    /// The complete flight software with the given lateral law.
    Gnc(LateralLaw),
}

impl FswChoice {
    /// Builds the flight software for `sim`; `gnc` loads its boot
    /// configuration from the vehicle and the scenario.
    pub fn build(
        self,
        vehicle: &VehicleConfig,
        sim: &Simulation,
    ) -> Result<Box<dyn FlightComputer>, String> {
        Ok(match self {
            Self::Null => Box::new(NullFsw),
            Self::Const(throttle) => Box::new(ConstantThrottleFsw { throttle }),
            Self::Gnc(law) => Box::new(GncFsw::new(fsw_config(vehicle, sim, law)?)),
        })
    }
}

impl fmt::Display for FswChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null"),
            Self::Const(t) => write!(f, "const:{t}"),
            Self::Gnc(LateralLaw::Cascade) => write!(f, "gnc"),
            Self::Gnc(LateralLaw::ZemZev) => write!(f, "gnc:zem_zev"),
        }
    }
}

impl FromStr for FswChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "null" => return Ok(Self::Null),
            "gnc" => return Ok(Self::Gnc(LateralLaw::Cascade)),
            "gnc:zem_zev" => return Ok(Self::Gnc(LateralLaw::ZemZev)),
            _ => {}
        }
        let Some(v) = s.strip_prefix("const:") else {
            return Err(format!(
                "expected 'null', 'const:<throttle>', 'gnc' or 'gnc:zem_zev', found '{s}'"
            ));
        };
        let t: f64 = v
            .parse()
            .map_err(|_| format!("non-numeric throttle: '{v}'"))?;
        if !(t.is_finite() && (0.0..=1.0).contains(&t)) {
            return Err(format!("throttle must be finite in [0, 1], found {v}"));
        }
        Ok(Self::Const(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_choices() {
        assert_eq!("null".parse::<FswChoice>(), Ok(FswChoice::Null));
        assert_eq!("const:1.0".parse::<FswChoice>(), Ok(FswChoice::Const(1.0)));
        assert_eq!("const:0".parse::<FswChoice>(), Ok(FswChoice::Const(0.0)));
        assert_eq!("const:0.5".parse::<FswChoice>(), Ok(FswChoice::Const(0.5)));
        assert_eq!(
            "gnc".parse::<FswChoice>(),
            Ok(FswChoice::Gnc(LateralLaw::Cascade))
        );
        assert_eq!(
            "gnc:zem_zev".parse::<FswChoice>(),
            Ok(FswChoice::Gnc(LateralLaw::ZemZev))
        );
        for bad in [
            "gnc:",
            "gnc:cascade",
            "gnc:zemzev",
            "GNC",
            "",
            "Null",
            "const",
            "const:",
            "const:x",
            "const:NaN",
            "const:inf",
            "const:1.01",
            "const:-0.1",
            "const: 0.5",
        ] {
            assert!(bad.parse::<FswChoice>().is_err(), "{bad}");
        }
    }

    #[test]
    fn display_is_symmetric() {
        for c in [
            FswChoice::Null,
            FswChoice::Const(0.7),
            FswChoice::Gnc(LateralLaw::Cascade),
            FswChoice::Gnc(LateralLaw::ZemZev),
        ] {
            assert_eq!(c.to_string().parse::<FswChoice>(), Ok(c), "{c}");
        }
        assert_eq!(FswChoice::Gnc(LateralLaw::Cascade).to_string(), "gnc");
        assert_eq!(
            FswChoice::Gnc(LateralLaw::ZemZev).to_string(),
            "gnc:zem_zev"
        );
    }

    #[test]
    fn stubs_command() {
        let s = SensorFrame::default();
        assert_eq!(NullFsw.step(TimeNs(0), &s), CommandFrame::SAFE);
        assert_eq!(NullFsw.status().mode, FswMode::Coast);
        let mut c: Box<dyn FlightComputer> = Box::new(ConstantThrottleFsw { throttle: 0.7 });
        let cmd = c.step(TimeNs(5), &s);
        assert!(cmd.engine_on);
        assert_eq!(cmd.throttle, 0.7);
        assert_eq!((cmd.gimbal_pitch_rad, cmd.gimbal_yaw_rad), (0.0, 0.0));
        assert_eq!(c.status().fault_code, 0);
    }
}
