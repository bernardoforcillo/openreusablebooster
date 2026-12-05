//! Software di volo di prova, finche' il crate `fsw` non esiste (Piano 2).

use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, SensorFrame, TimeNs};
use std::fmt;
use std::str::FromStr;

/// Comanda sempre `CommandFrame::SAFE` (motore spento).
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

/// Motore acceso a manetta costante, gimbal a 0.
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
        }
    }

    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::LandingBurn,
            fault_code: 0,
        }
    }
}

/// Scelta del FSW da riga di comando: `null` oppure `const:<throttle>` con
/// `throttle` finito in [0, 1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FswChoice {
    Null,
    Const(f64),
}

impl FswChoice {
    pub fn build(self) -> Box<dyn FlightComputer> {
        match self {
            Self::Null => Box::new(NullFsw),
            Self::Const(throttle) => Box::new(ConstantThrottleFsw { throttle }),
        }
    }
}

impl fmt::Display for FswChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null"),
            Self::Const(t) => write!(f, "const:{t}"),
        }
    }
}

impl FromStr for FswChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s == "null" {
            return Ok(Self::Null);
        }
        let Some(v) = s.strip_prefix("const:") else {
            return Err(format!("atteso 'null' o 'const:<throttle>', trovato '{s}'"));
        };
        let t: f64 = v
            .parse()
            .map_err(|_| format!("throttle non numerico: '{v}'"))?;
        if !(t.is_finite() && (0.0..=1.0).contains(&t)) {
            return Err(format!(
                "throttle deve essere finito in [0, 1], trovato {v}"
            ));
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
        for bad in [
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
    fn stubs_command() {
        let s = SensorFrame::default();
        assert_eq!(NullFsw.step(TimeNs(0), &s), CommandFrame::SAFE);
        assert_eq!(NullFsw.status().mode, FswMode::Coast);
        let mut c = FswChoice::Const(0.7).build();
        let cmd = c.step(TimeNs(5), &s);
        assert!(cmd.engine_on);
        assert_eq!(cmd.throttle, 0.7);
        assert_eq!((cmd.gimbal_pitch_rad, cmd.gimbal_yaw_rad), (0.0, 0.0));
        assert_eq!(c.status().fault_code, 0);
    }
}
