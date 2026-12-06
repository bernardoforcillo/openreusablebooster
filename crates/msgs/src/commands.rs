/// Landing gear command: stow or deploy the legs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum GearCommand {
    #[default]
    Stow = 0,
    Deploy = 1,
}

impl GearCommand {
    /// Stable numeric code for telemetry: Stow 0, Deploy 1.
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// Commands from the flight software to the engine, gimbal and landing gear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandFrame {
    pub engine_on: bool,
    pub throttle: f64,
    pub gimbal_pitch_rad: f64,
    pub gimbal_yaw_rad: f64,
    pub gear: GearCommand,
}

impl CommandFrame {
    /// Engine off, throttle 0, gimbal at zero.
    pub const SAFE: CommandFrame = CommandFrame {
        engine_on: false,
        throttle: 0.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
        gear: GearCommand::Stow,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gear_command_defaults_to_stow_with_stable_codes() {
        assert_eq!(GearCommand::default(), GearCommand::Stow);
        assert_eq!(CommandFrame::SAFE.gear, GearCommand::Stow);
        assert_eq!(
            [GearCommand::Stow.code(), GearCommand::Deploy.code()],
            [0, 1]
        );
    }

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn safe_command_is_engine_off() {
        assert!(!CommandFrame::SAFE.engine_on);
        assert_eq!(CommandFrame::SAFE.throttle, 0.0);
    }
}
