/// Commands from the flight software to the engine and gimbal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandFrame {
    pub engine_on: bool,
    pub throttle: f64,
    pub gimbal_pitch_rad: f64,
    pub gimbal_yaw_rad: f64,
}

impl CommandFrame {
    /// Engine off, throttle 0, gimbal at zero.
    pub const SAFE: CommandFrame = CommandFrame {
        engine_on: false,
        throttle: 0.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn safe_command_is_engine_off() {
        assert!(!CommandFrame::SAFE.engine_on);
        assert_eq!(CommandFrame::SAFE.throttle, 0.0);
    }
}
