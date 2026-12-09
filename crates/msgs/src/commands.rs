/// Size of the engine bitmask: room for clusters of up to 16 engines.
pub const MAX_ENGINES: usize = 16;
/// Size of the RCS thruster bitmask.
pub const MAX_RCS_THRUSTERS: usize = 8;
/// Grid fins, at body azimuths 0, 90, 180 and 270 deg.
pub const N_GRID_FINS: usize = 4;
/// Engine set with only engine 0 (centre, gimballed): the M1 vehicle.
pub const ENGINE_MASK_CENTRE: u16 = 0x001;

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

/// Commands from the flight software to the engines, gimbal, landing gear,
/// RCS and grid fins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommandFrame {
    pub engine_on: bool,
    pub throttle: f64,
    pub gimbal_pitch_rad: f64,
    pub gimbal_yaw_rad: f64,
    pub gear: GearCommand,
    /// Bit i: engine i lit when `engine_on` (0 = centre, gimballed). Shared throttle.
    pub engine_mask: u16,
    /// Bit j: RCS thruster j on for this cycle.
    pub rcs_mask: u8,
    /// Grid-fin deploy request (deploy-only latch in the vehicle).
    pub fins_deploy: bool,
    /// Fin deflections, rad, fin i at body azimuth 90*i deg.
    pub fin_deflection_rad: [f64; N_GRID_FINS],
}

impl CommandFrame {
    /// Engine off, throttle 0, gimbal at zero, centre engine selected, RCS
    /// off, fins stowed at zero deflection.
    pub const SAFE: CommandFrame = CommandFrame {
        engine_on: false,
        throttle: 0.0,
        gimbal_pitch_rad: 0.0,
        gimbal_yaw_rad: 0.0,
        gear: GearCommand::Stow,
        engine_mask: ENGINE_MASK_CENTRE,
        rcs_mask: 0,
        fins_deploy: false,
        fin_deflection_rad: [0.0; N_GRID_FINS],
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

    #[test]
    fn m2_command_fields_have_safe_defaults() {
        let s = CommandFrame::SAFE;
        assert_eq!(s.engine_mask, 1);
        assert_eq!(s.engine_mask, ENGINE_MASK_CENTRE);
        assert_eq!(s.rcs_mask, 0);
        assert!(!s.fins_deploy);
        assert_eq!(s.fin_deflection_rad, [0.0; N_GRID_FINS]);
    }
}
