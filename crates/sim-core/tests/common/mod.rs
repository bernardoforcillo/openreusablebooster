//! Items shared by the integration tests (each file in `tests/` is a separate
//! crate in itself).
#![allow(dead_code)]

use msgs::{CommandFrame, FlightComputer, FswMode, FswStatus, SensorFrame, TimeNs};

pub const BASE: &str = r#"
name = "test"
seed = 42
duration_s = 60.0
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
alt_m = 1000.0
vel_enu_mps = [0.0, 0.0, 0.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 0.0
omega_b = [0.0, 0.0, 0.0]

[env]
atmosphere = false
wind_enu_mps = [0.0, 0.0, 0.0]

[rates]
physics_hz = 1000
fsw_hz = 100
telemetry_hz = 100
"#;

/// Test FSW: always commands `CommandFrame::SAFE`.
pub struct NullFsw;

impl FlightComputer for NullFsw {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        CommandFrame::SAFE
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}

/// FSW that returns a fixed command.
pub struct ConstFsw(pub CommandFrame);

impl FlightComputer for ConstFsw {
    fn step(&mut self, _t: TimeNs, _s: &SensorFrame) -> CommandFrame {
        self.0
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::LandingBurn,
            fault_code: 7,
        }
    }
}

/// FSW that records the received frames and produces a command depending on the
/// sensors, so the telemetry depends on the noise.
#[derive(Default)]
pub struct RecordingFsw {
    pub frames: Vec<(u64, SensorFrame)>,
}

impl FlightComputer for RecordingFsw {
    fn step(&mut self, t: TimeNs, s: &SensorFrame) -> CommandFrame {
        self.frames.push((t.0, *s));
        let a = s.imu.map_or(0.0, |i| i.accel_b[1]);
        CommandFrame {
            gimbal_pitch_rad: 1e-3 * a,
            ..CommandFrame::SAFE
        }
    }
    fn status(&self) -> FswStatus {
        FswStatus {
            mode: FswMode::Coast,
            fault_code: 0,
        }
    }
}
