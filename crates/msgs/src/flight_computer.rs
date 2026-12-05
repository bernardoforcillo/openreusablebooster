use crate::commands::CommandFrame;
use crate::sensors::SensorFrame;
use crate::time::TimeNs;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FswMode {
    Coast,
    Ignition,
    LandingBurn,
    Touchdown,
    Abort,
}

/// `fault_code` 0 indica nessun guasto.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FswStatus {
    pub mode: FswMode,
    pub fault_code: u16,
}

pub trait FlightComputer {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame;
    fn status(&self) -> FswStatus;
}
