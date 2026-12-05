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

/// Stima di navigazione del FSW, esposta al simulatore solo per la
/// telemetria (confronto stima/verita'): il simulatore non la usa mai per
/// la fisica.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavEstimate {
    /// Istante a cui si riferisce la stima.
    pub t: TimeNs,
    /// Posizione stimata in ECEF, m.
    pub pos_ecef: [f64; 3],
    /// Velocita' stimata relativa alla Terra, assi ECEF, m/s.
    pub vel_ecef: [f64; 3],
    /// Assetto stimato: quaternione `[w, x, y, z]` che ruota vettori dal
    /// corpo a ECEF.
    pub q_ecef_b: [f64; 4],
}

pub trait FlightComputer {
    fn step(&mut self, t: TimeNs, sensors: &SensorFrame) -> CommandFrame;
    fn status(&self) -> FswStatus;
    /// Ultima stima di navigazione, letta dal simulatore dopo ogni `step`.
    /// `None` (default) se il FSW non stima lo stato.
    fn estimate(&self) -> Option<NavEstimate> {
        None
    }
}
