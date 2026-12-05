//! Telemetria registrata dal loop di simulazione.

/// Una riga di telemetria con campi piatti.
///
/// Frame: posizione e velocita' in ENU locale al pad, con origine nel punto
/// della sfera di raggio RE sotto il pad (quindi all'istante iniziale
/// `pos_u = initial.alt_m`); velocita' relativa alla Terra rotante. Il
/// quaternione `(q_w, q_x, q_y, q_z)` ruota vettori dal frame corpo all'ENU
/// del pad.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelemetryRow {
    /// Tempo di missione, s.
    pub t: f64,
    pub pos_e: f64,
    pub pos_n: f64,
    pub pos_u: f64,
    pub vel_e: f64,
    pub vel_n: f64,
    pub vel_u: f64,
    pub q_w: f64,
    pub q_x: f64,
    pub q_y: f64,
    pub q_z: f64,
    /// Velocita' angolare inerziale in assi corpo, rad/s.
    pub omega_x: f64,
    pub omega_y: f64,
    pub omega_z: f64,
    pub prop_mass: f64,
    /// Comando effettivo dopo la sanificazione (zero-order hold).
    pub throttle: f64,
    pub gimbal_pitch: f64,
    pub gimbal_yaw: f64,
    pub engine_on: bool,
    /// `FswMode` come indice: Coast 0, Ignition 1, LandingBurn 2, Touchdown 3, Abort 4.
    pub mode: u32,
    pub fault_code: u32,
    /// Numero cumulativo di campi di comando non finiti ricevuti dal FSW.
    pub invalid_cmd_count: u32,
    /// Quota geometrica sopra la sfera, m.
    pub altitude: f64,
    /// Mach rispetto all'aria (0 senza atmosfera).
    pub mach: f64,
    /// Spinta effettiva, N.
    pub thrust: f64,
}

impl TelemetryRow {
    /// Nomi delle colonne, nello stesso ordine di `values`.
    pub const COLUMNS: [&'static str; 25] = [
        "t",
        "pos_e",
        "pos_n",
        "pos_u",
        "vel_e",
        "vel_n",
        "vel_u",
        "q_w",
        "q_x",
        "q_y",
        "q_z",
        "omega_x",
        "omega_y",
        "omega_z",
        "prop_mass",
        "throttle",
        "gimbal_pitch",
        "gimbal_yaw",
        "engine_on",
        "mode",
        "fault_code",
        "invalid_cmd_count",
        "altitude",
        "mach",
        "thrust",
    ];

    /// Tutti i campi come `f64` (booleani 0/1), nell'ordine di `COLUMNS`.
    pub fn values(&self) -> [f64; 25] {
        [
            self.t,
            self.pos_e,
            self.pos_n,
            self.pos_u,
            self.vel_e,
            self.vel_n,
            self.vel_u,
            self.q_w,
            self.q_x,
            self.q_y,
            self.q_z,
            self.omega_x,
            self.omega_y,
            self.omega_z,
            self.prop_mass,
            self.throttle,
            self.gimbal_pitch,
            self.gimbal_yaw,
            f64::from(u8::from(self.engine_on)),
            f64::from(self.mode),
            f64::from(self.fault_code),
            f64::from(self.invalid_cmd_count),
            self.altitude,
            self.mach,
            self.thrust,
        ]
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Telemetry {
    pub rows: Vec<TelemetryRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_match_values() {
        let r = TelemetryRow {
            t: 1.0,
            pos_e: 2.0,
            pos_n: 3.0,
            pos_u: 4.0,
            vel_e: 5.0,
            vel_n: 6.0,
            vel_u: 7.0,
            q_w: 8.0,
            q_x: 9.0,
            q_y: 10.0,
            q_z: 11.0,
            omega_x: 12.0,
            omega_y: 13.0,
            omega_z: 14.0,
            prop_mass: 15.0,
            throttle: 16.0,
            gimbal_pitch: 17.0,
            gimbal_yaw: 18.0,
            engine_on: true,
            mode: 20,
            fault_code: 21,
            invalid_cmd_count: 22,
            altitude: 23.0,
            mach: 24.0,
            thrust: 25.0,
        };
        let v = r.values();
        assert_eq!(v.len(), TelemetryRow::COLUMNS.len());
        assert_eq!(v[18], 1.0);
        for (i, x) in v.iter().enumerate() {
            if i != 18 {
                assert_eq!(*x, (i + 1) as f64);
            }
        }
    }
}
