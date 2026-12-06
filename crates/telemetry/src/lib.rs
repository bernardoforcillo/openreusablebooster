//! Schema della telemetria di una corsa e I/O Parquet.
//!
//! Questo crate e' l'unica definizione dello schema: il simulatore lo scrive,
//! viewer e binding Python lo leggono senza dipendere dal simulatore. Dipende
//! solo da arrow/parquet, e solo con la feature `parquet` (attiva di default):
//! il nucleo del simulatore usa i tipi senza la feature.
//!
//! Ogni riga contiene, allo stesso istante `t`:
//! - lo stato vero (posizione, velocita', assetto, velocita' angolare, massa);
//! - il comando del FSW (sanificato) e la risposta reale degli attuatori;
//! - le ultime letture dei sensori consegnate al FSW (`imu_*`, `gnss_*`,
//!   `radar_*`);
//! - l'ultima stima di navigazione dichiarata dal FSW (`est_*`), nello stesso
//!   frame dello stato vero, per confrontare stima e verita'.
//!
//! Frame: posizione e velocita' in ENU locale al pad, con origine nel punto
//! della sfera di raggio RE sotto il pad (all'istante iniziale
//! `pos_u = initial.alt_m`); velocita' relativa alla Terra rotante. I
//! quaternioni `(w, x, y, z)` ruotano vettori dal frame corpo all'ENU del pad.

#[cfg(feature = "parquet")]
mod parquet_io;

#[cfg(feature = "parquet")]
pub use parquet_io::{
    SCHEMA_VERSION_KEY, TelemetryError, column_names, read_parquet, schema_version, write_parquet,
};

/// Versione dello schema, scritta nei metadati chiave-valore del file Parquet.
///
/// - 1: solo stato vero e comandi (Piano 1, file senza chiave di versione).
/// - 2: aggiunte risposta degli attuatori, letture dei sensori e stima del FSW.
/// - 3: aggiunti il canale di debug del FSW (`dbg_*`) e la maschera dei guasti
///   iniettati (`fault_active`).
/// - 4: added `base_altitude`, the altitude of the nozzle exit plane (ground
///   contact point and radar mount); `altitude` stays the CG altitude.
pub const SCHEMA_VERSION: u32 = 4;

/// Tipo di una colonna nel file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnKind {
    Float64,
    Boolean,
    UInt32,
}

/// Conversione senza perdita tra il tipo di un campo e `f64`.
trait Column: Copy {
    const KIND: ColumnKind;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl Column for f64 {
    const KIND: ColumnKind = ColumnKind::Float64;
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

impl Column for bool {
    const KIND: ColumnKind = ColumnKind::Boolean;
    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }
    fn from_f64(v: f64) -> Self {
        v != 0.0
    }
}

impl Column for u32 {
    const KIND: ColumnKind = ColumnKind::UInt32;
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v as u32
    }
}

/// Definisce `TelemetryRow` e, dalla stessa lista, nomi, tipi e ordine delle
/// colonne: un solo punto da modificare quando lo schema cambia.
macro_rules! telemetry_row {
    ($( $(#[$doc:meta])* $name:ident : $ty:ident ),* $(,)?) => {
        /// Una riga di telemetria con campi piatti (vedi doc del crate).
        #[derive(Debug, Clone, Copy, PartialEq, Default)]
        pub struct TelemetryRow {
            $( $(#[$doc])* pub $name: $ty, )*
        }

        impl TelemetryRow {
            /// Numero di colonne.
            pub const N_COLUMNS: usize = [$(stringify!($name)),*].len();

            /// Nomi delle colonne, nello stesso ordine di `values`.
            pub const COLUMNS: [&'static str; Self::N_COLUMNS] = [$(stringify!($name)),*];

            /// Tipi delle colonne, nell'ordine di `COLUMNS`.
            pub const KINDS: [ColumnKind; Self::N_COLUMNS] = [$(<$ty as Column>::KIND),*];

            /// Tutti i campi come `f64` (booleani 0/1, interi esatti),
            /// nell'ordine di `COLUMNS`.
            pub fn values(&self) -> [f64; Self::N_COLUMNS] {
                [$( Column::to_f64(self.$name) ),*]
            }

            /// Inverso di `values`.
            #[allow(unused_assignments)]
            pub fn from_values(v: &[f64; Self::N_COLUMNS]) -> Self {
                let mut i = 0;
                Self {
                    $( $name: {
                        let x = <$ty as Column>::from_f64(v[i]);
                        i += 1;
                        x
                    }, )*
                }
            }
        }
    };
}

telemetry_row! {
    /// Tempo di missione, s.
    t: f64,
    pos_e: f64,
    pos_n: f64,
    pos_u: f64,
    vel_e: f64,
    vel_n: f64,
    vel_u: f64,
    q_w: f64,
    q_x: f64,
    q_y: f64,
    q_z: f64,
    /// Velocita' angolare inerziale in assi corpo, rad/s.
    omega_x: f64,
    omega_y: f64,
    omega_z: f64,
    prop_mass: f64,
    /// Comando effettivo dopo la sanificazione (zero-order hold).
    throttle: f64,
    gimbal_pitch: f64,
    gimbal_yaw: f64,
    engine_on: bool,
    /// `FswMode` come indice: Coast 0, Ignition 1, LandingBurn 2, Touchdown 3, Abort 4.
    mode: u32,
    fault_code: u32,
    /// Numero cumulativo di campi di comando non finiti ricevuti dal FSW.
    invalid_cmd_count: u32,
    /// Quota geometrica sopra la sfera, m (of the CG; see `base_altitude`).
    altitude: f64,
    /// Mach rispetto all'aria (0 senza atmosfera).
    mach: f64,
    /// Spinta effettiva, N.
    thrust: f64,
    /// Manetta reale dopo ritardo d'accensione e risposta del primo ordine
    /// (0 = motore spento).
    throttle_act: f64,
    /// Angoli reali del gimbal (dopo l'attuatore), rad.
    gimbal_pitch_act: f64,
    gimbal_yaw_act: f64,
    /// `true` se il FSW ha gia' ricevuto almeno un campione IMU. I campi
    /// `imu_*` sono l'ultimo campione consegnato (0 se nessuno); `imu_t` e'
    /// l'istante di misura, s, che con la latenza precede `t`.
    imu_valid: bool,
    imu_t: f64,
    /// Forza specifica misurata in assi corpo, m/s^2.
    imu_ax: f64,
    imu_ay: f64,
    imu_az: f64,
    /// Velocita' angolare misurata in assi corpo, rad/s.
    imu_gx: f64,
    imu_gy: f64,
    imu_gz: f64,
    /// Ultimo fix GNSS consegnato (stesse regole di `imu_*`), ECEF.
    gnss_valid: bool,
    gnss_t: f64,
    gnss_px: f64,
    gnss_py: f64,
    gnss_pz: f64,
    gnss_vx: f64,
    gnss_vy: f64,
    gnss_vz: f64,
    /// Ultima distanza radar consegnata (stesse regole di `imu_*`), m.
    radar_valid: bool,
    radar_t: f64,
    radar_range: f64,
    /// `true` se il FSW dichiara una stima di navigazione. I campi `est_*`
    /// sono quella stima convertita nel frame dello stato vero (0 se assente).
    est_valid: bool,
    /// Istante a cui si riferisce la stima, s.
    est_t: f64,
    est_pos_e: f64,
    est_pos_n: f64,
    est_pos_u: f64,
    est_vel_e: f64,
    est_vel_n: f64,
    est_vel_u: f64,
    est_q_w: f64,
    est_q_x: f64,
    est_q_y: f64,
    est_q_z: f64,
    /// Canale di debug del FSW (NaN se assente), tenuto costante tra due
    /// passi come la stima. Sigma di posizione, m.
    dbg_pos_sigma: f64,
    /// Sigma di velocita', m/s.
    dbg_vel_sigma: f64,
    /// Sigma d'assetto, gradi.
    dbg_att_sigma_deg: f64,
    /// Previsione usata per l'accensione (`h_stop_design`), m.
    dbg_h_stop: f64,
    dbg_k_cal: f64,
    dbg_thrust_ratio: f64,
    /// Misure di navigazione rifiutate (cumulativo).
    dbg_nav_rejects: u32,
    /// Bitmask dei guasti iniettati attivi (verita' di scenario, non vista dal
    /// FSW): IMU 1, GNSS 2, radar 4, spinta 8.
    fault_active: u32,
    /// Geometric altitude above the sphere of the base point (nozzle exit
    /// plane, body x = 0): the ground contact point and the radar mount, m.
    /// The run ends when it reaches 0.
    base_altitude: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Telemetry {
    pub rows: Vec<TelemetryRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_match_values_and_roundtrip() {
        let mut v = [0.0; TelemetryRow::N_COLUMNS];
        for (i, (x, kind)) in v.iter_mut().zip(TelemetryRow::KINDS).enumerate() {
            *x = match kind {
                ColumnKind::Boolean => 1.0,
                _ => (i + 1) as f64,
            };
        }
        let r = TelemetryRow::from_values(&v);
        assert_eq!(r.values(), v);
        assert_eq!(r.t, 1.0);
        assert!(r.engine_on && r.imu_valid && r.est_valid);
        assert_eq!(r.base_altitude, TelemetryRow::N_COLUMNS as f64);
        let idx = |n| TelemetryRow::COLUMNS.iter().position(|c| *c == n).unwrap();
        assert_eq!(r.mode, (idx("mode") + 1) as u32);
        assert_eq!(r.thrust, (idx("thrust") + 1) as f64);
    }

    #[test]
    fn column_names_are_unique_and_kinds_match_fields() {
        let mut names = TelemetryRow::COLUMNS.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TelemetryRow::N_COLUMNS);
        let kind =
            |n| TelemetryRow::KINDS[TelemetryRow::COLUMNS.iter().position(|c| *c == n).unwrap()];
        for b in [
            "engine_on",
            "imu_valid",
            "gnss_valid",
            "radar_valid",
            "est_valid",
        ] {
            assert_eq!(kind(b), ColumnKind::Boolean, "{b}");
        }
        for u in [
            "mode",
            "fault_code",
            "invalid_cmd_count",
            "dbg_nav_rejects",
            "fault_active",
        ] {
            assert_eq!(kind(u), ColumnKind::UInt32, "{u}");
        }
        assert_eq!(kind("thrust"), ColumnKind::Float64);
        assert_eq!(kind("altitude"), ColumnKind::Float64);
        assert_eq!(kind("base_altitude"), ColumnKind::Float64);
        assert_eq!(SCHEMA_VERSION, 4);
    }
}
