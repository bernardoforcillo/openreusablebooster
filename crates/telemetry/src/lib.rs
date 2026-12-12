//! Telemetry schema of a run and Parquet I/O.
//!
//! This crate is the single definition of the schema: the simulator writes
//! it, the viewer reads it without depending on the
//! simulator. It depends only on arrow/parquet, and only with the `parquet`
//! feature (on by default): the simulator core uses the types without the
//! feature.
//!
//! Each row contains, at the same instant `t`:
//! - the true state (position, velocity, attitude, angular velocity, mass);
//! - the FSW command (sanitized) and the actual actuator response;
//! - the latest sensor readings delivered to the FSW (`imu_*`, `gnss_*`,
//!   `radar_*`);
//! - the latest navigation estimate declared by the FSW (`est_*`), in the
//!   same frame as the true state, to compare estimate and truth.
//!
//! Frame: position and velocity in ENU local to the pad, with origin at the
//! point of the sphere of radius RE below the pad (at the initial instant
//! `pos_u = initial.alt_m`); velocity relative to the rotating Earth. The
//! quaternions `(w, x, y, z)` rotate vectors from the body frame to the pad ENU.

#[cfg(feature = "parquet")]
mod parquet_io;

#[cfg(feature = "parquet")]
pub use parquet_io::{
    SCHEMA_VERSION_KEY, TelemetryError, column_names, read_parquet, schema_version, write_parquet,
};

/// Schema version, written in the key-value metadata of the Parquet file.
///
/// - 1: true state and commands only (Plan 1, files without a version key).
/// - 2: added actuator response, sensor readings and FSW estimate.
/// - 3: added the FSW debug channel (`dbg_*`) and the injected-fault mask
///   (`fault_active`).
/// - 4: added `base_altitude`, the altitude of the nozzle exit plane (ground
///   contact point and radar mount); `altitude` stays the CG altitude.
/// - 5: landing gear and ground contact columns; `base_altitude` is the foot
///   plane.
/// - 6: M2 RTLS columns (engine cluster, RCS, grid fins, loads, mission guidance debug).
pub const SCHEMA_VERSION: u32 = 6;

/// End reason codes and names (single definition, shared with sim-core and the viewer).
pub const END_REASONS: [(u32, &str); 6] = [
    (1, "timeout"),
    (2, "settled"),
    (3, "tipped_over"),
    (4, "leg_failure"),
    (5, "structural_impact"),
    (6, "settle_timeout"),
];

/// Type of a column in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnKind {
    Float64,
    Boolean,
    UInt32,
}

/// Lossless conversion between a field's type and `f64`.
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

/// Defines `TelemetryRow` and, from the same list, the names, types and order
/// of the columns: a single place to edit when the schema changes.
macro_rules! telemetry_row {
    ($( $(#[$doc:meta])* $name:ident : $ty:ident ),* $(,)?) => {
        /// A telemetry row with flat fields (see the crate docs).
        #[derive(Debug, Clone, Copy, PartialEq, Default)]
        pub struct TelemetryRow {
            $( $(#[$doc])* pub $name: $ty, )*
        }

        impl TelemetryRow {
            /// Number of columns.
            pub const N_COLUMNS: usize = [$(stringify!($name)),*].len();

            /// Column names, in the same order as `values`.
            pub const COLUMNS: [&'static str; Self::N_COLUMNS] = [$(stringify!($name)),*];

            /// Column types, in the order of `COLUMNS`.
            pub const KINDS: [ColumnKind; Self::N_COLUMNS] = [$(<$ty as Column>::KIND),*];

            /// All fields as `f64` (booleans 0/1, exact integers),
            /// in the order of `COLUMNS`.
            pub fn values(&self) -> [f64; Self::N_COLUMNS] {
                [$( Column::to_f64(self.$name) ),*]
            }

            /// Inverse of `values`.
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
    /// Mission time, s.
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
    /// Inertial angular velocity in body axes, rad/s.
    omega_x: f64,
    omega_y: f64,
    omega_z: f64,
    prop_mass: f64,
    /// Effective command after sanitization (zero-order hold).
    throttle: f64,
    gimbal_pitch: f64,
    gimbal_yaw: f64,
    engine_on: bool,
    /// `FswMode` as an index: Coast 0, Ignition 1, LandingBurn 2, Touchdown 3, Abort 4,
    /// Separation 5, Flip 6, Boostback 7, BallisticCoast 8, EntryBurn 9, AeroDescent 10.
    mode: u32,
    fault_code: u32,
    /// Cumulative count of non-finite command fields received from the FSW.
    invalid_cmd_count: u32,
    /// Geometric altitude above the sphere, m (of the CG; see `base_altitude`).
    altitude: f64,
    /// Mach relative to the air (0 without atmosphere).
    mach: f64,
    /// Effective thrust, N.
    thrust: f64,
    /// Actual throttle after ignition delay and first-order response
    /// (0 = engine off).
    throttle_act: f64,
    /// Actual gimbal angles (after the actuator), rad.
    gimbal_pitch_act: f64,
    gimbal_yaw_act: f64,
    /// `true` if the FSW has already received at least one IMU sample. The
    /// `imu_*` fields are the latest delivered sample (0 if none); `imu_t` is
    /// the measurement time, s, which precedes `t` by the latency.
    imu_valid: bool,
    imu_t: f64,
    /// Measured specific force in body axes, m/s^2.
    imu_ax: f64,
    imu_ay: f64,
    imu_az: f64,
    /// Measured angular velocity in body axes, rad/s.
    imu_gx: f64,
    imu_gy: f64,
    imu_gz: f64,
    /// Latest delivered GNSS fix (same rules as `imu_*`), ECEF.
    gnss_valid: bool,
    gnss_t: f64,
    gnss_px: f64,
    gnss_py: f64,
    gnss_pz: f64,
    gnss_vx: f64,
    gnss_vy: f64,
    gnss_vz: f64,
    /// Latest delivered radar range (same rules as `imu_*`), m.
    radar_valid: bool,
    radar_t: f64,
    radar_range: f64,
    /// `true` if the FSW declares a navigation estimate. The `est_*` fields
    /// are that estimate converted to the true-state frame (0 if absent).
    est_valid: bool,
    /// Time the estimate refers to, s.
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
    /// FSW debug channel (NaN if absent), held constant between two
    /// steps like the estimate. Position sigma, m.
    dbg_pos_sigma: f64,
    /// Velocity sigma, m/s.
    dbg_vel_sigma: f64,
    /// Attitude sigma, degrees.
    dbg_att_sigma_deg: f64,
    /// Prediction used for ignition (`h_stop_design`), m.
    dbg_h_stop: f64,
    dbg_k_cal: f64,
    dbg_thrust_ratio: f64,
    /// Rejected navigation measurements (cumulative).
    dbg_nav_rejects: u32,
    /// Bitmask of active injected faults (scenario truth, not seen by the
    /// FSW): IMU 1, GNSS 2, radar 4, thrust 8.
    fault_active: u32,
    /// Geometric altitude of the foot-plane centre (body x =
    /// -foot_below_nozzle_m on the axis): the FSW landing reference. Schema
    /// <= 4: nozzle exit plane.
    base_altitude: f64,
    /// Gear command of the FSW (`GearCommand::code`: 0 stow, 1 deploy).
    gear_cmd: u32,
    /// Gear position: 0 stowed, 1 down.
    gear_pos: f64,
    gear_locked: bool,
    /// Normal load of leg i (body azimuths 45, 135, 225, 315 deg), N.
    leg_load_n_1: f64,
    leg_load_n_2: f64,
    leg_load_n_3: f64,
    leg_load_n_4: f64,
    /// Stroke (penetration of the spring-damper foot) of leg i, m.
    leg_stroke_m_1: f64,
    leg_stroke_m_2: f64,
    leg_stroke_m_3: f64,
    leg_stroke_m_4: f64,
    leg_failed_1: bool,
    leg_failed_2: bool,
    leg_failed_3: bool,
    leg_failed_4: bool,
    /// Legs with a positive normal load.
    contact_count: u32,
    /// Lowest of the four current foot points above the sphere, m.
    foot_altitude: f64,
    /// `MissionProfile::code` of the run.
    mission_profile: u32,
    /// Sanitized engine mask of the command (bit i: engine i); 0 when
    /// `engine_on` is false.
    engine_mask_cmd: u32,
    /// Bit i: engine i producing thrust this tick.
    engine_lit_mask: u32,
    /// Sanitized RCS thruster mask of the command.
    rcs_cmd: u32,
    /// Cumulative RCS gas used, kg.
    rcs_gas_used_kg: f64,
    /// Grid-fin deploy command of the FSW.
    fins_deploy_cmd: bool,
    /// Grid-fin deploy position: 0 stowed, 1 deployed.
    fins_deploy_pos: f64,
    /// Sanitized grid-fin deflection command of fin i, rad.
    fin_cmd_1: f64,
    fin_cmd_2: f64,
    fin_cmd_3: f64,
    fin_cmd_4: f64,
    /// Actual grid-fin deflection of fin i (actuator state), rad.
    fin_act_1: f64,
    fin_act_2: f64,
    fin_act_3: f64,
    fin_act_4: f64,
    /// Dynamic pressure, Pa: 0.5 rho |v_air|^2.
    q_dyn: f64,
    /// Total angle of attack, deg.
    aoa_deg: f64,
    /// Stagnation heating proxy, W/m^2 (Sutton-Graves, nose radius 1 m).
    heat_proxy: f64,
    /// Horizontal distance of the CG from the pad, m.
    downrange_m: f64,
    /// FSW aim point, pad ENU, m (debug channel, NaN if absent).
    dbg_target_e: f64,
    dbg_target_n: f64,
    /// FSW predicted impact point, pad ENU, m.
    dbg_impact_e: f64,
    dbg_impact_n: f64,
    /// FSW predicted peak dynamic pressure, Pa.
    dbg_q_peak_pred: f64,
    /// FSW remaining delta-v to go, m/s.
    dbg_dv_go: f64,
    /// `true` once the FSW has committed to the pad.
    dbg_committed: bool,
    /// 0 on every row except the last, which carries the run's end reason code.
    end_reason: u32,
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
        assert_eq!(r.end_reason, TelemetryRow::N_COLUMNS as u32);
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
        assert_eq!(SCHEMA_VERSION, 6);
    }

    #[test]
    fn v5_contact_columns_and_kinds() {
        assert_eq!(SCHEMA_VERSION, 6);
        let kind =
            |n| TelemetryRow::KINDS[TelemetryRow::COLUMNS.iter().position(|c| *c == n).unwrap()];
        for b in ["gear_locked", "leg_failed_1", "leg_failed_4"] {
            assert_eq!(kind(b), ColumnKind::Boolean, "{b}");
        }
        for u in ["gear_cmd", "contact_count", "end_reason"] {
            assert_eq!(kind(u), ColumnKind::UInt32, "{u}");
        }
        for f in [
            "gear_pos",
            "leg_load_n_1",
            "leg_load_n_4",
            "leg_stroke_m_1",
            "leg_stroke_m_4",
            "foot_altitude",
        ] {
            assert_eq!(kind(f), ColumnKind::Float64, "{f}");
        }
        assert_eq!(*TelemetryRow::COLUMNS.last().unwrap(), "end_reason");
    }

    /// The 26 M2 RTLS columns, in order, between `foot_altitude` and `end_reason`.
    const V6_COLUMNS: [&str; 26] = [
        "mission_profile",
        "engine_mask_cmd",
        "engine_lit_mask",
        "rcs_cmd",
        "rcs_gas_used_kg",
        "fins_deploy_cmd",
        "fins_deploy_pos",
        "fin_cmd_1",
        "fin_cmd_2",
        "fin_cmd_3",
        "fin_cmd_4",
        "fin_act_1",
        "fin_act_2",
        "fin_act_3",
        "fin_act_4",
        "q_dyn",
        "aoa_deg",
        "heat_proxy",
        "downrange_m",
        "dbg_target_e",
        "dbg_target_n",
        "dbg_impact_e",
        "dbg_impact_n",
        "dbg_q_peak_pred",
        "dbg_dv_go",
        "dbg_committed",
    ];

    #[test]
    fn v6_rtls_columns_and_kinds() {
        assert_eq!(SCHEMA_VERSION, 6);
        let cols = &TelemetryRow::COLUMNS;
        let foot = cols.iter().position(|c| *c == "foot_altitude").unwrap();
        assert_eq!(&cols[foot + 1..foot + 1 + V6_COLUMNS.len()], &V6_COLUMNS);
        assert_eq!(foot + 1 + V6_COLUMNS.len(), TelemetryRow::N_COLUMNS - 1);
        assert_eq!(*cols.last().unwrap(), "end_reason");
        let kind = |n: &str| TelemetryRow::KINDS[cols.iter().position(|c| *c == n).unwrap()];
        for n in V6_COLUMNS {
            let expected = match n {
                "mission_profile" | "engine_mask_cmd" | "engine_lit_mask" | "rcs_cmd" => {
                    ColumnKind::UInt32
                }
                "fins_deploy_cmd" | "dbg_committed" => ColumnKind::Boolean,
                _ => ColumnKind::Float64,
            };
            assert_eq!(kind(n), expected, "{n}");
        }
    }

    #[test]
    fn end_reason_codes_are_unique_and_named() {
        let codes: Vec<u32> = END_REASONS.iter().map(|r| r.0).collect();
        assert_eq!(codes, [1, 2, 3, 4, 5, 6]);
        assert!(END_REASONS.iter().all(|r| !r.1.is_empty()));
    }
}
