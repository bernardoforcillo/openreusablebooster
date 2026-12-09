//! Bits of the `fault_code` (latched bitmask).

pub const NONE: u32 = 0;
pub const IMU_ACCEL_STUCK: u32 = 0x0001;
pub const IMU_GYRO_STUCK: u32 = 0x0002;
pub const GNSS_STUCK: u32 = 0x0004;
pub const RADAR_STUCK: u32 = 0x0008;
pub const IMU_NOISY: u32 = 0x0010;
pub const GNSS_NOISY: u32 = 0x0020;
pub const RADAR_NOISY: u32 = 0x0040;
pub const THRUST_DEFICIT: u32 = 0x0080;
pub const GUIDANCE_INFEASIBLE: u32 = 0x0100;
pub const NAV_DIVERGENCE: u32 = 0x0200;
pub const SENSOR_TIMEOUT: u32 = 0x0400;
/// An engine of a multi-engine burn is out (RTLS).
pub const ENGINE_OUT: u32 = 0x0800;
/// An RCS axis fires without the expected angular acceleration (RTLS).
pub const RCS_FAULT: u32 = 0x1000;
/// A grid fin does not follow its expected actuator state (RTLS).
pub const FIN_FAULT: u32 = 0x2000;
/// The boostback left too little propellant for the entry and the landing (RTLS).
pub const BOOSTBACK_UNDERPERF: u32 = 0x4000;
/// The trajectory predictor failed repeatedly (RTLS).
pub const PREDICTOR_DIVERGENCE: u32 = 0x8000;

/// All bits with their snake_case name.
pub const ALL: [(u32, &str); 16] = [
    (IMU_ACCEL_STUCK, "imu_accel_stuck"),
    (IMU_GYRO_STUCK, "imu_gyro_stuck"),
    (GNSS_STUCK, "gnss_stuck"),
    (RADAR_STUCK, "radar_stuck"),
    (IMU_NOISY, "imu_noisy"),
    (GNSS_NOISY, "gnss_noisy"),
    (RADAR_NOISY, "radar_noisy"),
    (THRUST_DEFICIT, "thrust_deficit"),
    (GUIDANCE_INFEASIBLE, "guidance_infeasible"),
    (NAV_DIVERGENCE, "nav_divergence"),
    (SENSOR_TIMEOUT, "sensor_timeout"),
    (ENGINE_OUT, "engine_out"),
    (RCS_FAULT, "rcs_fault"),
    (FIN_FAULT, "fin_fault"),
    (BOOSTBACK_UNDERPERF, "boostback_underperf"),
    (PREDICTOR_DIVERGENCE, "predictor_divergence"),
];
