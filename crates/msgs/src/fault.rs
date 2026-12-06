//! Bits of the `fault_code` (latched bitmask).

pub const NONE: u16 = 0;
pub const IMU_ACCEL_STUCK: u16 = 0x0001;
pub const IMU_GYRO_STUCK: u16 = 0x0002;
pub const GNSS_STUCK: u16 = 0x0004;
pub const RADAR_STUCK: u16 = 0x0008;
pub const IMU_NOISY: u16 = 0x0010;
pub const GNSS_NOISY: u16 = 0x0020;
pub const RADAR_NOISY: u16 = 0x0040;
pub const THRUST_DEFICIT: u16 = 0x0080;
pub const GUIDANCE_INFEASIBLE: u16 = 0x0100;
pub const NAV_DIVERGENCE: u16 = 0x0200;
pub const SENSOR_TIMEOUT: u16 = 0x0400;

/// All bits with their snake_case name.
pub const ALL: [(u16, &str); 11] = [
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
];
