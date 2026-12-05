use crate::time::TimeNs;

/// Campione IMU: forza specifica (m/s²) e velocità angolare (rad/s) in assi corpo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSample {
    pub t: TimeNs,
    pub accel_b: [f64; 3],
    pub gyro_b: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssFix {
    pub t: TimeNs,
    pub pos_ecef: [f64; 3],
    pub vel_ecef: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadarAltSample {
    pub t: TimeNs,
    pub range_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SensorFrame {
    pub imu: Option<ImuSample>,
    pub gnss: Option<GnssFix>,
    pub radar: Option<RadarAltSample>,
}
