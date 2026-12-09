use crate::time::TimeNs;

/// IMU sample: specific force (m/s²) and angular rate (rad/s) in body axes.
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

/// Landing gear state report from the simulator (or hardware) to the FSW.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GearReport {
    /// 0 = stowed, 1 = locked down.
    pub position: f64,
    pub locked: bool,
}

/// Grid-fin state report from the simulator (or hardware) to the FSW.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinReport {
    /// Deploy fraction: 0 = stowed, 1 = fully deployed.
    pub deploy: f64,
    /// Measured fin deflections, rad, fin i at body azimuth 90*i deg.
    pub deflection_rad: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SensorFrame {
    pub imu: Option<ImuSample>,
    pub gnss: Option<GnssFix>,
    pub radar: Option<RadarAltSample>,
    pub gear: Option<GearReport>,
    pub fins: Option<FinReport>,
}
