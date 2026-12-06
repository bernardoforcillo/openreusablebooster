//! Injectable faults: decorators behind the `SensorModel` and `Engine` traits,
//! activated by the scenario.
//!
//! Basic rule: the nominal stream never changes. The wrapped sensor
//! is always sampled with its own generator, even after the onset, and the
//! extra noise comes from a separate generator: two runs with the same
//! seed, with and without a fault, are bit-for-bit identical up to the onset.

use crate::sensors::{SensorModel, Truth, gauss};
use crate::vehicle::{Engine, EngineOutput, SensorsConfig};
use msgs::{GnssFix, ImuSample, RadarAltSample, SensorFrame, TimeNs};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Seed ID of the extra noise (`run_seed ^ ID ^ seed_id` of the sensor).
pub const FAULT_NOISE_SEED_ID: u64 = 0x4641_554C_0000_0004;

/// Target sensor of a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorId {
    Imu,
    Gnss,
    Radar,
}

impl SensorId {
    /// Equal to `SensorModel::name()` of the corresponding sensor.
    pub fn name(self) -> &'static str {
        match self {
            Self::Imu => "imu",
            Self::Gnss => "gnss",
            Self::Radar => "radar",
        }
    }
}

/// Fault described in the scenario.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FaultSpec {
    /// The sensor repeats the last pre-fault measurement (with a fresh timestamp).
    SensorStuck { sensor: SensorId, onset_s: f64 },
    /// The sensor noise grows by a factor of `factor` (total sigma).
    SensorNoise {
        sensor: SensorId,
        onset_s: f64,
        factor: f64,
    },
    /// Engine thrust and mass flow scaled by `factor` in (0, 1].
    ThrustLoss { onset_s: f64, factor: f64 },
}

impl FaultSpec {
    pub fn onset_s(&self) -> f64 {
        match self {
            Self::SensorStuck { onset_s, .. }
            | Self::SensorNoise { onset_s, .. }
            | Self::ThrustLoss { onset_s, .. } => *onset_s,
        }
    }

    /// Bit in the `fault_active` column: IMU 1, GNSS 2, radar 4, thrust 8.
    pub fn truth_bit(&self) -> u32 {
        match self {
            Self::SensorStuck { sensor, .. } | Self::SensorNoise { sensor, .. } => match sensor {
                SensorId::Imu => 1,
                SensorId::Gnss => 2,
                SensorId::Radar => 4,
            },
            Self::ThrustLoss { .. } => 8,
        }
    }
}

/// Extra sigmas (1 sigma) that combine in quadrature with the nominal
/// noise. Those of non-target sensors are 0.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ExtraNoise {
    /// IMU, m/s^2 per axis.
    pub accel: f64,
    /// IMU, rad/s per axis.
    pub gyro: f64,
    /// GNSS position, m per axis.
    pub pos: f64,
    /// GNSS velocity, m/s per axis.
    pub vel: f64,
    /// Radar, constant part, m.
    pub range_const: f64,
    /// Radar, part proportional to range.
    pub range_frac: f64,
}

impl ExtraNoise {
    /// Each sigma of the chosen sensor is `sqrt(factor^2 - 1) * nominal_sigma`,
    /// so the total sigma is `factor * nominal_sigma`.
    pub fn for_sensor(cfg: &SensorsConfig, sensor: SensorId, factor: f64) -> ExtraNoise {
        let k = (factor * factor - 1.0).max(0.0).sqrt();
        let mut n = ExtraNoise::default();
        match sensor {
            SensorId::Imu => {
                n.accel = k * cfg.imu.accel_noise;
                n.gyro = k * cfg.imu.gyro_noise;
            }
            SensorId::Gnss => {
                n.pos = k * cfg.gnss.pos_noise;
                n.vel = k * cfg.gnss.vel_noise;
            }
            SensorId::Radar => {
                n.range_const = k * cfg.radar.noise_const;
                n.range_frac = k * cfg.radar.noise_frac;
            }
        }
        n
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SensorFaultMode {
    Stuck,
    Noise(ExtraNoise),
}

/// Decorator: wraps a sensor and alters its measurements from the onset.
pub struct FaultedSensor {
    inner: Box<dyn SensorModel>,
    mode: SensorFaultMode,
    onset_s: f64,
    seed: u64,
    rng: ChaCha8Rng,
    /// Last pre-fault measurement of each field.
    last: SensorFrame,
}

impl FaultedSensor {
    pub fn new(
        inner: Box<dyn SensorModel>,
        mode: SensorFaultMode,
        onset_s: f64,
        seed: u64,
    ) -> Self {
        Self {
            inner,
            mode,
            onset_s,
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            last: SensorFrame::default(),
        }
    }

    fn stuck(&self, ts: TimeNs, tmp: &SensorFrame, out: &mut SensorFrame) {
        if tmp.imu.is_some()
            && let Some(l) = self.last.imu
        {
            out.imu = Some(ImuSample { t: ts, ..l });
        }
        if tmp.gnss.is_some()
            && let Some(l) = self.last.gnss
        {
            out.gnss = Some(GnssFix { t: ts, ..l });
        }
        if tmp.radar.is_some()
            && let Some(l) = self.last.radar
        {
            out.radar = Some(RadarAltSample { t: ts, ..l });
        }
    }

    fn noisy(&mut self, n: &ExtraNoise, tmp: &SensorFrame, out: &mut SensorFrame) {
        let rng = &mut self.rng;
        if let Some(mut i) = tmp.imu {
            for a in &mut i.accel_b {
                *a += gauss(rng, n.accel);
            }
            for g in &mut i.gyro_b {
                *g += gauss(rng, n.gyro);
            }
            out.imu = Some(i);
        }
        if let Some(mut g) = tmp.gnss {
            for p in &mut g.pos_ecef {
                *p += gauss(rng, n.pos);
            }
            for v in &mut g.vel_ecef {
                *v += gauss(rng, n.vel);
            }
            out.gnss = Some(g);
        }
        if let Some(mut r) = tmp.radar {
            r.range_m += gauss(rng, n.range_const + n.range_frac * r.range_m.abs());
            out.radar = Some(r);
        }
    }
}

impl SensorModel for FaultedSensor {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn rate_hz(&self) -> f64 {
        self.inner.rate_hz()
    }
    fn latency_s(&self) -> f64 {
        self.inner.latency_s()
    }
    fn seed_id(&self) -> u64 {
        self.inner.seed_id()
    }
    fn reset(&mut self, rng: &mut ChaCha8Rng) {
        self.inner.reset(rng);
        self.rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.last = SensorFrame::default();
    }
    fn sample_into(&mut self, truth: &Truth, rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        // The nominal sensor is always sampled: its random stream
        // does not depend on the fault.
        let mut tmp = SensorFrame::default();
        self.inner.sample_into(truth, rng, &mut tmp);
        if truth.t < self.onset_s {
            if tmp.imu.is_some() {
                self.last.imu = tmp.imu;
                out.imu = tmp.imu;
            }
            if tmp.gnss.is_some() {
                self.last.gnss = tmp.gnss;
                out.gnss = tmp.gnss;
            }
            if tmp.radar.is_some() {
                self.last.radar = tmp.radar;
                out.radar = tmp.radar;
            }
            return;
        }
        match self.mode {
            SensorFaultMode::Stuck => self.stuck(TimeNs::from_secs_f64(truth.t), &tmp, out),
            SensorFaultMode::Noise(n) => self.noisy(&n, &tmp, out),
        }
    }
}

/// Engine decorator: from `onset_s` thrust and mass flow are scaled by
/// `factor` (loss of flow).
pub struct DegradedEngine {
    inner: Box<dyn Engine>,
    onset_s: f64,
    factor: f64,
}

impl DegradedEngine {
    pub fn new(inner: Box<dyn Engine>, onset_s: f64, factor: f64) -> Self {
        Self {
            inner,
            onset_s,
            factor,
        }
    }
}

impl Engine for DegradedEngine {
    /// Without an onset time the engine is the nominal one.
    fn output(&self, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        self.inner.output(throttle, p_amb, prop_mass)
    }

    fn output_at(&self, t: f64, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        let o = self.inner.output_at(t, throttle, p_amb, prop_mass);
        if t >= self.onset_s {
            EngineOutput {
                thrust: o.thrust * self.factor,
                mdot: o.mdot * self.factor,
            }
        } else {
            o
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::{GNSS_SEED_ID, IMU_SEED_ID, RADAR_SEED_ID};

    #[test]
    fn seed_ids_are_distinct() {
        // Values of the plan's Global Constraints, copied as literals.
        let handover: u64 = 0x4841_4E44_0000_0005;
        let dispersion: u64 = 0x4449_5350_0000_0006;
        let mut ids = vec![
            IMU_SEED_ID,
            GNSS_SEED_ID,
            RADAR_SEED_ID,
            FAULT_NOISE_SEED_ID,
            handover,
            dispersion,
        ];
        for s in [IMU_SEED_ID, GNSS_SEED_ID, RADAR_SEED_ID] {
            ids.push(FAULT_NOISE_SEED_ID ^ s);
        }
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n);
    }

    #[test]
    fn extra_noise_composes_to_factor() {
        let cfg = SensorsConfig::default();
        let n = ExtraNoise::for_sensor(&cfg, SensorId::Imu, 10.0);
        let total = (cfg.imu.accel_noise.powi(2) + n.accel.powi(2)).sqrt();
        assert!((total - 10.0 * cfg.imu.accel_noise).abs() < 1e-12);
        assert_eq!(
            (n.pos, n.vel, n.range_const, n.range_frac),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}
