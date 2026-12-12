//! Injectable faults: decorators behind the `SensorModel` and `Engine` traits,
//! activated by the scenario. The RCS and grid-fin faults
//! ([`ActuatorFaults`]) are applied by the simulation loop.
//!
//! Basic rule: the nominal stream never changes. The wrapped sensor
//! is always sampled with its own generator, even after the onset, and the
//! extra noise comes from a separate generator: two runs with the same
//! seed, with and without a fault, are bit-for-bit identical up to the onset.

use crate::sensors::{SensorModel, Truth, gauss};
use crate::vehicle::{Engine, EngineOutput, FINS, SensorsConfig};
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
    /// Engine 0 (the centre engine) thrust and mass flow scaled by `factor`
    /// in (0, 1].
    ThrustLoss { onset_s: f64, factor: f64 },
    /// Engine `engine` of the cluster produces no thrust (and no flow) from
    /// the onset.
    EngineOut { engine: u8, onset_s: f64 },
    /// Every RCS thruster stays off from the onset (no torque, no gas).
    RcsStuckOff { onset_s: f64 },
    /// Grid fin `fin` holds its actuator angle at the onset.
    FinStuck { fin: u8, onset_s: f64 },
}

impl FaultSpec {
    pub fn onset_s(&self) -> f64 {
        match self {
            Self::SensorStuck { onset_s, .. }
            | Self::SensorNoise { onset_s, .. }
            | Self::ThrustLoss { onset_s, .. }
            | Self::EngineOut { onset_s, .. }
            | Self::RcsStuckOff { onset_s }
            | Self::FinStuck { onset_s, .. } => *onset_s,
        }
    }

    /// Bit in the `fault_active` column: IMU 1, GNSS 2, radar 4, thrust 8,
    /// engine out 16, RCS stuck off 32, fin stuck 64.
    pub fn truth_bit(&self) -> u32 {
        match self {
            Self::SensorStuck { sensor, .. } | Self::SensorNoise { sensor, .. } => match sensor {
                SensorId::Imu => 1,
                SensorId::Gnss => 2,
                SensorId::Radar => 4,
            },
            Self::ThrustLoss { .. } => 8,
            Self::EngineOut { .. } => 16,
            Self::RcsStuckOff { .. } => 32,
            Self::FinStuck { .. } => 64,
        }
    }
}

/// RCS and grid-fin faults. The RCS and the fins are concrete models, not
/// trait objects, so the simulation loop applies these itself.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActuatorFaults {
    /// Onset of [`FaultSpec::RcsStuckOff`], s.
    pub rcs_off_onset_s: Option<f64>,
    /// Onset of [`FaultSpec::FinStuck`] for each fin, s.
    pub fin_stuck_onset_s: [Option<f64>; FINS],
}

impl ActuatorFaults {
    /// The RCS and fin faults of `faults`. A fin index at or above [`FINS`]
    /// is ignored (the scenario validation rejects it).
    pub fn from_specs(faults: &[FaultSpec]) -> Self {
        let mut a = Self::default();
        for f in faults {
            match *f {
                FaultSpec::RcsStuckOff { onset_s } => a.rcs_off_onset_s = Some(onset_s),
                FaultSpec::FinStuck { fin, onset_s } => {
                    if let Some(slot) = a.fin_stuck_onset_s.get_mut(usize::from(fin)) {
                        *slot = Some(onset_s);
                    }
                }
                _ => {}
            }
        }
        a
    }

    /// Valve mask actually open at mission time `t` for the command `mask`.
    pub fn rcs_mask(&self, t: f64, mask: u8) -> u8 {
        match self.rcs_off_onset_s {
            Some(onset) if t >= onset => 0,
            _ => mask,
        }
    }

    /// Fin angles at time `t`: `next` from the actuator, except that a
    /// stuck fin keeps `prev`, its angle before this update, from the onset
    /// on (so it holds the angle it had at the onset).
    pub fn stick_fins(&self, t: f64, prev: [f64; FINS], next: [f64; FINS]) -> [f64; FINS] {
        let mut out = next;
        for (i, onset) in self.fin_stuck_onset_s.iter().enumerate() {
            if onset.is_some_and(|o| t >= o) {
                out[i] = prev[i];
            }
        }
        out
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

/// Engine decorator: from `onset_s` the engine produces no thrust and no
/// flow (engine out).
pub struct FailedEngine {
    inner: Box<dyn Engine>,
    onset_s: f64,
}

impl FailedEngine {
    pub fn new(inner: Box<dyn Engine>, onset_s: f64) -> Self {
        Self { inner, onset_s }
    }
}

impl Engine for FailedEngine {
    /// Without an onset time the engine is the nominal one.
    fn output(&self, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        self.inner.output(throttle, p_amb, prop_mass)
    }

    fn output_at(&self, t: f64, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        if t >= self.onset_s {
            EngineOutput {
                thrust: 0.0,
                mdot: 0.0,
            }
        } else {
            self.inner.output_at(t, throttle, p_amb, prop_mass)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::{FIN_SEED_ID, GEAR_SEED_ID, GNSS_SEED_ID, IMU_SEED_ID, RADAR_SEED_ID};
    use crate::vehicle::LinearEngine;

    #[test]
    fn new_fault_kinds_parse_with_truth_bits() {
        #[derive(Deserialize)]
        struct F {
            faults: Vec<FaultSpec>,
        }
        let text = r#"
[[faults]]
kind = "engine_out"
engine = 1
onset_s = 40.0

[[faults]]
kind = "rcs_stuck_off"
onset_s = 3.0

[[faults]]
kind = "fin_stuck"
fin = 2
onset_s = 100.0
"#;
        let f: F = toml::from_str(text).unwrap();
        assert_eq!(
            f.faults,
            [
                FaultSpec::EngineOut {
                    engine: 1,
                    onset_s: 40.0
                },
                FaultSpec::RcsStuckOff { onset_s: 3.0 },
                FaultSpec::FinStuck {
                    fin: 2,
                    onset_s: 100.0
                },
            ]
        );
        let bits: Vec<u32> = f.faults.iter().map(FaultSpec::truth_bit).collect();
        assert_eq!(bits, [16, 32, 64]);
        let onsets: Vec<f64> = f.faults.iter().map(FaultSpec::onset_s).collect();
        assert_eq!(onsets, [40.0, 3.0, 100.0]);
        let a = ActuatorFaults::from_specs(&f.faults);
        assert_eq!(a.rcs_off_onset_s, Some(3.0));
        assert_eq!(a.fin_stuck_onset_s, [None, None, Some(100.0), None]);
    }

    #[test]
    fn actuator_faults_act_from_onset() {
        let a = ActuatorFaults {
            rcs_off_onset_s: Some(2.0),
            fin_stuck_onset_s: [None, Some(1.0), None, None],
        };
        assert_eq!(a.rcs_mask(1.999, 0x0F), 0x0F);
        assert_eq!(a.rcs_mask(2.0, 0x0F), 0);
        let (prev, next) = ([0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]);
        assert_eq!(a.stick_fins(0.5, prev, next), next);
        assert_eq!(a.stick_fins(1.0, prev, next), [0.5, 0.2, 0.7, 0.8]);
        let none = ActuatorFaults::default();
        assert_eq!(none.rcs_mask(1e9, 0xFF), 0xFF);
        assert_eq!(none.stick_fins(1e9, prev, next), next);
    }

    #[test]
    fn failed_engine_is_off_from_onset() {
        let e = LinearEngine {
            thrust_vac: 914e3,
            isp_vac: 311.0,
            exit_area: 0.68,
            min_throttle: 0.4,
            max_throttle: 1.0,
        };
        let f = FailedEngine::new(Box::new(e), 5.0);
        let before = f.output_at(4.999, 1.0, 0.0, 1000.0);
        assert_eq!(before, e.output(1.0, 0.0, 1000.0));
        let after = f.output_at(5.0, 1.0, 0.0, 1000.0);
        assert_eq!((after.thrust, after.mdot), (0.0, 0.0));
    }

    #[test]
    fn fin_sensor_seed_id_is_distinct() {
        for s in [
            IMU_SEED_ID,
            GNSS_SEED_ID,
            RADAR_SEED_ID,
            GEAR_SEED_ID,
            FAULT_NOISE_SEED_ID,
        ] {
            assert_ne!(s, FIN_SEED_ID);
            assert_ne!(FAULT_NOISE_SEED_ID ^ s, FIN_SEED_ID);
        }
        assert_eq!(FIN_SEED_ID, 0x46494E);
    }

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
