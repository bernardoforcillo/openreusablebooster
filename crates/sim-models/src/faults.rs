//! Guasti iniettabili: decoratori dietro i trait `SensorModel` ed `Engine`,
//! attivati dallo scenario.
//!
//! Regola di fondo: il flusso nominale non cambia mai. Il sensore avvolto
//! viene sempre campionato con il proprio generatore, anche dopo l'onset, e il
//! rumore aggiuntivo viene da un generatore separato: due corse con lo stesso
//! seme, con e senza guasto, sono identiche bit per bit fino all'onset.

use crate::sensors::{SensorModel, Truth, gauss};
use crate::vehicle::{Engine, EngineOutput, SensorsConfig};
use msgs::{GnssFix, ImuSample, RadarAltSample, SensorFrame, TimeNs};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// ID del seme del rumore aggiuntivo (`run_seed ^ ID ^ seed_id` del sensore).
pub const FAULT_NOISE_SEED_ID: u64 = 0x4641_554C_0000_0004;

/// Sensore bersaglio di un guasto.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorId {
    Imu,
    Gnss,
    Radar,
}

impl SensorId {
    /// Uguale a `SensorModel::name()` del sensore corrispondente.
    pub fn name(self) -> &'static str {
        match self {
            Self::Imu => "imu",
            Self::Gnss => "gnss",
            Self::Radar => "radar",
        }
    }
}

/// Guasto descritto nello scenario.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FaultSpec {
    /// Il sensore ripete l'ultima misura pre-guasto (con timestamp nuovo).
    SensorStuck { sensor: SensorId, onset_s: f64 },
    /// Il rumore del sensore sale di `factor` volte (sigma totale).
    SensorNoise {
        sensor: SensorId,
        onset_s: f64,
        factor: f64,
    },
    /// Spinta e portata del motore scalate di `factor` in (0, 1].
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

    /// Bit nella colonna `fault_active`: IMU 1, GNSS 2, radar 4, spinta 8.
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

/// Sigma aggiuntivi (1 sigma) che si compongono in quadratura con il rumore
/// nominale. Quelli dei sensori non bersaglio valgono 0.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ExtraNoise {
    /// IMU, m/s^2 per asse.
    pub accel: f64,
    /// IMU, rad/s per asse.
    pub gyro: f64,
    /// GNSS posizione, m per asse.
    pub pos: f64,
    /// GNSS velocita', m/s per asse.
    pub vel: f64,
    /// Radar, parte costante, m.
    pub range_const: f64,
    /// Radar, parte proporzionale alla distanza.
    pub range_frac: f64,
}

impl ExtraNoise {
    /// Ogni sigma del sensore scelto vale `sqrt(factor^2 - 1) * sigma_nominale`,
    /// cosi' il sigma totale e' `factor * sigma_nominale`.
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

/// Decoratore: avvolge un sensore e ne altera le misure dall'onset.
pub struct FaultedSensor {
    inner: Box<dyn SensorModel>,
    mode: SensorFaultMode,
    onset_s: f64,
    seed: u64,
    rng: ChaCha8Rng,
    /// Ultima misura pre-guasto di ogni campo.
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
        // Il sensore nominale viene sempre campionato: il suo flusso casuale
        // non dipende dal guasto.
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

/// Decoratore del motore: da `onset_s` spinta e portata sono scalate di
/// `factor` (perdita di portata).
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
    /// Senza istante il motore e' quello nominale.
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
        // Valori dei Global Constraints del piano, copiati come letterali.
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
