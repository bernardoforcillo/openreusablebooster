//! Gear position sensor: reports the actuator position and lock state.

use super::{GEAR_SEED_ID, SensorModel, Truth};
use msgs::{GearReport, SensorFrame};
use rand_chacha::ChaCha8Rng;

/// Gear position report, 100 Hz, latency 0, no noise.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GearSensor;

impl GearSensor {
    pub const RATE_HZ: f64 = 100.0;
}

impl SensorModel for GearSensor {
    fn name(&self) -> &str {
        "gear"
    }
    fn rate_hz(&self) -> f64 {
        Self::RATE_HZ
    }
    fn latency_s(&self) -> f64 {
        0.0
    }
    fn seed_id(&self) -> u64 {
        GEAR_SEED_ID
    }
    fn reset(&mut self, _rng: &mut ChaCha8Rng) {}
    fn sample_into(&mut self, truth: &Truth, _rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        out.gear = Some(GearReport {
            position: truth.gear_pos,
            locked: truth.gear_locked,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::truth;
    use rand::SeedableRng;

    #[test]
    fn gear_sensor_reports_truth() {
        let mut s = GearSensor;
        let mut t = truth(10.0);
        t.gear_pos = 0.4;
        t.gear_locked = false;
        let mut out = SensorFrame::default();
        s.sample_into(&t, &mut ChaCha8Rng::seed_from_u64(1), &mut out);
        assert_eq!(
            out.gear,
            Some(GearReport {
                position: 0.4,
                locked: false
            })
        );
        assert_eq!(
            (s.rate_hz(), s.latency_s(), s.seed_id()),
            (100.0, 0.0, GEAR_SEED_ID)
        );
        assert_eq!(s.name(), "gear");
    }
}
