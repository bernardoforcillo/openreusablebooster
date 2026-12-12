//! Grid-fin position sensor: reports the deploy fraction and the actual fin
//! deflections.

use super::{FIN_SEED_ID, SensorModel, Truth};
use msgs::{FinReport, SensorFrame};
use rand_chacha::ChaCha8Rng;

/// Grid-fin position report, 100 Hz, latency 10 ms, no noise (no random
/// draws).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FinPositionSensor;

impl FinPositionSensor {
    pub const RATE_HZ: f64 = 100.0;
    pub const LATENCY_S: f64 = 0.01;
}

impl SensorModel for FinPositionSensor {
    fn name(&self) -> &str {
        "fins"
    }
    fn rate_hz(&self) -> f64 {
        Self::RATE_HZ
    }
    fn latency_s(&self) -> f64 {
        Self::LATENCY_S
    }
    fn seed_id(&self) -> u64 {
        FIN_SEED_ID
    }
    fn reset(&mut self, _rng: &mut ChaCha8Rng) {}
    fn sample_into(&mut self, truth: &Truth, _rng: &mut ChaCha8Rng, out: &mut SensorFrame) {
        out.fins = Some(FinReport {
            deploy: truth.fin_deploy,
            deflection_rad: truth.fin_deflection,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::test_util::truth;
    use rand::SeedableRng;

    #[test]
    fn fin_sensor_reports_truth() {
        let mut s = FinPositionSensor;
        let mut t = truth(10.0);
        t.fin_deploy = 0.4;
        t.fin_deflection = [0.1, -0.2, 0.3, -0.05];
        let mut out = SensorFrame::default();
        s.sample_into(&t, &mut ChaCha8Rng::seed_from_u64(1), &mut out);
        assert_eq!(
            out.fins,
            Some(FinReport {
                deploy: 0.4,
                deflection_rad: [0.1, -0.2, 0.3, -0.05],
            })
        );
        assert_eq!(
            (out.imu, out.gnss, out.radar, out.gear),
            (None, None, None, None)
        );
        assert_eq!(
            (s.rate_hz(), s.latency_s(), s.seed_id()),
            (100.0, 0.01, 0x46494E)
        );
        assert_eq!(s.name(), "fins");
    }
}
