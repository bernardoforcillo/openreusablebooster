//! Success-driven curriculum: the reset envelope grows from `easy` to the
//! full task envelope as the landing rate of the current level passes the
//! threshold (Decision 14).

use crate::config::{CurriculumConfig, EnvelopeConfig};

/// The curriculum state. The level is `start_level + k·step` (capped at 1),
/// recomputed from the step count `k`, so it never accumulates rounding.
#[derive(Debug, Clone)]
pub struct Curriculum {
    enabled: bool,
    start_level: f64,
    step: f64,
    success_threshold: f64,
    window: u32,
    easy: EnvelopeConfig,
    full: EnvelopeConfig,
    steps: u32,
    level: f64,
    ended: u32,
    landed: u32,
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    // Exact at both ends: t = 0 gives a, t = 1 gives b.
    (1.0 - t) * a + t * b
}

fn lerp2(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]
}

impl Curriculum {
    /// A curriculum from `cfg` towards the full envelope `full`; disabled, it
    /// stays at level 1 (the full envelope).
    pub fn new(cfg: &CurriculumConfig, full: &EnvelopeConfig) -> Self {
        let level = if cfg.enabled {
            cfg.start_level.clamp(0.0, 1.0)
        } else {
            1.0
        };
        Curriculum {
            enabled: cfg.enabled,
            start_level: level,
            step: cfg.step,
            success_threshold: cfg.success_threshold,
            window: cfg.window.max(1),
            easy: cfg.easy.clone(),
            full: full.clone(),
            steps: 0,
            level,
            ended: 0,
            landed: 0,
        }
    }

    /// The current level in `[0, 1]` (1.0 when disabled).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// The envelope of the current level: every numeric field lerped from
    /// `easy` to `full`, `gear_pos` from `full`.
    pub fn envelope(&self) -> EnvelopeConfig {
        let (e, f, t) = (&self.easy, &self.full, self.level);
        EnvelopeConfig {
            alt_m: lerp2(e.alt_m, f.alt_m, t),
            descent_mps: lerp2(e.descent_mps, f.descent_mps, t),
            horiz_speed_max_mps: lerp(e.horiz_speed_max_mps, f.horiz_speed_max_mps, t),
            offset_radius_m: lerp(e.offset_radius_m, f.offset_radius_m, t),
            iip_error_radius_m: lerp(e.iip_error_radius_m, f.iip_error_radius_m, t),
            tilt_max_deg: lerp(e.tilt_max_deg, f.tilt_max_deg, t),
            tilt_jitter_deg: lerp(e.tilt_jitter_deg, f.tilt_jitter_deg, t),
            omega_max_deg_s: lerp(e.omega_max_deg_s, f.omega_max_deg_s, t),
            prop_kg: lerp2(e.prop_kg, f.prop_kg, t),
            gear_pos: f.gear_pos,
        }
    }

    /// Counts one ended episode that started at level `start_level`.
    /// Episodes from another level are ignored (exact compare: both values
    /// come from the stored level). When `window` episodes are counted, the
    /// level grows by `step` (capped at 1) if the landed share reaches the
    /// threshold, and the counters reset.
    pub fn record(&mut self, landed: bool, start_level: f64) {
        if !self.enabled || start_level != self.level {
            return;
        }
        self.ended += 1;
        self.landed += u32::from(landed);
        if self.ended < self.window {
            return;
        }
        let rate = f64::from(self.landed) / f64::from(self.ended);
        self.ended = 0;
        self.landed = 0;
        if rate >= self.success_threshold && self.level < 1.0 {
            self.steps += 1;
            self.level = (self.start_level + f64::from(self.steps) * self.step).min(1.0);
        }
    }
}
