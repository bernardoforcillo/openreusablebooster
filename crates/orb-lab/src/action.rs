//! Action manager: policy actions `[throttle, gimbal_pitch, gimbal_yaw, gear]`
//! in `[-1, 1]` mapped onto the simulator's 5 action slots.
//!
//! - `throttle_cmd = 0.5 * (c0 + 1)`
//! - `engine_on = (throttle_cmd > engine_cutoff) as f32`
//! - `gimbal = c * gimbal_scale * max_gimbal_rad`
//! - `gear = (c3 > 0) as f32`
//!
//! A NaN policy value stays NaN in every sim slot it drives, so the simulator's
//! sanitizer counts it as invalid; `±inf` is clipped to `±1` like any value.

use crate::LabError;
use crate::config::ActionConfig;
use rayon::prelude::*;

/// Re-declares `orb_lab_gpu::layout` constants (`u32`) as `usize` for indexing.
macro_rules! usize_layout {
    ($($name:ident),* $(,)?) => {
        $(const $name: usize = orb_lab_gpu::layout::$name as usize;)*
    };
}

usize_layout!(
    ACT_ENGINE_ON,
    ACT_THROTTLE,
    ACT_GIMBAL_PITCH,
    ACT_GIMBAL_YAW,
    ACT_GEAR,
    ACT_DIM,
);

/// Number of floats in a policy action.
pub const POLICY_ACT_DIM: usize = 4;

/// Maps policy actions onto sim actions and keeps the last two clipped actions.
pub struct ActionManager {
    n_envs: usize,
    engine_cutoff: f32,
    gimbal_rad: f32,
    current: Vec<f32>,
    prev: Vec<f32>,
}

/// `1.0` if `cond`, `0.0` otherwise, NaN if `v` is NaN.
fn flag(v: f32, cond: bool) -> f32 {
    if v.is_nan() {
        f32::NAN
    } else if cond {
        1.0
    } else {
        0.0
    }
}

impl ActionManager {
    pub fn new(cfg: &ActionConfig, n_envs: usize, max_gimbal_rad: f32) -> Result<Self, LabError> {
        let gimbal_rad = cfg.gimbal_scale * max_gimbal_rad;
        if !gimbal_rad.is_finite() || gimbal_rad <= 0.0 {
            return Err(LabError::Config(format!(
                "gimbal range must be finite and > 0, got {gimbal_rad} rad"
            )));
        }
        Ok(Self {
            n_envs,
            engine_cutoff: cfg.engine_cutoff,
            gimbal_rad,
            current: vec![0.0; n_envs * POLICY_ACT_DIM],
            prev: vec![0.0; n_envs * POLICY_ACT_DIM],
        })
    }

    pub fn act_dim(&self) -> usize {
        POLICY_ACT_DIM
    }

    /// Clipped policy actions of the latest `process` call.
    pub fn current(&self) -> &[f32] {
        &self.current
    }

    /// Clipped policy actions of the call before the latest one.
    pub fn prev(&self) -> &[f32] {
        &self.prev
    }

    /// Maps `policy` (`[N*4]`) onto `sim` (`[N*5]`).
    pub fn process(&mut self, policy: &[f32], sim: &mut [f32]) -> Result<(), LabError> {
        let (want_p, want_s) = (self.n_envs * POLICY_ACT_DIM, self.n_envs * ACT_DIM);
        let (expected, got) = if policy.len() != want_p {
            (want_p, policy.len())
        } else {
            (want_s, sim.len())
        };
        if expected != got {
            return Err(LabError::LengthMismatch {
                what: "actions",
                expected,
                got,
            });
        }
        std::mem::swap(&mut self.current, &mut self.prev);
        let (cutoff, gimbal_rad) = (self.engine_cutoff, self.gimbal_rad);
        policy
            .par_chunks_exact(POLICY_ACT_DIM)
            .zip(self.current.par_chunks_exact_mut(POLICY_ACT_DIM))
            .zip(sim.par_chunks_exact_mut(ACT_DIM))
            .for_each(|((p, c), s)| {
                for (ci, pi) in c.iter_mut().zip(p) {
                    // `clamp` keeps NaN.
                    *ci = pi.clamp(-1.0, 1.0);
                }
                let throttle = 0.5 * (c[0] + 1.0);
                s[ACT_THROTTLE] = throttle;
                s[ACT_ENGINE_ON] = flag(throttle, throttle > cutoff);
                s[ACT_GIMBAL_PITCH] = c[1] * gimbal_rad;
                s[ACT_GIMBAL_YAW] = c[2] * gimbal_rad;
                s[ACT_GEAR] = flag(c[3], c[3] > 0.0);
            });
        Ok(())
    }

    /// Zeroes the stored actions (`current` and `prev`) of the listed envs.
    pub fn reset_rows(&mut self, ids: &[u32]) {
        for &id in ids {
            let r = id as usize * POLICY_ACT_DIM..(id as usize + 1) * POLICY_ACT_DIM;
            self.current[r.clone()].fill(0.0);
            self.prev[r].fill(0.0);
        }
    }
}
