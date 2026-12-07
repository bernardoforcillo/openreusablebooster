//! The batched policy interface and the uniform random policy.

use crate::LabError;
use orb_lab_gpu::layout::PURPOSE_POLICY;
use orb_lab_gpu::rng::{counter, key_from_seed, uniforms4};
use rayon::prelude::*;

/// A batched policy: `obs` is `[N·obs_dim]` and `actions` is `[N·act_dim]`,
/// both row-major.
pub trait Policy {
    /// Writes the actions of every env for the observations `obs`.
    fn act(&mut self, obs: &[f32], actions: &mut [f32]) -> Result<(), LabError>;

    /// Called after each step with `done[i] = terminated[i] | truncated[i]`,
    /// so a recurrent policy can clear the state of the envs that reset.
    fn reset_envs(&mut self, _done: &[u8]) {}
}

/// Actions uniform in `[-1, 1)`. Env `e`'s actions at policy call `k` are
/// `2u − 1` with `u = uniforms4(key_from_seed(seed), counter(e, k, 0,
/// PURPOSE_POLICY, b))`, one Philox block `b` per 4 actions.
#[derive(Debug, Clone)]
pub struct RandomPolicy {
    n_envs: usize,
    act_dim: usize,
    key: [u32; 2],
    calls: u32,
}

impl RandomPolicy {
    pub fn new(n_envs: usize, act_dim: usize, seed: u64) -> RandomPolicy {
        RandomPolicy {
            n_envs,
            act_dim,
            key: key_from_seed(seed),
            calls: 0,
        }
    }
}

impl Policy for RandomPolicy {
    fn act(&mut self, _obs: &[f32], actions: &mut [f32]) -> Result<(), LabError> {
        let expected = self.n_envs * self.act_dim;
        if actions.len() != expected {
            return Err(LabError::LengthMismatch {
                what: "actions",
                expected,
                got: actions.len(),
            });
        }
        let (key, k) = (self.key, self.calls);
        if self.act_dim > 0 {
            actions
                .par_chunks_mut(self.act_dim)
                .enumerate()
                .for_each(|(e, row)| {
                    for (b, lanes) in row.chunks_mut(4).enumerate() {
                        let u = uniforms4(key, counter(e as u32, k, 0, PURPOSE_POLICY, b as u32))
                            .map(f64::from);
                        for (a, u) in lanes.iter_mut().zip(u) {
                            *a = (2.0 * u - 1.0) as f32;
                        }
                    }
                });
        }
        self.calls = self.calls.wrapping_add(1);
        Ok(())
    }
}
