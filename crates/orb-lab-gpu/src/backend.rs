//! The batch backend interface shared by the GPU and CPU implementations.

use crate::config::{EnvInit, EnvParams};
use crate::error::BatchError;
use crate::gpu::backend::{GpuBackend, PassTime};
use crate::state::BatchState;

pub trait BatchBackend {
    fn n_envs(&self) -> u32;
    fn name(&self) -> &'static str; // "gpu" | "cpu"
    /// The GPU adapter name; `None` on the CPU backend.
    fn adapter_name(&self) -> Option<String> {
        None
    }
    fn reset(&mut self, mask: &[u32], seeds: &[u64]) -> Result<(), BatchError>;
    fn reset_explicit(&mut self, mask: &[u32], inits: &[EnvInit]) -> Result<(), BatchError>;
    fn write_params(&mut self, mask: &[u32], params: &[EnvParams]) -> Result<(), BatchError>;
    fn set_actions(&mut self, actions: &[f32]) -> Result<(), BatchError>;
    fn step(&mut self, n_substeps: u32) -> Result<(), BatchError>;
    /// Waits until all submitted work has finished (GPU: device poll; CPU: no-op).
    fn sync(&mut self) -> Result<(), BatchError>;
    fn read_state(&mut self) -> Result<BatchState, BatchError>;
    fn read_obs(&mut self) -> Result<Vec<f32>, BatchError>;
    /// Reads the observations (`obs`, `[N][OBS_DIM]`) and the noise-free
    /// signals (`sig`, `[N][SIG_DIM]`) of every env in one readback.
    /// `LengthMismatch { what: "obs" | "sig" }` on a wrong slice length.
    fn read_outputs(&mut self, obs: &mut [f32], sig: &mut [f32]) -> Result<(), BatchError>;
    /// Starts a new episode of each env in `ids` from the matching entry of
    /// `inits`, with the semantics of `reset_explicit` for those envs
    /// (`episode_id + 1`, every `EnvParams` field written, the episode
    /// monitor cleared, observations and signals recomputed).
    ///
    /// `ids` must be strictly increasing and below `n_envs`, otherwise
    /// `InvalidConfig("reset_indexed: ids must be strictly increasing and <
    /// n_envs")`; `LengthMismatch { what: "inits" }` when
    /// `inits.len() != ids.len()`. Every init is validated first, so an
    /// error changes nothing. Empty `ids` is a no-op.
    fn reset_indexed(&mut self, ids: &[u32], inits: &[EnvInit]) -> Result<(), BatchError>;
    /// Reads the observation and signal rows of the envs in `ids`, in the
    /// order of `ids` (`obs`: `[ids.len()][OBS_DIM]`, `sig`:
    /// `[ids.len()][SIG_DIM]`). `LengthMismatch { what: "obs" | "sig" }` on a
    /// wrong slice length; `InvalidConfig` for an id `>= n_envs`. Ids may
    /// repeat and come in any order.
    fn read_rows(
        &mut self,
        ids: &[u32],
        obs: &mut [f32],
        sig: &mut [f32],
    ) -> Result<(), BatchError>;
    /// Turns on GPU pass timing (timestamp queries around the compute
    /// passes of every later `step`) and returns whether it is available.
    /// Results never depend on it, but each timed `step` waits for its
    /// timestamps, so timed runs do not measure throughput. The CPU
    /// backend has no passes: `Ok(false)`.
    fn enable_pass_timing(&mut self) -> Result<bool, BatchError> {
        Ok(false)
    }
    /// The accumulated pass times, in first-seen label order; empty while
    /// timing is off and on the CPU backend.
    fn pass_times(&self) -> Vec<PassTime> {
        Vec::new()
    }
    /// Clears the accumulated pass times (timing stays as it is).
    fn clear_pass_times(&mut self) {}
    /// The GPU backend behind this trait object, `None` on the CPU.
    fn as_gpu(&mut self) -> Option<&mut GpuBackend> {
        None
    }
}

/// The error of `reset_indexed` for ids that are not strictly increasing or
/// not below `n_envs`.
pub(crate) fn check_indexed_ids(ids: &[u32], n_envs: u32) -> Result<(), BatchError> {
    let increasing = ids.windows(2).all(|w| w[0] < w[1]);
    if increasing && ids.last().is_none_or(|&id| id < n_envs) {
        Ok(())
    } else {
        Err(BatchError::InvalidConfig(
            "reset_indexed: ids must be strictly increasing and < n_envs".into(),
        ))
    }
}

/// The error of `read_rows` for an id not below `n_envs`.
pub(crate) fn check_row_ids(ids: &[u32], n_envs: u32) -> Result<(), BatchError> {
    match ids.iter().find(|&&id| id >= n_envs) {
        None => Ok(()),
        Some(id) => Err(BatchError::InvalidConfig(format!(
            "read_rows: id {id} must be < n_envs ({n_envs})"
        ))),
    }
}
