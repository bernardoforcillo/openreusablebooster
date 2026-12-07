//! The batch backend interface shared by the GPU and CPU implementations.

use crate::config::{EnvInit, EnvParams};
use crate::error::BatchError;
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
}
