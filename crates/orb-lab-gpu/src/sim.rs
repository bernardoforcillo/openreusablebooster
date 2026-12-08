//! `BatchSim`: the batch facade that picks the GPU or the CPU backend behind
//! the `BatchBackend` API.

use crate::backend::BatchBackend;
use crate::config::{BatchConfig, EnvInit, EnvParams};
use crate::cpu::backend::CpuBackend;
use crate::error::BatchError;
use crate::gpu::backend::{GpuBackend, PassTime};
use crate::state::BatchState;
use std::fmt;

/// Backend selection of [`BatchSim::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// wgpu compute (f32); fails with `NoAdapter` without a usable GPU.
    Gpu,
    /// rayon (f64).
    Cpu,
    /// The GPU, or the CPU when no usable GPU adapter exists.
    Auto,
}

/// N independent boosters stepped in parallel on the chosen backend.
pub struct BatchSim {
    inner: Box<dyn BatchBackend>,
}

impl fmt::Debug for BatchSim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchSim")
            .field("backend", &self.inner.name())
            .field("n_envs", &self.inner.n_envs())
            .finish()
    }
}

impl BatchSim {
    /// Builds `n_envs` envs on `backend` and starts episode 1 of each with
    /// the sampled reset and seed `config.seed + i`.
    ///
    /// `Backend::Gpu` propagates `NoAdapter` (including a rejected software
    /// adapter). `Backend::Auto` falls back to the CPU on `NoAdapter` and
    /// prints `ORB Lab: no GPU adapter (<reason>), using the CPU backend` to
    /// stderr; any other GPU error is returned.
    pub fn new(
        config: &BatchConfig,
        n_envs: u32,
        backend: Backend,
    ) -> Result<BatchSim, BatchError> {
        let inner: Box<dyn BatchBackend> = match backend {
            Backend::Gpu => Box::new(GpuBackend::new(config, n_envs)?),
            Backend::Cpu => Box::new(CpuBackend::new(config, n_envs)?),
            Backend::Auto => match GpuBackend::new(config, n_envs) {
                Ok(g) => Box::new(g),
                Err(BatchError::NoAdapter(reason)) => {
                    eprintln!("ORB Lab: no GPU adapter ({reason}), using the CPU backend");
                    Box::new(CpuBackend::new(config, n_envs)?)
                }
                Err(e) => return Err(e),
            },
        };
        Ok(BatchSim { inner })
    }

    /// `"gpu"` or `"cpu"`.
    pub fn backend_name(&self) -> &'static str {
        self.inner.name()
    }

    /// The GPU adapter name, or `None` on the CPU backend.
    pub fn adapter_name(&self) -> Option<String> {
        self.inner.adapter_name()
    }

    pub fn n_envs(&self) -> u32 {
        self.inner.n_envs()
    }

    pub fn reset(&mut self, mask: &[u32], seeds: &[u64]) -> Result<(), BatchError> {
        self.inner.reset(mask, seeds)
    }

    pub fn reset_explicit(&mut self, mask: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        self.inner.reset_explicit(mask, inits)
    }

    pub fn write_params(&mut self, mask: &[u32], params: &[EnvParams]) -> Result<(), BatchError> {
        self.inner.write_params(mask, params)
    }

    pub fn set_actions(&mut self, actions: &[f32]) -> Result<(), BatchError> {
        self.inner.set_actions(actions)
    }

    pub fn step(&mut self, n_substeps: u32) -> Result<(), BatchError> {
        self.inner.step(n_substeps)
    }

    pub fn sync(&mut self) -> Result<(), BatchError> {
        self.inner.sync()
    }

    pub fn read_state(&mut self) -> Result<BatchState, BatchError> {
        self.inner.read_state()
    }

    pub fn read_obs(&mut self) -> Result<Vec<f32>, BatchError> {
        self.inner.read_obs()
    }

    /// The observations (`[N][OBS_DIM]`) and the noise-free signals
    /// (`[N][SIG_DIM]`) of every env, in one readback.
    pub fn read_outputs(&mut self, obs: &mut [f32], sig: &mut [f32]) -> Result<(), BatchError> {
        self.inner.read_outputs(obs, sig)
    }

    /// Starts a new episode of each env in `ids` (strictly increasing, each
    /// `< n_envs`) from the matching entry of `inits`, as `reset_explicit`
    /// does for a mask. The GPU uploads only `ids.len()` rows. See
    /// [`BatchBackend::reset_indexed`].
    pub fn reset_indexed(&mut self, ids: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        self.inner.reset_indexed(ids, inits)
    }

    /// The observation (`[ids.len()][OBS_DIM]`) and signal
    /// (`[ids.len()][SIG_DIM]`) rows of the envs in `ids`, in that order.
    /// See [`BatchBackend::read_rows`].
    pub fn read_rows(
        &mut self,
        ids: &[u32],
        obs: &mut [f32],
        sig: &mut [f32],
    ) -> Result<(), BatchError> {
        self.inner.read_rows(ids, obs, sig)
    }

    /// Turns on GPU pass timing; `Ok(false)` on the CPU backend or without
    /// `TIMESTAMP_QUERY`. See [`BatchBackend::enable_pass_timing`].
    pub fn enable_pass_timing(&mut self) -> Result<bool, BatchError> {
        self.inner.enable_pass_timing()
    }

    /// The accumulated GPU pass times, in first-seen label order.
    pub fn pass_times(&self) -> Vec<PassTime> {
        self.inner.pass_times()
    }

    pub fn clear_pass_times(&mut self) {
        self.inner.clear_pass_times()
    }

    /// The GPU backend, `None` on the CPU.
    #[allow(dead_code)] // Used by the device task (Piano 5b-perf Task 4).
    pub(crate) fn as_gpu(&mut self) -> Option<&mut GpuBackend> {
        self.inner.as_gpu()
    }
}
