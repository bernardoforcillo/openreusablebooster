//! `BatchSim`: the batch facade that picks the GPU or the CPU backend behind
//! the `BatchBackend` API.

use crate::backend::BatchBackend;
use crate::config::{BatchConfig, EnvInit, EnvParams};
use crate::cpu::backend::CpuBackend;
use crate::error::BatchError;
use crate::gpu::backend::{GpuBackend, PassTime};
use crate::gpu::task::DeviceTask;
use crate::state::BatchState;
use crate::task::DeviceTaskSpec;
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
    /// The device task, once `enable_device_task` succeeded.
    task: Option<DeviceTask>,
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
        Ok(BatchSim { inner, task: None })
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

    /// Builds the device task of `spec` (Piano 5b-perf Decision 1) next to
    /// the GPU backend, replacing any earlier one. Every env's task state
    /// is undefined until `task_reset`. The CPU backend returns
    /// `Unsupported`.
    pub fn enable_device_task(&mut self, spec: &DeviceTaskSpec) -> Result<(), BatchError> {
        spec.validate()?;
        let Some(gpu) = self.inner.as_gpu() else {
            return Err(BatchError::Unsupported(
                "device task needs the gpu backend".into(),
            ));
        };
        self.task = Some(DeviceTask::new(gpu, spec)?);
        Ok(())
    }

    pub fn has_device_task(&self) -> bool {
        self.task.is_some()
    }

    /// The enabled device task's spec.
    pub fn device_task_spec(&self) -> Option<&DeviceTaskSpec> {
        self.task.as_ref().map(DeviceTask::spec)
    }

    fn task_parts(&mut self) -> Result<(&DeviceTask, &mut GpuBackend), BatchError> {
        let not_enabled = || BatchError::InvalidConfig("device task not enabled".into());
        let task = self.task.as_ref().ok_or_else(not_enabled)?;
        let gpu = self.inner.as_gpu().ok_or_else(not_enabled)?;
        Ok((task, gpu))
    }

    /// One policy step on the device: the action kernel on `policy_actions`
    /// (`[N][4]`), `decimation` physics ticks, the task kernel, then one
    /// readback of the compact rows `[N][out_dim]` (obs and reward as f32
    /// bits, then the status word, see [`crate::task`]).
    pub fn task_step(
        &mut self,
        policy_actions: &[f32],
        decimation: u32,
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.step(gpu, policy_actions, decimation, rows)
    }

    /// The compensated episode sums (`hi + lo`) of the envs in `ids`,
    /// `[ids.len()][n_terms]`. Call after `task_step` and before
    /// `task_reset` of those envs.
    pub fn task_episode_sums(&mut self, ids: &[u32], sums: &mut [f64]) -> Result<(), BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.episode_sums(gpu, ids, sums)
    }

    /// Starts a new episode of each env in `ids` (strictly increasing):
    /// `reset_indexed`, then the task reset (state, the frame ring filled
    /// with the reset frame, zero previous action, `latency_steps` clamped
    /// to `latency_max`), then one readback of their rows `[k][out_dim]`.
    pub fn task_reset(
        &mut self,
        ids: &[u32],
        inits: &[EnvInit],
        latency_steps: &[u32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.reset(gpu, ids, inits, latency_steps, rows)
    }

    /// Test hook: writes synthetic `[N][OBS_DIM]` / `[N][SIG_DIM]` rows into
    /// the backend's output buffer, then runs the action and task kernels
    /// without physics and reads `[N][out_dim]` rows.
    #[doc(hidden)]
    pub fn debug_task_eval(
        &mut self,
        raw: &[f32],
        sig: &[f32],
        policy_actions: &[f32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.debug_eval(gpu, raw, sig, policy_actions, rows)
    }

    /// Test hook: synthetic rows as in `debug_task_eval`, then the task
    /// reset of every env with `latency_steps` (`[N]`), and `[N][out_dim]`
    /// rows.
    #[doc(hidden)]
    pub fn debug_task_reset(
        &mut self,
        raw: &[f32],
        sig: &[f32],
        latency_steps: &[u32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.debug_reset(gpu, raw, sig, latency_steps, rows)
    }

    /// Test hook: the sim action buffer `[N][ACT_DIM]` the device wrote.
    #[doc(hidden)]
    pub fn debug_read_actions(&mut self) -> Result<Vec<f32>, BatchError> {
        let (task, gpu) = self.task_parts()?;
        task.debug_read_actions(gpu)
    }
}
