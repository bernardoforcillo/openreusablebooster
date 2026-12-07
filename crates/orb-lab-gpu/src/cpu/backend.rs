//! rayon CPU batch backend (f64): the batch reference of the GPU backend and
//! the fallback on machines without a usable GPU (Decision 16).
//!
//! Every env is an independent `CpuEnv` stepped by `cpu::dynamics::substep`;
//! rayon only distributes whole envs over threads, so results are
//! bit-identical whatever the thread count.

use crate::backend::{BatchBackend, check_indexed_ids, check_row_ids};
use crate::config::{BatchConfig, EnvInit, EnvParams};
use crate::cpu::actuators::{delay_ticks, loss_onset_tick};
use crate::cpu::dynamics::{CpuEnv, CpuModel, apply_actions, substep};
use crate::cpu::obs::{observe, signals};
use crate::cpu::reset::sample_init;
use crate::error::BatchError;
use crate::layout::{ACT_DIM, MAX_ENVS, OBS_DIM, OUT_DIM, SIG_DIM};
use crate::rng::key_from_seed;
use crate::state::BatchState;
use rayon::prelude::*;

const ACT: usize = ACT_DIM as usize;
const OBS: usize = OBS_DIM as usize;
const SIG: usize = SIG_DIM as usize;
const OUT: usize = OUT_DIM as usize;

/// The CPU implementation of [`BatchBackend`].
#[derive(Debug, Clone)]
pub struct CpuBackend {
    model: CpuModel,
    envs: Vec<CpuEnv>,
    /// Raw actions, `[n][ACT_DIM]` row-major, as last given to `set_actions`.
    actions: Vec<f32>,
    /// A `set_actions` not yet applied by a `step` (Decision 11).
    actions_pending: bool,
    /// Observations and signals, `[n][OUT_DIM]` row-major (obs in columns
    /// `0..OBS_DIM`, signals after them).
    obs: Vec<f32>,
}

fn check_len(what: &'static str, expected: usize, got: usize) -> Result<(), BatchError> {
    if expected == got {
        Ok(())
    } else {
        Err(BatchError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

/// A freshly reset env for episode `episode_id`, sampled with the key of
/// `seed` (Task 9 table).
fn sampled_env(m: &CpuModel, env_id: u32, episode_id: u32, seed: u64) -> CpuEnv {
    let (ic, params) = sample_init(&m.cfg, key_from_seed(seed), env_id, episode_id);
    CpuEnv::from_init(m, &EnvInit { ic, params, seed }, episode_id)
}

impl CpuBackend {
    /// Validates `cfg` and `n_envs` (`EnvCount` outside `1..=MAX_ENVS`) and
    /// starts episode 1 of every env with
    /// `reset(&[1; n], &[cfg.seed + i])` (wrapping).
    pub fn new(cfg: &BatchConfig, n_envs: u32) -> Result<CpuBackend, BatchError> {
        if !(1..=MAX_ENVS).contains(&n_envs) {
            return Err(BatchError::EnvCount {
                n: n_envs,
                max: MAX_ENVS,
            });
        }
        let model = CpuModel::new(cfg)?;
        let n = n_envs as usize;
        let envs = (0..n_envs)
            .into_par_iter()
            .map(|i| sampled_env(&model, i, 1, cfg.seed.wrapping_add(u64::from(i))))
            .collect();
        let mut b = CpuBackend {
            model,
            envs,
            actions: vec![0.0; n * ACT],
            actions_pending: false,
            obs: vec![0.0; n * OUT],
        };
        b.observe_masked(None);
        Ok(b)
    }

    /// The shared model of the batch.
    pub fn model(&self) -> &CpuModel {
        &self.model
    }

    /// The per-env states.
    pub fn envs(&self) -> &[CpuEnv] {
        &self.envs
    }

    fn n(&self) -> usize {
        self.envs.len()
    }

    /// Recomputes the observation of every env selected by `mask`
    /// (all envs for `None`).
    fn observe_masked(&mut self, mask: Option<&[u32]>) {
        let m = &self.model;
        self.envs
            .par_iter()
            .zip(self.obs.par_chunks_mut(OUT))
            .enumerate()
            .filter(|(i, _)| mask.is_none_or(|mk| mk[*i] != 0))
            .for_each(|(i, (env, out))| {
                let (o, s) = out.split_at_mut(OBS);
                observe(m, env, i as u32, o);
                signals(m, env, s);
            });
    }
}

impl BatchBackend for CpuBackend {
    fn n_envs(&self) -> u32 {
        self.envs.len() as u32
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    /// Starts a new episode (`episode_id + 1`) of every masked env, sampled
    /// by `sample_init` with the key of `seeds[i]`.
    fn reset(&mut self, mask: &[u32], seeds: &[u64]) -> Result<(), BatchError> {
        check_len("mask", self.n(), mask.len())?;
        check_len("seeds", self.n(), seeds.len())?;
        let m = &self.model;
        self.envs
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| mask[*i] != 0)
            .for_each(|(i, env)| {
                let episode = env.episode_id.wrapping_add(1);
                *env = sampled_env(m, i as u32, episode, seeds[i]);
            });
        self.observe_masked(Some(mask));
        Ok(())
    }

    /// Starts a new episode (`episode_id + 1`) of every masked env from the
    /// given initial condition and parameters. Masked inits are validated
    /// first, so an error changes nothing.
    fn reset_explicit(&mut self, mask: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        check_len("mask", self.n(), mask.len())?;
        check_len("inits", self.n(), inits.len())?;
        for (init, _) in inits.iter().zip(mask).filter(|(_, mk)| **mk != 0) {
            init.ic.validate()?;
            init.params.validate()?;
        }
        let m = &self.model;
        self.envs
            .par_iter_mut()
            .zip(inits)
            .zip(mask)
            .filter(|(_, mk)| **mk != 0)
            .for_each(|((env, init), _)| {
                *env = CpuEnv::from_init(m, init, env.episode_id.wrapping_add(1));
            });
        self.observe_masked(Some(mask));
        Ok(())
    }

    /// Replaces the parameters of every masked env at once: `params`,
    /// `delay_ticks`, `loss_onset_tick` and the actuator constants
    /// `throttle.tau`, `throttle.ignition_delay` and `gimbal.tau`, and the
    /// gear lock failure (the GPU rewrites the `PF_*` rows, `SU_IGN_TICKS`,
    /// `SU_DELAY_TICKS`, `SU_LOSS_ONSET_TICK` and `SU_GEAR_LOCK_FAILS`).
    /// The rest of the state, including
    /// `since_action`, is kept. Observations are unchanged
    /// until the next `step` or reset.
    fn write_params(&mut self, mask: &[u32], params: &[EnvParams]) -> Result<(), BatchError> {
        check_len("mask", self.n(), mask.len())?;
        check_len("params", self.n(), params.len())?;
        for (p, _) in params.iter().zip(mask).filter(|(_, mk)| **mk != 0) {
            p.validate()?;
        }
        let hz = self.model.cfg.physics_hz;
        self.envs
            .par_iter_mut()
            .zip(params)
            .zip(mask)
            .filter(|(_, mk)| **mk != 0)
            .for_each(|((env, p), _)| {
                env.params = p.clone();
                env.delay_ticks = delay_ticks(p.cmd_delay_s, hz);
                env.loss_onset_tick = loss_onset_tick(p.thrust_loss_onset_s, hz);
                env.throttle.tau = p.throttle_tau_s;
                env.throttle.ignition_delay = p.ignition_delay_s.max(0.0);
                env.gimbal.tau = p.gimbal_tau_s;
                env.gear.set_lock_failure(p.gear_lock_fails);
            });
        Ok(())
    }

    /// Stores the raw actions; the next `step` applies them once per env.
    fn set_actions(&mut self, actions: &[f32]) -> Result<(), BatchError> {
        check_len("actions", self.n() * ACT, actions.len())?;
        self.actions.copy_from_slice(actions);
        self.actions_pending = true;
        Ok(())
    }

    /// Advances every env by `n_substeps` ticks. Pending actions are applied
    /// once, before the first tick; `step(0)` is a no-op (pending actions
    /// stay pending).
    fn step(&mut self, n_substeps: u32) -> Result<(), BatchError> {
        if n_substeps == 0 {
            return Ok(());
        }
        let m = &self.model;
        let pending = self.actions_pending;
        self.envs
            .par_iter_mut()
            .zip(self.actions.par_chunks(ACT))
            .for_each(|(env, raw)| {
                if pending {
                    let raw: &[f32; ACT] = raw.try_into().expect("action row");
                    apply_actions(m, env, raw);
                }
                for _ in 0..n_substeps {
                    substep(m, env);
                }
            });
        self.actions_pending = false;
        self.observe_masked(None);
        Ok(())
    }

    fn sync(&mut self) -> Result<(), BatchError> {
        Ok(())
    }

    fn read_state(&mut self) -> Result<BatchState, BatchError> {
        Ok(BatchState {
            envs: self.envs.par_iter().map(CpuEnv::to_state).collect(),
        })
    }

    fn read_obs(&mut self) -> Result<Vec<f32>, BatchError> {
        Ok(self
            .obs
            .chunks(OUT)
            .flat_map(|row| &row[..OBS])
            .copied()
            .collect())
    }

    fn read_outputs(&mut self, obs: &mut [f32], sig: &mut [f32]) -> Result<(), BatchError> {
        check_len("obs", self.n() * OBS, obs.len())?;
        check_len("sig", self.n() * SIG, sig.len())?;
        for ((row, o), s) in self
            .obs
            .chunks(OUT)
            .zip(obs.chunks_mut(OBS))
            .zip(sig.chunks_mut(SIG))
        {
            o.copy_from_slice(&row[..OBS]);
            s.copy_from_slice(&row[OBS..]);
        }
        Ok(())
    }

    /// `reset_explicit` for the envs of `ids` only: the envs are picked by a
    /// merge of the sorted ids with the env list, then rebuilt and observed
    /// in parallel.
    fn reset_indexed(&mut self, ids: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        check_indexed_ids(ids, self.n_envs())?;
        check_len("inits", ids.len(), inits.len())?;
        for init in inits {
            init.ic.validate()?;
            init.params.validate()?;
        }
        let mut picked = Vec::with_capacity(ids.len());
        let mut next = ids.iter().zip(inits).peekable();
        for (i, (env, out)) in self
            .envs
            .iter_mut()
            .zip(self.obs.chunks_mut(OUT))
            .enumerate()
        {
            let Some(&(&id, init)) = next.peek() else {
                break;
            };
            if id as usize == i {
                picked.push((id, env, out, init));
                next.next();
            }
        }
        let m = &self.model;
        picked.into_par_iter().for_each(|(id, env, out, init)| {
            *env = CpuEnv::from_init(m, init, env.episode_id.wrapping_add(1));
            let (o, s) = out.split_at_mut(OBS);
            observe(m, env, id, o);
            signals(m, env, s);
        });
        Ok(())
    }

    fn read_rows(
        &mut self,
        ids: &[u32],
        obs: &mut [f32],
        sig: &mut [f32],
    ) -> Result<(), BatchError> {
        check_len("obs", ids.len() * OBS, obs.len())?;
        check_len("sig", ids.len() * SIG, sig.len())?;
        check_row_ids(ids, self.n_envs())?;
        for ((&id, o), s) in ids.iter().zip(obs.chunks_mut(OBS)).zip(sig.chunks_mut(SIG)) {
            let row = &self.obs[id as usize * OUT..(id as usize + 1) * OUT];
            o.copy_from_slice(&row[..OBS]);
            s.copy_from_slice(&row[OBS..]);
        }
        Ok(())
    }
}
