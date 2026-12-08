//! `VecEnv`: the vectorized task environment with same-step auto-reset.
//!
//! Each policy step runs the action manager, `set_actions`, `step(decimation)`
//! and one readback of the observation and signal rows; then, per env and in
//! parallel, the termination and reward managers and the observation update.
//! Envs that are done get their terminal observation in `info.final_obs`
//! (with `info.final_mask = 1`), an `EpisodeRecord`, and a new episode
//! sampled by the event manager from the curriculum's envelope, so `obs`
//! already holds the reset observation (Decision 2). Every aggregate (records,
//! curriculum) is folded in env order, so the rayon thread count never
//! changes a result.
//!
//! On the GPU backend the managers run on the device by default (Piano
//! 5b-perf Decision 13): `task_step` maps the actions, steps the physics,
//! evaluates terminations, rewards and observations in WGSL and reads back
//! one compact row per env (obs, reward, status word); the host decodes the
//! rows, keeps `ret`, `len` and the records, samples the events and runs
//! the curriculum. The host managers stay the CPU path and the reference
//! the device path is tested against (`tests/device_managers.rs`).

use crate::LabError;
use crate::action::{ActionManager, POLICY_ACT_DIM};
use crate::config::TaskConfig;
use crate::curriculum::Curriculum;
use crate::device::device_spec;
use crate::events::{EpisodeSetup, EventManager, EventSetup, Fault};
use crate::obs::{ObsInput, ObsLayout, ObservationManager};
use crate::reward::{
    RewardEnvState, RewardInput, RewardSet, RewardVehicle, reset_reward_state, reward_env,
};
use crate::termination::{self, EndReason, Outcome, TermEnvState};
use orb_lab_gpu::task::{
    TASK_OUT_EXTRA, WORD_CONTACT, WORD_LANDED, WORD_REASON_MASK, WORD_REASON_SHIFT,
    WORD_TERMINATED, WORD_TRUNCATED,
};
use orb_lab_gpu::{Backend, BatchSim, EnvInit, KernelOpts, PassTime, layout};
use rayon::prelude::*;
use std::fmt;

const OBS_DIM: usize = layout::OBS_DIM as usize;
const SIG_DIM: usize = layout::SIG_DIM as usize;
const SIM_ACT_DIM: usize = layout::ACT_DIM as usize;
const SIG_ALT: usize = layout::SIG_ALT as usize;
const SIG_FIRST_CONTACT_T: usize = layout::SIG_FIRST_CONTACT_T as usize;

/// Where the task managers (actions, terminations, rewards, observations)
/// run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Managers {
    /// `Device` on the GPU backend, `Host` on the CPU backend.
    #[default]
    Auto,
    /// The host managers (rayon), on either backend.
    Host,
    /// The device task module (WGSL); GPU backend only.
    Device,
}

/// Options of [`VecEnv::with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VecEnvOptions {
    pub managers: Managers,
    /// Read the noise-free signal rows every step (`signals()`). With
    /// `false`, `signals()` is empty and the device path skips that
    /// readback (Piano 5b-perf Decision 12).
    pub read_signals: bool,
    /// Simulator kernel options (`BatchConfig.kernel`).
    pub kernel: KernelOpts,
}

impl Default for VecEnvOptions {
    fn default() -> Self {
        VecEnvOptions {
            managers: Managers::Auto,
            read_signals: true,
            kernel: KernelOpts::default(),
        }
    }
}

/// Per-env extras of one step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepInfo {
    /// `[N]`: the `EndReason` code of the env's episode end, 0 while running.
    pub end_reason: Vec<u8>,
    /// `[N·obs_dim]`: the terminal observation; a row is valid only where
    /// `final_mask` is 1 (other rows hold stale data).
    pub final_obs: Vec<f32>,
    /// `[N]`: 1 where the env's episode ended in this step.
    pub final_mask: Vec<u8>,
}

/// The outputs of `reset` and `step`, allocated once and reused.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBuffers {
    /// `[N·obs_dim]`: the policy observation (after any auto-reset).
    pub obs: Vec<f32>,
    /// `[N]`.
    pub reward: Vec<f32>,
    /// `[N]`: 1 where the episode ended by the dynamics (every end but Timeout).
    pub terminated: Vec<u8>,
    /// `[N]`: 1 where the episode was cut by the timeout.
    pub truncated: Vec<u8>,
    pub info: StepInfo,
}

impl StepBuffers {
    /// Zeroed buffers sized for `env`.
    pub fn new(env: &VecEnv) -> StepBuffers {
        let (n, od) = (env.n_envs(), env.obs_dim());
        StepBuffers {
            obs: vec![0.0; n * od],
            reward: vec![0.0; n],
            terminated: vec![0; n],
            truncated: vec![0; n],
            info: StepInfo {
                end_reason: vec![0; n],
                final_obs: vec![0.0; n * od],
                final_mask: vec![0; n],
            },
        }
    }
}

/// One ended episode.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeRecord {
    pub env: u32,
    /// The env's 0-based episode count since `VecEnv::new`.
    pub index: u32,
    pub reason: EndReason,
    pub landed: bool,
    /// Sum of the step rewards.
    pub ret: f64,
    /// Policy steps.
    pub len: u32,
    /// Per-term sums of the weighted values, in `term_names` order.
    pub terms: Vec<f64>,
    pub fault: Fault,
}

/// Per-env episode bookkeeping.
#[derive(Debug, Clone, Copy)]
struct EnvSlot {
    term: TermEnvState,
    rew: RewardEnvState,
    ret: f64,
    len: u32,
    /// Episodes started since `new`; the current one has index `started - 1`.
    started: u32,
    /// Curriculum level at the episode's reset.
    start_level: f64,
    fault: Fault,
    outcome: Outcome,
}

impl EnvSlot {
    const EMPTY: EnvSlot = EnvSlot {
        term: TermEnvState {
            alt0_m: 0.0,
            steps: 0,
        },
        rew: RewardEnvState {
            phi_prev: 0.0,
            touchdown_paid: false,
            invalid_prev: 0.0,
        },
        ret: 0.0,
        len: 0,
        started: 0,
        start_level: 0.0,
        fault: Fault::None,
        outcome: Outcome::RUNNING,
    };
}

/// N envs of one task on one backend.
pub struct VecEnv {
    task: TaskConfig,
    sim: BatchSim,
    n: usize,
    decimation: u32,
    max_steps: u32,
    obs: ObservationManager,
    act: ActionManager,
    rewards: RewardSet,
    events: EventManager,
    curriculum: Curriculum,
    slots: Vec<EnvSlot>,
    /// `max(n_terms, 1)`: the row stride of `term_vals` and `term_sums`.
    term_stride: usize,
    /// `[N·term_stride]`: the weighted terms of the last step.
    term_vals: Vec<f32>,
    /// `[N·term_stride]`: the per-episode term sums.
    term_sums: Vec<f64>,
    raw: Vec<f32>,
    sig: Vec<f32>,
    sim_act: Vec<f32>,
    /// `[N]` zeros: no fill in a step's observation update.
    no_fill: Vec<u8>,
    /// `[N·4]` zeros: the previous action of a reset env.
    zero_act: Vec<f32>,
    ids: Vec<u32>,
    setups: Vec<EpisodeSetup>,
    inits: Vec<EnvInit>,
    rows_obs: Vec<f32>,
    rows_sig: Vec<f32>,
    ended: Vec<EpisodeRecord>,
    ready: bool,
    /// Resolved: `Host` or `Device`.
    managers: Managers,
    read_signals: bool,
    /// `[N]`: first contact in the episode, as of the last step's rows.
    contact: Vec<u8>,
    /// Device path: words per compact row (`obs_dim + 2`).
    out_dim: usize,
    /// Device path: `[N·out_dim]` rows of the last `task_step`.
    dev_rows: Vec<u32>,
    /// Device path: `[k·out_dim]` rows of the last `task_reset`.
    dev_reset_rows: Vec<u32>,
    /// Device path: `[k·n_terms]` episode sums of the envs that ended.
    dev_sums: Vec<f64>,
    /// Device path: the latencies of the envs being reset.
    latencies: Vec<u32>,
}

impl fmt::Debug for VecEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VecEnv")
            .field("task", &self.task.task.name)
            .field("backend", &self.sim.backend_name())
            .field("n_envs", &self.n)
            .field("managers", &self.managers)
            .finish()
    }
}

/// `LengthMismatch` unless `got == expected`.
fn check_len(what: &'static str, got: usize, expected: usize) -> Result<(), LabError> {
    if got == expected {
        Ok(())
    } else {
        Err(LabError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

impl VecEnv {
    /// Builds `n_envs` envs of `task` on `backend`. The task is validated
    /// first (its fields are public and may have changed since loading). The
    /// simulator runs with `freeze_on_end = true` (Decision 11). Call
    /// `reset_all` before the first `step`. Same as `with_options` with the
    /// default options.
    pub fn new(
        task: TaskConfig,
        n_envs: u32,
        backend: Backend,
        seed: u64,
    ) -> Result<VecEnv, LabError> {
        VecEnv::with_options(task, n_envs, backend, seed, VecEnvOptions::default())
    }

    /// `new` with explicit options. `Managers::Device` on the CPU backend
    /// (including `Backend::Auto` falling back to it) fails with
    /// `LabError::Config("device managers need the gpu backend")`.
    pub fn with_options(
        task: TaskConfig,
        n_envs: u32,
        backend: Backend,
        seed: u64,
        opts: VecEnvOptions,
    ) -> Result<VecEnv, LabError> {
        let need_gpu = || LabError::Config("device managers need the gpu backend".into());
        task.validate()?;
        if opts.managers == Managers::Device && backend == Backend::Cpu {
            return Err(need_gpu());
        }
        let mut bc = task.batch_config()?;
        bc.freeze_on_end = true;
        bc.seed = seed;
        bc.kernel = opts.kernel;
        let mut sim = BatchSim::new(&bc, n_envs, backend)?;
        let on_gpu = sim.backend_name() == "gpu";
        let managers = match opts.managers {
            Managers::Host => Managers::Host,
            Managers::Auto if on_gpu => Managers::Device,
            Managers::Auto => Managers::Host,
            Managers::Device if on_gpu => Managers::Device,
            Managers::Device => return Err(need_gpu()),
        };
        let n = n_envs as usize;
        let device = managers == Managers::Device;
        let (out_dim, dev_terms) = if device {
            let spec = device_spec(&task, &bc)?;
            sim.enable_device_task(&spec)?;
            (spec.out_dim() as usize, spec.n_terms() as usize)
        } else {
            (0, 0)
        };
        let dev_len = if device { n * out_dim } else { 0 };
        let obs = ObservationManager::new(&task.observations, n)?;
        let max_gimbal_rad = bc.vehicle.gimbal.max_angle_deg.to_radians() as f32;
        let act = ActionManager::new(&task.actions, n, max_gimbal_rad)?;
        let rewards = RewardSet::new(
            &task.rewards,
            task.policy_dt() as f32,
            RewardVehicle::from_env_params(&bc.nominal),
        );
        let events = EventManager::new(EventSetup {
            cfg: &task.events,
            vehicle: &bc.vehicle,
            nominal: &bc.nominal,
            obs_mode: task.observations.mode,
            latency_max_steps: task.observations.latency_max_steps,
            seed,
        })?;
        let curriculum = Curriculum::new(&task.curriculum, &task.events.envelope);
        let term_stride = rewards.n_terms().max(1);
        if device {
            // The spec mirrors the host managers, so the shapes agree.
            debug_assert_eq!(out_dim, obs.layout().obs_dim() + TASK_OUT_EXTRA as usize);
            debug_assert_eq!(dev_terms, rewards.n_terms());
        }
        Ok(VecEnv {
            managers,
            read_signals: opts.read_signals,
            contact: vec![0; n],
            out_dim,
            dev_rows: vec![0; dev_len],
            dev_reset_rows: vec![0; dev_len],
            dev_sums: vec![0.0; if device { n * dev_terms } else { 0 }],
            latencies: Vec::with_capacity(if device { n } else { 0 }),
            decimation: task.sim.decimation,
            max_steps: task.max_episode_steps(),
            sim,
            n,
            obs,
            act,
            rewards,
            events,
            curriculum,
            slots: vec![EnvSlot::EMPTY; n],
            term_stride,
            term_vals: vec![0.0; n * term_stride],
            term_sums: vec![0.0; n * term_stride],
            raw: vec![0.0; n * OBS_DIM],
            sig: vec![0.0; n * SIG_DIM],
            sim_act: vec![0.0; n * SIM_ACT_DIM],
            no_fill: vec![0; n],
            zero_act: vec![0.0; n * POLICY_ACT_DIM],
            ids: Vec::with_capacity(n),
            setups: Vec::with_capacity(n),
            inits: Vec::with_capacity(n),
            rows_obs: vec![0.0; n * OBS_DIM],
            rows_sig: vec![0.0; n * SIG_DIM],
            ended: Vec::with_capacity(n),
            ready: false,
            task,
        })
    }

    pub fn n_envs(&self) -> usize {
        self.n
    }

    pub fn obs_dim(&self) -> usize {
        self.obs.layout().obs_dim()
    }

    pub fn act_dim(&self) -> usize {
        self.act.act_dim()
    }

    pub fn obs_layout(&self) -> &ObsLayout {
        self.obs.layout()
    }

    /// Reward term names, in the order of `EpisodeRecord::terms`.
    pub fn term_names(&self) -> Vec<&'static str> {
        self.rewards.names()
    }

    /// `"gpu"` or `"cpu"`.
    pub fn backend_name(&self) -> &'static str {
        self.sim.backend_name()
    }

    /// The GPU adapter name, or `None` on the CPU backend.
    pub fn adapter_name(&self) -> Option<String> {
        self.sim.adapter_name()
    }

    pub fn task(&self) -> &TaskConfig {
        &self.task
    }

    /// Turns on GPU pass timing for the later steps; `Ok(false)` on the CPU
    /// backend or without timestamp queries. Results never depend on it,
    /// but each timed step waits for its timestamps.
    pub fn enable_pass_timing(&mut self) -> Result<bool, LabError> {
        Ok(self.sim.enable_pass_timing()?)
    }

    /// The GPU pass times accumulated since `enable_pass_timing`, in
    /// first-seen label order (empty while timing is off).
    pub fn gpu_pass_times(&self) -> Vec<PassTime> {
        self.sim.pass_times()
    }

    pub fn curriculum_level(&self) -> f64 {
        self.curriculum.level()
    }

    /// The noise-free `[N·SIG_DIM]` signal rows read by the last `step`
    /// (before its resets); zeros before the first step. Empty when the
    /// env was built with `read_signals = false`, so indexing it panics
    /// instead of returning a stale value.
    pub fn signals(&self) -> &[f32] {
        if self.read_signals { &self.sig } else { &[] }
    }

    /// `[N]`: 1 where the env's episode had its first ground contact
    /// (`SIG_FIRST_CONTACT_T >= 0`), as of the last `step`'s rows (before
    /// its resets); zeros before the first step. Available on both paths
    /// whatever `read_signals` is.
    pub fn contact(&self) -> &[u8] {
        &self.contact
    }

    /// Where the managers run: `Host` or `Device` (`Auto` resolved).
    pub fn managers(&self) -> Managers {
        self.managers
    }

    /// The records of the episodes that ended in the last `step`, in env
    /// order (empty after a reset).
    pub fn ended(&self) -> &[EpisodeRecord] {
        &self.ended
    }

    /// Starts a new episode in every env; writes every row of `out.obs` and
    /// zeroes the other fields of `out`.
    pub fn reset_all(&mut self, out: &mut StepBuffers) -> Result<(), LabError> {
        self.check_buffers(out)?;
        self.ids.clear();
        self.ids.extend(0..self.n as u32);
        self.reset_ids(out)?;
        self.ready = true;
        Ok(())
    }

    /// Starts a new episode in every env with `mask[i] != 0` (the dropped
    /// episode is not recorded). Only the masked rows of `out.obs` are
    /// written; the other fields of `out` are zeroed. `NotReset` before the
    /// first `reset_all`.
    pub fn reset(&mut self, mask: &[u8], out: &mut StepBuffers) -> Result<(), LabError> {
        if !self.ready {
            return Err(LabError::NotReset);
        }
        check_len("mask", mask.len(), self.n)?;
        self.check_buffers(out)?;
        self.ids.clear();
        self.ids.extend(
            mask.iter()
                .enumerate()
                .filter(|(_, m)| **m != 0)
                .map(|(i, _)| i as u32),
        );
        self.reset_ids(out)
    }

    /// One policy step of every env, with same-step auto-reset of the envs
    /// that are done. `actions` is `[N·4]`.
    pub fn step(&mut self, actions: &[f32], out: &mut StepBuffers) -> Result<(), LabError> {
        if !self.ready {
            return Err(LabError::NotReset);
        }
        check_len("actions", actions.len(), self.n * POLICY_ACT_DIM)?;
        self.check_buffers(out)?;

        // 1-4. Actions, physics, terminations, rewards, observations.
        match self.managers {
            Managers::Device => self.step_device(actions, out)?,
            _ => self.step_host(actions, out)?,
        }

        // 5. Final observations, records and the curriculum, in env order.
        self.ended.clear();
        self.ids.clear();
        let od = self.obs_dim();
        for (i, &m) in out.info.final_mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            self.ids.push(i as u32);
            let row = i * od..(i + 1) * od;
            out.info.final_obs[row.clone()].copy_from_slice(&out.obs[row]);
        }
        let nt = self.rewards.n_terms();
        let device = self.managers == Managers::Device;
        if device {
            let k = self.ids.len();
            self.sim
                .task_episode_sums(&self.ids, &mut self.dev_sums[..k * nt])?;
        }
        for (j, &id) in self.ids.iter().enumerate() {
            let i = id as usize;
            let s = &self.slots[i];
            let terms = if device {
                &self.dev_sums[j * nt..(j + 1) * nt]
            } else {
                &self.term_sums[i * self.term_stride..][..nt]
            };
            self.ended.push(EpisodeRecord {
                env: id,
                index: s.started - 1,
                reason: s.outcome.reason,
                landed: s.outcome.landed,
                ret: s.ret,
                len: s.len,
                terms: terms.to_vec(),
                fault: s.fault,
            });
            self.curriculum.record(s.outcome.landed, s.start_level);
        }

        // 6. Auto-reset.
        self.start_episodes(&mut out.obs)
    }

    /// Steps 1-4 on the host managers: action mapping, physics, one
    /// readback of the obs and signal rows, then per env the terminations,
    /// rewards, episode sums and the observation update.
    fn step_host(&mut self, actions: &[f32], out: &mut StepBuffers) -> Result<(), LabError> {
        // 1-2. Actions, physics, one readback.
        self.act.process(actions, &mut self.sim_act)?;
        self.sim.set_actions(&self.sim_act)?;
        self.sim.step(self.decimation)?;
        self.sim.read_outputs(&mut self.raw, &mut self.sig)?;

        // 3. Terminations, rewards and episode sums, per env.
        let nt = self.rewards.n_terms();
        let stride = self.term_stride;
        let (cfg, max_steps) = (&self.task.terminations, self.max_steps);
        let rewards = &self.rewards;
        let (raw, sig) = (&self.raw, &self.sig);
        let (cur, prev) = (self.act.current(), self.act.prev());
        let info = &mut out.info;
        (
            self.slots.par_iter_mut(),
            self.term_vals.par_chunks_mut(stride),
            self.term_sums.par_chunks_mut(stride),
            out.reward.par_iter_mut(),
            out.terminated.par_iter_mut(),
            out.truncated.par_iter_mut(),
            info.end_reason.par_iter_mut(),
            info.final_mask.par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (s, vals, sums, rew, term, trunc, code, mask))| {
                let obs_row = &raw[i * OBS_DIM..(i + 1) * OBS_DIM];
                let sig_row = &sig[i * SIG_DIM..(i + 1) * SIG_DIM];
                let a = i * POLICY_ACT_DIM..(i + 1) * POLICY_ACT_DIM;
                s.term.steps += 1;
                let outcome = termination::evaluate(cfg, max_steps, &s.term, obs_row, sig_row);
                let vals = &mut vals[..nt];
                let input = RewardInput {
                    obs: obs_row,
                    sig: sig_row,
                    action: &cur[a.clone()],
                    prev_action: &prev[a],
                    outcome,
                };
                *rew = reward_env(rewards, &mut s.rew, &input, vals);
                s.ret += f64::from(*rew);
                s.len += 1;
                for (acc, &v) in sums.iter_mut().zip(vals.iter()) {
                    *acc += f64::from(v);
                }
                s.outcome = outcome;
                let r = outcome.reason;
                let done = r != EndReason::Running;
                *term = u8::from(done && !r.is_truncation());
                *trunc = u8::from(r.is_truncation());
                *code = r.code();
                *mask = u8::from(done);
            });
        self.contact
            .par_iter_mut()
            .zip(self.sig.par_chunks_exact(SIG_DIM))
            .for_each(|(c, row)| *c = u8::from(row[SIG_FIRST_CONTACT_T] >= 0.0));

        // 4. Observations.
        self.obs.update(
            ObsInput {
                raw: &self.raw,
                sig: &self.sig,
                prev_action: self.act.current(),
                fill: &self.no_fill,
            },
            &mut out.obs,
        )
    }

    /// Steps 1-4 on the device task: `task_step` (actions, physics,
    /// terminations, rewards, observations, one compact readback), the
    /// signal rows when `read_signals`, then a parallel decode of the rows:
    /// obs and reward from their f32 bits, the flags, end reason, landed
    /// and contact from the status word (a raw `u32`, Decision 9), and the
    /// host's `ret` and `len`.
    fn step_device(&mut self, actions: &[f32], out: &mut StepBuffers) -> Result<(), LabError> {
        self.sim
            .task_step(actions, self.decimation, &mut self.dev_rows)?;
        if self.read_signals {
            self.sim.read_outputs(&mut self.raw, &mut self.sig)?;
        }
        let od = self.obs_dim();
        let info = &mut out.info;
        (
            self.slots.par_iter_mut(),
            self.dev_rows.par_chunks_exact(self.out_dim),
            out.obs.par_chunks_exact_mut(od),
            out.reward.par_iter_mut(),
            out.terminated.par_iter_mut(),
            out.truncated.par_iter_mut(),
            info.end_reason.par_iter_mut(),
            info.final_mask.par_iter_mut(),
            self.contact.par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(
                |(i, (s, row, obs, rew, term, trunc, code, mask, contact))| {
                    for (o, &w) in obs.iter_mut().zip(&row[..od]) {
                        *o = f32::from_bits(w);
                    }
                    let word = row[od + 1];
                    let c = ((word >> WORD_REASON_SHIFT) & WORD_REASON_MASK) as u8;
                    let reason = EndReason::from_code(c).ok_or_else(|| {
                        LabError::Config(format!(
                            "device task: env {i} status word {word:#x} has end reason {c}"
                        ))
                    })?;
                    *rew = f32::from_bits(row[od]);
                    s.ret += f64::from(*rew);
                    s.len += 1;
                    s.outcome = Outcome {
                        reason,
                        landed: word & WORD_LANDED != 0,
                    };
                    *term = u8::from(word & WORD_TERMINATED != 0);
                    *trunc = u8::from(word & WORD_TRUNCATED != 0);
                    *code = c;
                    *mask = u8::from(reason != EndReason::Running);
                    *contact = u8::from(word & WORD_CONTACT != 0);
                    Ok(())
                },
            )
    }

    /// Resets the envs in `self.ids`, zeroes every field of `out` but the
    /// reset rows of `out.obs`, and clears the records.
    fn reset_ids(&mut self, out: &mut StepBuffers) -> Result<(), LabError> {
        self.ended.clear();
        out.reward.fill(0.0);
        out.terminated.fill(0);
        out.truncated.fill(0);
        out.info.end_reason.fill(0);
        out.info.final_obs.fill(0.0);
        out.info.final_mask.fill(0);
        self.start_episodes(&mut out.obs)
    }

    /// Starts the next episode of every env in `self.ids` (strictly
    /// increasing): samples the events at the curriculum's current level,
    /// resets the simulator rows, the manager states and the episode sums,
    /// and writes the reset rows of `obs`.
    fn start_episodes(&mut self, obs: &mut [f32]) -> Result<(), LabError> {
        if self.ids.is_empty() {
            return Ok(());
        }
        let envelope = self.curriculum.envelope();
        let level = self.curriculum.level();
        for &id in &self.ids {
            let s = &mut self.slots[id as usize];
            s.started += 1;
            s.start_level = level;
        }
        let (events, slots) = (&self.events, &self.slots);
        self.setups.clear();
        self.setups.par_extend(
            self.ids
                .par_iter()
                .map(|&id| events.sample(id, slots[id as usize].started - 1, &envelope)),
        );
        self.inits.clear();
        self.inits
            .extend(self.setups.iter().map(|s| s.init.clone()));
        let k = self.ids.len();
        if self.managers == Managers::Device {
            return self.start_device_episodes(obs);
        }
        self.sim.reset_indexed(&self.ids, &self.inits)?;
        let (rows_obs, rows_sig) = (
            &mut self.rows_obs[..k * OBS_DIM],
            &mut self.rows_sig[..k * SIG_DIM],
        );
        self.sim.read_rows(&self.ids, rows_obs, rows_sig)?;

        let stride = self.term_stride;
        for (j, &id) in self.ids.iter().enumerate() {
            let e = id as usize;
            let o = &self.rows_obs[j * OBS_DIM..(j + 1) * OBS_DIM];
            let g = &self.rows_sig[j * SIG_DIM..(j + 1) * SIG_DIM];
            let setup = &self.setups[j];
            let s = &mut self.slots[e];
            s.term = TermEnvState {
                alt0_m: g[SIG_ALT],
                steps: 0,
            };
            s.rew = reset_reward_state(&self.rewards, o, g);
            s.ret = 0.0;
            s.len = 0;
            s.fault = setup.fault;
            s.outcome = Outcome::RUNNING;
            self.term_sums[e * stride..(e + 1) * stride].fill(0.0);
            self.obs.set_latency(e, setup.latency_steps);
        }
        self.act.reset_rows(&self.ids);
        self.obs.update_rows(
            &self.ids,
            ObsInput {
                raw: &self.rows_obs[..k * OBS_DIM],
                sig: &self.rows_sig[..k * SIG_DIM],
                prev_action: &self.zero_act[..k * POLICY_ACT_DIM],
                fill: &[],
            },
            obs,
        )
    }

    /// The device half of `start_episodes`, after the events are sampled:
    /// `task_reset` (simulator rows, task state, frame ring filled with the
    /// reset frame, zero previous action, the episode latencies) and the
    /// host bookkeeping; writes the reset rows of `obs` from the gathered
    /// compact rows.
    fn start_device_episodes(&mut self, obs: &mut [f32]) -> Result<(), LabError> {
        let (k, w, od) = (self.ids.len(), self.out_dim, self.obs_dim());
        self.latencies.clear();
        self.latencies
            .extend(self.setups.iter().map(|s| s.latency_steps));
        let rows = &mut self.dev_reset_rows[..k * w];
        self.sim
            .task_reset(&self.ids, &self.inits, &self.latencies, rows)?;
        for (j, &id) in self.ids.iter().enumerate() {
            let e = id as usize;
            let s = &mut self.slots[e];
            s.ret = 0.0;
            s.len = 0;
            s.fault = self.setups[j].fault;
            s.outcome = Outcome::RUNNING;
            let row = &self.dev_reset_rows[j * w..j * w + od];
            for (o, &b) in obs[e * od..(e + 1) * od].iter_mut().zip(row) {
                *o = f32::from_bits(b);
            }
        }
        Ok(())
    }

    /// `LengthMismatch` for a buffer not sized for this env.
    fn check_buffers(&self, out: &StepBuffers) -> Result<(), LabError> {
        let (n, od) = (self.n, self.obs_dim());
        check_len("obs", out.obs.len(), n * od)?;
        check_len("reward", out.reward.len(), n)?;
        check_len("terminated", out.terminated.len(), n)?;
        check_len("truncated", out.truncated.len(), n)?;
        check_len("end_reason", out.info.end_reason.len(), n)?;
        check_len("final_obs", out.info.final_obs.len(), n * od)?;
        check_len("final_mask", out.info.final_mask.len(), n)
    }
}
