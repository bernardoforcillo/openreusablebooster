//! Device managers (Piano 5b-perf Task 5): the GPU task module against the
//! host managers on the same GPU physics, step by step, through episode
//! ends and auto-resets; the options, the CPU guard and determinism.
//!
//! The parity tests step two GPU envs in lockstep: A with the host managers
//! and B with the device managers, the same task and seed. The actions are
//! computed once per step from A's obs and passed to both, so a subnormal
//! that the device flushed (WGSL may flush, Decision 9) cannot steer B's
//! policy elsewhere. Every step compares the obs bits (subnormals flushed),
//! the flags, `contact()`, the rewards within `2e-5·max(1, |r|)`, the final
//! observations of the ended envs and their records (`ret` and terms within
//! `1e-4·max(1, |x|)`).

mod common;

use common::{bits, gpu_available};
use orb_lab::config::TaskConfig;
use orb_lab::heuristic::{HeuristicGains, HeuristicPolicy};
use orb_lab::{
    Backend, EndReason, Managers, Policy, RandomPolicy, StepBuffers, VecEnv, VecEnvOptions,
};

const SEED: u64 = 7;

fn opts(managers: Managers, read_signals: bool) -> VecEnvOptions {
    VecEnvOptions {
        managers,
        read_signals,
        ..Default::default()
    }
}

fn no_curriculum(name: &str) -> TaskConfig {
    let mut t = TaskConfig::builtin(name).expect("builtin task");
    t.curriculum.enabled = false;
    t
}

/// The obs bits with every subnormal flushed to a zero of the same sign.
fn flushed(x: &[f32]) -> Vec<u32> {
    x.iter()
        .map(|v| {
            if v.is_subnormal() {
                v.to_bits() & 0x8000_0000
            } else {
                v.to_bits()
            }
        })
        .collect()
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(1.0)
}

/// What the lockstep comparison saw over a run.
#[derive(Debug, Default)]
struct Seen {
    steps: u64,
    worst_reward: f64,
    worst_ret: f64,
    worst_term: f64,
    records: u64,
    landed: u64,
    crash: u64,
    touchdown: u64,
    final_masks: u64,
    contact: u64,
    /// Timeout records with `truncated` set and `terminated` clear.
    timeouts: u64,
    /// Auto-reset rows compared (one per ended episode).
    reset_rows: u64,
    reasons: [u64; 9],
}

impl Seen {
    fn print(&self, name: &str) {
        println!(
            "{name}: {} steps, worst reward rel err {:.3e}, worst ret rel err {:.3e}, worst term rel err {:.3e}",
            self.steps, self.worst_reward, self.worst_ret, self.worst_term
        );
        println!(
            "{name}: records {}, landed {}, crash-type {}, touchdown paid {}, final_mask rows {}, contact rows {}, timeouts {}, reset rows {}, reasons {:?}",
            self.records,
            self.landed,
            self.crash,
            self.touchdown,
            self.final_masks,
            self.contact,
            self.timeouts,
            self.reset_rows,
            self.reasons
        );
    }
}

/// The host (A) and device (B) envs of one parity run with their buffers.
struct Pair {
    a: VecEnv,
    b: VecEnv,
    oa: StepBuffers,
    ob: StepBuffers,
    actions: Vec<f32>,
    done: Vec<u8>,
    touchdown: Option<usize>,
    seen: Seen,
}

impl Pair {
    /// `None` without a GPU (skip rule).
    fn new(task: TaskConfig, n: u32) -> Option<Pair> {
        if !gpu_available() {
            return None;
        }
        let a = VecEnv::with_options(
            task.clone(),
            n,
            Backend::Gpu,
            SEED,
            opts(Managers::Host, true),
        )
        .expect("host env");
        let b = VecEnv::with_options(task, n, Backend::Gpu, SEED, opts(Managers::Device, true))
            .expect("device env");
        assert_eq!(a.managers(), Managers::Host);
        assert_eq!(b.managers(), Managers::Device);
        assert_eq!(a.obs_dim(), b.obs_dim());
        let touchdown = a.term_names().iter().position(|t| *t == "touchdown");
        Some(Pair {
            oa: StepBuffers::new(&a),
            ob: StepBuffers::new(&b),
            actions: vec![0.0; n as usize * a.act_dim()],
            done: vec![0; n as usize],
            touchdown,
            a,
            b,
            seen: Seen::default(),
        })
    }

    fn reset_all(&mut self) {
        self.a.reset_all(&mut self.oa).expect("reset_all A");
        self.b.reset_all(&mut self.ob).expect("reset_all B");
        self.compare("reset_all");
    }

    fn reset(&mut self, mask: &[u8]) {
        self.a.reset(mask, &mut self.oa).expect("reset A");
        self.b.reset(mask, &mut self.ob).expect("reset B");
        self.compare("reset");
    }

    /// One lockstep step: `act` writes the actions from A's obs.
    fn step(&mut self, act: &mut dyn FnMut(&[f32], &mut [f32])) {
        act(&self.oa.obs, &mut self.actions);
        self.a.step(&self.actions, &mut self.oa).expect("step A");
        self.b.step(&self.actions, &mut self.ob).expect("step B");
        self.seen.steps += 1;
        let at = format!("step {}", self.seen.steps);
        self.compare(&at);
        for ((d, &t), &u) in self
            .done
            .iter_mut()
            .zip(&self.oa.terminated)
            .zip(&self.oa.truncated)
        {
            *d = t | u;
        }
    }

    /// Every comparison of one step (or reset).
    fn compare(&mut self, at: &str) {
        let (oa, ob) = (&self.oa, &self.ob);
        let od = self.a.obs_dim();
        let (fa, fb) = (flushed(&oa.obs), flushed(&ob.obs));
        if fa != fb {
            let i = fa.iter().zip(&fb).position(|(x, y)| x != y).unwrap();
            panic!(
                "{at}: obs differ at env {} index {}: host {:e} device {:e}",
                i / od,
                i % od,
                oa.obs[i],
                ob.obs[i]
            );
        }
        assert_eq!(oa.terminated, ob.terminated, "{at}: terminated");
        assert_eq!(oa.truncated, ob.truncated, "{at}: truncated");
        assert_eq!(oa.info.end_reason, ob.info.end_reason, "{at}: end_reason");
        assert_eq!(oa.info.final_mask, ob.info.final_mask, "{at}: final_mask");
        assert_eq!(self.a.contact(), self.b.contact(), "{at}: contact");
        for (i, (&ra, &rb)) in oa.reward.iter().zip(&ob.reward).enumerate() {
            let e = rel_err(f64::from(ra), f64::from(rb));
            assert!(
                e <= 2e-5,
                "{at}: env {i} reward host {ra:e} device {rb:e} (rel err {e:e})"
            );
            self.seen.worst_reward = self.seen.worst_reward.max(e);
        }
        for (i, &m) in oa.info.final_mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let row = i * od..(i + 1) * od;
            assert_eq!(
                flushed(&oa.info.final_obs[row.clone()]),
                flushed(&ob.info.final_obs[row]),
                "{at}: final_obs of env {i}"
            );
            self.seen.final_masks += 1;
            self.seen.reset_rows += 1;
        }
        self.seen.contact += self.a.contact().iter().filter(|&&c| c != 0).count() as u64;
        let (ra, rb) = (self.a.ended(), self.b.ended());
        assert_eq!(ra.len(), rb.len(), "{at}: record count");
        for (x, y) in ra.iter().zip(rb) {
            let who = format!("{at}: record of env {}", x.env);
            assert_eq!(
                (x.env, x.index, x.reason, x.landed, x.len, x.fault),
                (y.env, y.index, y.reason, y.landed, y.len, y.fault),
                "{who}"
            );
            let e = rel_err(x.ret, y.ret);
            assert!(e <= 1e-4, "{who}: ret host {} device {}", x.ret, y.ret);
            self.seen.worst_ret = self.seen.worst_ret.max(e);
            assert_eq!(x.terms.len(), y.terms.len(), "{who}: terms");
            for (k, (&p, &q)) in x.terms.iter().zip(&y.terms).enumerate() {
                let e = rel_err(p, q);
                assert!(e <= 1e-4, "{who}: term {k} host {p} device {q}");
                self.seen.worst_term = self.seen.worst_term.max(e);
            }
            self.seen.records += 1;
            self.seen.reasons[usize::from(x.reason.code())] += 1;
            self.seen.landed += u64::from(x.landed);
            self.seen.crash += u64::from(x.reason.is_crash());
            if let Some(t) = self.touchdown {
                self.seen.touchdown += u64::from(x.terms[t] != 0.0);
            }
            if x.reason == EndReason::Timeout {
                let e = x.env as usize;
                assert_eq!((self.oa.truncated[e], self.oa.terminated[e]), (1, 0));
                self.seen.timeouts += 1;
            }
        }
    }

    /// Steps until every env has ended at least one episode, at most
    /// `max_episode_steps + 1` steps; returns the steps taken.
    fn run_until_every_env_ended(&mut self, policy: &mut dyn Policy) -> u64 {
        let n = self.a.n_envs();
        let cap = u64::from(self.a.task().max_episode_steps()) + 1;
        let mut ended = vec![false; n];
        let mut left = n;
        let mut steps = 0;
        while left > 0 && steps < cap {
            self.step(&mut |obs, act| policy.act(obs, act).expect("act"));
            policy.reset_envs(&self.done);
            steps += 1;
            for r in self.a.ended() {
                let e = &mut ended[r.env as usize];
                if !*e {
                    *e = true;
                    left -= 1;
                }
            }
        }
        assert_eq!(left, 0, "{left} envs did not end within {cap} steps");
        steps
    }
}

fn heuristic_for(env: &VecEnv) -> HeuristicPolicy {
    let bc = env.task().batch_config().expect("batch config");
    HeuristicPolicy::new(
        env.obs_layout(),
        env.n_envs(),
        &bc.vehicle,
        HeuristicGains::default(),
    )
    .expect("heuristic")
}

#[test]
fn device_matches_host_landing_v0_heuristic() {
    let Some(mut p) = Pair::new(no_curriculum("Landing-v0"), 256) else {
        return;
    };
    let mut policy = heuristic_for(&p.a);
    p.reset_all();
    p.run_until_every_env_ended(&mut policy);
    p.seen.print("landing_v0_heuristic");
    let s = &p.seen;
    assert!(s.landed >= 1, "no landed record");
    assert!(s.crash >= 1, "no crash-type record");
    assert!(s.touchdown >= 1, "no record with the touchdown term paid");
    assert!(s.final_masks >= 1, "final_mask never set");
    assert!(s.contact >= 1, "contact never set");
}

#[test]
fn device_matches_host_landing_hard_random() {
    let task = no_curriculum("Landing-Hard-v0");
    assert_eq!(task.observations.history, 3);
    assert_eq!(task.observations.latency_max_steps, 2);
    let Some(mut p) = Pair::new(task, 256) else {
        return;
    };
    let mut policy = RandomPolicy::new(256, p.a.act_dim(), 3);
    p.reset_all();
    p.run_until_every_env_ended(&mut policy);
    p.seen.print("landing_hard_random");
    let s = &p.seen;
    assert!(s.crash >= 1, "no crash-type record");
    assert!(s.final_masks >= 1, "final_mask never set");
    assert!(s.reset_rows >= 1, "no reset row compared");
}

#[test]
fn device_matches_host_truncation() {
    let mut task = no_curriculum("Landing-v0");
    task.terminations.episode_s = 2.0;
    assert_eq!(task.max_episode_steps(), 100);
    let Some(mut p) = Pair::new(task, 64) else {
        return;
    };
    let mut policy = RandomPolicy::new(64, p.a.act_dim(), 5);
    p.reset_all();
    for _ in 0..250 {
        p.step(&mut |obs, act| policy.act(obs, act).expect("act"));
        policy.reset_envs(&p.done);
    }
    p.seen.print("truncation");
    assert!(p.seen.timeouts >= 64, "{} timeouts", p.seen.timeouts);
}

#[test]
fn nonfinite_actions_match_host() {
    let n = 64;
    let Some(mut p) = Pair::new(no_curriculum("Landing-v0"), n) else {
        return;
    };
    let mut policy = RandomPolicy::new(n as usize, p.a.act_dim(), 9);
    p.reset_all();
    for _ in 0..50 {
        p.step(&mut |obs, act| {
            policy.act(obs, act).expect("act");
            for (e, row) in act.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bad = match e {
                    0..16 => f32::NAN,
                    16..32 => f32::INFINITY,
                    32..48 => f32::NEG_INFINITY,
                    _ => continue,
                };
                row.fill(bad);
            }
        });
        assert!(
            p.ob.reward.iter().all(|r| r.is_finite()),
            "a device reward is not finite"
        );
        assert!(p.oa.reward.iter().all(|r| r.is_finite()));
    }
    p.seen.print("nonfinite_actions");
}

#[test]
fn mass_reset_device_matches_host() {
    let n = 64;
    let Some(mut p) = Pair::new(no_curriculum("Landing-Hard-v0"), n) else {
        return;
    };
    let mut policy = RandomPolicy::new(n as usize, p.a.act_dim(), 11);
    p.reset_all();
    for k in 0..20 {
        if k == 10 {
            p.reset(&vec![1; n as usize]);
        }
        p.step(&mut |obs, act| policy.act(obs, act).expect("act"));
    }
    p.seen.print("mass_reset");
}

#[test]
fn device_managers_need_the_gpu() {
    let t = TaskConfig::builtin("Landing-v0").unwrap();
    let e = VecEnv::with_options(
        t.clone(),
        4,
        Backend::Cpu,
        SEED,
        opts(Managers::Device, true),
    )
    .expect_err("device managers on the cpu");
    assert!(
        e.to_string()
            .contains("device managers need the gpu backend"),
        "{e}"
    );
    let env =
        VecEnv::with_options(t.clone(), 4, Backend::Cpu, SEED, opts(Managers::Auto, true)).unwrap();
    assert_eq!(env.managers(), Managers::Host);
    let env = VecEnv::new(t, 4, Backend::Cpu, SEED).unwrap();
    assert_eq!(env.managers(), Managers::Host);
    assert_eq!(VecEnvOptions::default().managers, Managers::Auto);
    assert!(VecEnvOptions::default().read_signals);
}

#[test]
fn auto_managers_are_device_on_the_gpu() {
    if !gpu_available() {
        return;
    }
    let t = TaskConfig::builtin("Landing-v0").unwrap();
    let env = VecEnv::new(t, 4, Backend::Gpu, SEED).unwrap();
    assert_eq!(env.managers(), Managers::Device);
}

/// Obs and reward bits of 100 random steps of a device-manager env.
fn device_trace(seed: u64) -> Vec<u32> {
    let n = 64;
    let t = TaskConfig::builtin("Landing-Hard-v0").unwrap();
    let mut env =
        VecEnv::with_options(t, n, Backend::Gpu, seed, opts(Managers::Device, false)).unwrap();
    let mut out = StepBuffers::new(&env);
    let mut policy = RandomPolicy::new(n as usize, env.act_dim(), 2);
    let mut actions = vec![0.0; n as usize * 4];
    env.reset_all(&mut out).unwrap();
    let mut trace = bits(&out.obs);
    for _ in 0..100 {
        policy.act(&out.obs, &mut actions).unwrap();
        env.step(&actions, &mut out).unwrap();
        trace.extend(bits(&out.obs));
        trace.extend(bits(&out.reward));
    }
    trace
}

#[test]
fn device_rollouts_are_deterministic() {
    if !gpu_available() {
        return;
    }
    assert!(device_trace(SEED) == device_trace(SEED), "two runs differ");
}

#[test]
fn signals_empty_without_read_signals() {
    let mut cases = vec![(Backend::Cpu, Managers::Host)];
    if gpu_available() {
        cases.push((Backend::Gpu, Managers::Host));
        cases.push((Backend::Gpu, Managers::Device));
    }
    for (backend, managers) in cases {
        let t = TaskConfig::builtin("Landing-v0").unwrap();
        let mut env = VecEnv::with_options(t, 8, backend, SEED, opts(managers, false)).unwrap();
        let mut out = StepBuffers::new(&env);
        env.reset_all(&mut out).unwrap();
        env.step(&[0.0; 32], &mut out).unwrap();
        assert!(env.signals().is_empty(), "{backend:?} {managers:?}");
        assert_eq!(env.contact().len(), 8);
    }
}
