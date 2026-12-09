//! `orb-lab`: task listing, baseline rollouts and steady-state throughput.

use clap::{Args, Parser, Subcommand, ValueEnum};
use orb_lab::heuristic::{HeuristicGains, HeuristicPolicy};
use orb_lab::{
    Backend, EndReason, KernelOpts, LabError, Managers, Policy, RandomPolicy, StepBuffers,
    TaskConfig, VecEnv, VecEnvOptions, rollout,
};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::rng::{counter, key_from_seed, philox4x32_10};
use orb_lab_gpu::{BatchError, PassTime};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Propellant of the contact scenario, kg.
const CONTACT_PROP_KG: f64 = 4500.0;
/// Smallest timed window, policy steps (unless the warmup is a number).
const MIN_STEPS: u32 = 200;
/// Philox counter purpose of the auto warmup's stagger draws: outside the
/// simulator's and the task's `PURPOSE_*` values, so the draws are
/// independent of every env stream.
const PURPOSE_STAGGER: u32 = 0x5B;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Gpu,
    Cpu,
    Auto,
}

impl BackendArg {
    fn backend(self) -> Backend {
        match self {
            BackendArg::Gpu => Backend::Gpu,
            BackendArg::Cpu => Backend::Cpu,
            BackendArg::Auto => Backend::Auto,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ManagersArg {
    /// Device managers on the GPU backend, host managers on the CPU.
    Auto,
    Host,
    Device,
}

impl ManagersArg {
    fn managers(self) -> Managers {
        match self {
            ManagersArg::Auto => Managers::Auto,
            ManagersArg::Host => Managers::Host,
            ManagersArg::Device => Managers::Device,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PolicyArg {
    Random,
    Heuristic,
}

impl PolicyArg {
    fn name(self) -> &'static str {
        match self {
            PolicyArg::Random => "random",
            PolicyArg::Heuristic => "heuristic",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    /// The task with its curriculum disabled: the full envelope.
    Flight,
    /// A zero-width envelope with the feet 0.3 m above the ground.
    Contact,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Scenario::Flight => "flight",
            Scenario::Contact => "contact",
        }
    }
}

#[derive(Parser)]
#[command(version, about = "ORB Lab task API: rollouts and throughput")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the built-in task names.
    Tasks,
    /// Run one episode per env and print the statistics.
    Rollout(RolloutArgs),
    /// Measure steady-state env-steps per second through the full VecEnv.
    Bench(BenchArgs),
}

#[derive(Args)]
struct RolloutArgs {
    /// Built-in task name.
    #[arg(long, default_value = "Landing-v0", conflicts_with = "task_file")]
    task: String,
    /// Task TOML file (instead of --task).
    #[arg(long)]
    task_file: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "heuristic")]
    policy: PolicyArg,
    #[arg(long, value_enum, default_value = "auto")]
    backend: BackendArg,
    /// Number of envs (one episode per env).
    #[arg(long, default_value_t = 1024)]
    n: u32,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// Disable the curriculum (sample the full envelope).
    #[arg(long)]
    no_curriculum: bool,
    #[arg(long, default_value_t = 20000)]
    max_steps: u64,
}

#[derive(Args)]
struct BenchArgs {
    #[arg(long, default_value = "Landing-v0")]
    task: String,
    #[arg(long, value_enum, default_value = "heuristic")]
    policy: PolicyArg,
    #[arg(long, value_enum, default_value = "flight")]
    scenario: Scenario,
    #[arg(long, value_enum, default_value = "gpu")]
    backend: BackendArg,
    /// Comma-separated env counts.
    #[arg(long, value_delimiter = ',', default_values_t = [1024u32, 4096, 16384, 65536])]
    n: Vec<u32>,
    /// `auto` (until every env has ended an episode, then episode starts
    /// staggered over one mean length, so the window is in the steady state;
    /// prints a `# steady state` line) or an exact number of steps.
    #[arg(long, default_value = "auto")]
    warmup: String,
    /// Timed policy steps (at least 200 unless --warmup is a number).
    #[arg(long, default_value_t = 200)]
    steps: u32,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// Time the GPU passes of the timed steps and print a `# gpu passes`
    /// line after each row. Each timed step waits for its timestamps, so
    /// the row's rate is not a throughput number.
    #[arg(long)]
    profile: bool,
    /// Where the task managers run.
    #[arg(long, value_enum, default_value = "auto")]
    managers: ManagersArg,
    /// Turn off split scheduling of the GPU step (bit-identical, slower).
    #[arg(long)]
    no_split: bool,
    /// Turn off the stage contact gate (bit-identical, slower).
    #[arg(long)]
    no_stage_gate: bool,
    /// Read the signal rows every step (off by default: `contact_share`
    /// comes from the env's contact mask).
    #[arg(long)]
    read_signals: bool,
}

impl BenchArgs {
    fn options(&self) -> VecEnvOptions {
        VecEnvOptions {
            managers: self.managers.managers(),
            read_signals: self.read_signals,
            kernel: KernelOpts {
                stage_contact_gate: !self.no_stage_gate,
                split_schedule: !self.no_split,
            },
        }
    }
}

#[derive(Clone, Copy)]
enum Warmup {
    Auto,
    Steps(u32),
}

fn parse_warmup(s: &str) -> Result<Warmup, LabError> {
    if s == "auto" {
        return Ok(Warmup::Auto);
    }
    s.parse::<u32>().map(Warmup::Steps).map_err(|_| {
        LabError::Config(format!(
            "--warmup must be \"auto\" or a number, got \"{s}\""
        ))
    })
}

fn make_policy(
    kind: PolicyArg,
    env: &VecEnv,
    seed: u64,
) -> Result<Box<dyn Policy + Send>, LabError> {
    match kind {
        PolicyArg::Random => Ok(Box::new(RandomPolicy::new(
            env.n_envs(),
            env.act_dim(),
            seed,
        ))),
        PolicyArg::Heuristic => {
            let vehicle = env.task().batch_config()?.vehicle;
            Ok(Box::new(HeuristicPolicy::new(
                env.obs_layout(),
                env.n_envs(),
                &vehicle,
                HeuristicGains::default(),
            )?))
        }
    }
}

fn rollout_cmd(a: &RolloutArgs) -> Result<(), LabError> {
    let mut task = match &a.task_file {
        Some(p) => TaskConfig::load(p)?,
        None => TaskConfig::builtin(&a.task)?,
    };
    if a.no_curriculum {
        task.curriculum.enabled = false;
    }
    let curriculum = if task.curriculum.enabled { "on" } else { "off" };
    let name = task.task.name.clone();
    let dt = task.policy_dt();
    let mut env = VecEnv::new(task, a.n, a.backend.backend(), a.seed)?;
    let mut policy = make_policy(a.policy, &env, a.seed)?;
    let s = rollout(&mut env, policy.as_mut(), a.max_steps)?;
    let adapter = env.adapter_name().unwrap_or_else(|| "-".to_string());
    println!(
        "task: {name}  backend: {}  adapter: {adapter}  policy: {}  episodes: {}  seed: {}  curriculum: {curriculum}",
        env.backend_name(),
        a.policy.name(),
        s.episodes,
        a.seed
    );
    println!(
        "landing rate: {:.3} ({}/{})",
        s.landing_rate(),
        s.landed,
        s.episodes
    );
    println!(
        "mean return: {:.3}  mean length: {:.1} steps ({:.2} s)",
        s.mean_return(),
        s.mean_length(),
        s.mean_length() * dt
    );
    println!("reward terms (mean per episode):");
    for (i, t) in s.term_names.iter().enumerate() {
        println!("  {t:<18} {:>9.3}", s.mean_term(i));
    }
    println!("end reasons:");
    for r in EndReason::ALL {
        let c = s.reasons[usize::from(r.code())];
        if c > 0 {
            let pct = 100.0 * c as f64 / s.episodes.max(1) as f64;
            println!("  {:<18} {c:>6} {pct:>6.1}%", r.name());
        }
    }
    Ok(())
}

/// The scenario's task: curriculum disabled; `Contact` narrows the envelope
/// to the feet 0.3 m above the ground, sinking at 1 m/s, gear down.
fn scenario_task(name: &str, scenario: Scenario) -> Result<TaskConfig, LabError> {
    let mut t = TaskConfig::builtin(name)?;
    t.curriculum.enabled = false;
    if scenario == Scenario::Contact {
        let b = t.batch_config()?;
        let alt = mass_props(&b.vehicle, &b.nominal, CONTACT_PROP_KG).cg_x
            + b.vehicle.landing_gear.foot_below_nozzle_m
            + 0.3;
        let e = &mut t.events.envelope;
        e.alt_m = [alt; 2];
        e.descent_mps = [1.0; 2];
        e.horiz_speed_max_mps = 0.0;
        e.offset_radius_m = 0.0;
        e.iip_error_radius_m = 0.0;
        e.tilt_max_deg = 0.0;
        e.tilt_jitter_deg = 0.0;
        e.omega_max_deg_s = 0.0;
        e.prop_kg = [CONTACT_PROP_KG; 2];
        e.gear_pos = 1.0;
        t.validate()?;
    }
    Ok(t)
}

/// The loop state of one bench row: the env, the policy and their buffers.
struct BenchLoop {
    env: VecEnv,
    policy: Box<dyn Policy + Send>,
    out: StepBuffers,
    actions: Vec<f32>,
    done: Vec<u8>,
}

impl BenchLoop {
    fn new(env: VecEnv, policy: Box<dyn Policy + Send>) -> BenchLoop {
        let n = env.n_envs();
        BenchLoop {
            out: StepBuffers::new(&env),
            actions: vec![0.0; n * env.act_dim()],
            done: vec![0; n],
            env,
            policy,
        }
    }

    /// One policy step of every env: act (untimed), then step (returned
    /// seconds), then the policy's reset of the done envs.
    fn step(&mut self) -> Result<f64, LabError> {
        self.policy.act(&self.out.obs, &mut self.actions)?;
        let t = Instant::now();
        self.env.step(&self.actions, &mut self.out)?;
        let dt = t.elapsed().as_secs_f64();
        for ((d, &a), &b) in self
            .done
            .iter_mut()
            .zip(&self.out.terminated)
            .zip(&self.out.truncated)
        {
            *d = a | b;
        }
        self.policy.reset_envs(&self.done);
        Ok(dt)
    }

    /// Per env, in order: whether its episode had ground contact as of the
    /// last step (before that step's resets).
    fn contact_rows(&self) -> impl Iterator<Item = bool> + '_ {
        self.env.contact().iter().map(|&c| c != 0)
    }
}

/// What the auto warmup measured (Decision 16 of Piano 5b-perf).
struct SteadyState {
    /// Policy steps of the whole warmup.
    warmup: u64,
    /// Mean first-episode length, policy steps.
    mean_len: f64,
    /// Contact env-steps over env-steps of the first episodes.
    contact_share: f64,
}

/// The stationary auto warmup.
///
/// 1. Steps until every env has ended one episode (at most `timeout`
///    steps), measuring each env's first episode: its length (the steps
///    so far for an env still running at the timeout) and its contact
///    steps.
/// 2. Draws `u_e` uniform in `[0, ceil(L))` per env (Philox, keyed by
///    `seed`, purpose `PURPOSE_STAGGER`), `L` the mean first length, and
///    over the next `L_max` steps (the longest first episode) resets every
///    env at step `u_e`. The dropped episodes are not recorded.
///
/// Every episode running afterwards started at a uniform phase over one
/// mean length, so episodes end at about `N/L` per step.
fn stationary_warmup(b: &mut BenchLoop, seed: u64, timeout: u64) -> Result<SteadyState, LabError> {
    let n = b.env.n_envs();
    let mut first_len: Vec<Option<u32>> = vec![None; n];
    let mut contact = vec![0u64; n];
    let mut remaining = n;
    let mut steps = 0u64;
    while remaining > 0 && steps < timeout {
        b.step()?;
        steps += 1;
        // The contact mask is taken before the step's resets: an env's
        // ending step still belongs to its first episode.
        for ((c, l), touching) in contact.iter_mut().zip(&first_len).zip(b.contact_rows()) {
            if l.is_none() && touching {
                *c += 1;
            }
        }
        for r in b.env.ended() {
            let l = &mut first_len[r.env as usize];
            if l.is_none() {
                *l = Some(r.len);
                remaining -= 1;
            }
        }
    }
    let lens: Vec<u64> = first_len
        .iter()
        .map(|l| l.map_or(steps, u64::from))
        .collect();
    let total: u64 = lens.iter().sum();
    let mean_len = total as f64 / n as f64;
    let max_len = lens.iter().copied().max().unwrap_or(0);
    let contact_share = contact.iter().sum::<u64>() as f64 / total.max(1) as f64;

    let span = (mean_len.ceil() as u64).max(1);
    let key = key_from_seed(seed);
    let start: Vec<u64> = (0..n as u32)
        .map(|e| {
            let w = philox4x32_10(counter(e, 0, 0, PURPOSE_STAGGER, 0), key);
            (u64::from(w[0]) * span) >> 32
        })
        .collect();
    let mut mask = vec![0u8; n];
    for k in 0..max_len {
        let mut any = false;
        for (m, &u) in mask.iter_mut().zip(&start) {
            *m = u8::from(u == k);
            any |= u == k;
        }
        if any {
            b.env.reset(&mask, &mut b.out)?;
            b.policy.reset_envs(&mask);
        }
        b.step()?;
    }
    Ok(SteadyState {
        warmup: steps + max_len,
        mean_len,
        contact_share,
    })
}

/// The `# gpu passes` line of `n` envs: each label's mean GPU time per
/// policy step over `steps` steps, in first-seen order, or `unavailable`.
fn pass_line(n: u32, steps: u32, times: Option<&[PassTime]>) -> String {
    match times {
        Some(t) if !t.is_empty() => {
            let mut s = format!("# gpu passes n={n} ms/step:");
            for p in t {
                s += &format!(" {} {:.3}", p.label, p.total_ms / f64::from(steps.max(1)));
            }
            s
        }
        _ => format!("# gpu passes n={n}: unavailable"),
    }
}

fn bench_cmd(a: &BenchArgs) -> Result<(), LabError> {
    let warmup = parse_warmup(&a.warmup)?;
    if matches!(warmup, Warmup::Auto) && a.steps < MIN_STEPS {
        return Err(LabError::Config(format!(
            "--steps must be at least {MIN_STEPS} unless --warmup is a number"
        )));
    }
    let mut header_done = false;
    for &n in &a.n {
        let task = scenario_task(&a.task, a.scenario)?;
        let name = task.task.name.clone();
        let decimation = task.sim.decimation;
        let timeout_steps = u64::from(task.max_episode_steps()) + 1;
        let env = VecEnv::with_options(task, n, a.backend.backend(), a.seed, a.options())?;
        if !header_done {
            let adapter = env.adapter_name().unwrap_or_else(|| "-".to_string());
            println!("adapter: {adapter}");
            println!(
                "backend,task,policy,scenario,n_envs,decimation,policy_steps,seconds,env_steps_per_s,resets,contact_share"
            );
            header_done = true;
        }
        let policy = make_policy(a.policy, &env, a.seed)?;
        let mut b = BenchLoop::new(env, policy);
        b.env.reset_all(&mut b.out)?;
        let steady = match warmup {
            Warmup::Steps(k) => {
                for _ in 0..k {
                    b.step()?;
                }
                None
            }
            Warmup::Auto => Some(stationary_warmup(&mut b, a.seed, timeout_steps)?),
        };
        // Timing starts with the window, so no warmup pass is counted.
        let timing = a.profile && b.env.enable_pass_timing()?;
        let mut seconds = 0.0f64;
        let mut resets = 0u64;
        let mut contact = 0u64;
        for _ in 0..a.steps {
            seconds += b.step()?;
            resets += b.env.ended().len() as u64;
            contact += b.contact_rows().filter(|&c| c).count() as u64;
        }
        let env_steps = f64::from(n) * f64::from(a.steps);
        let eps = env_steps / seconds;
        let share = contact as f64 / env_steps;
        println!(
            "{},{name},{},{},{n},{decimation},{},{seconds:.4},{eps:.0},{resets},{share:.3}",
            b.env.backend_name(),
            a.policy.name(),
            a.scenario.name(),
            a.steps
        );
        if a.profile {
            let times = b.env.gpu_pass_times();
            println!("{}", pass_line(n, a.steps, timing.then_some(&times[..])));
        }
        if let Some(s) = steady {
            println!(
                "# steady state n={n}: warmup {} steps, mean_len {:.1}, expected resets {:.0}, expected contact_share {:.3}",
                s.warmup,
                s.mean_len,
                env_steps / s.mean_len,
                s.contact_share
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let (res, gpu) = match &cli.command {
        Cmd::Tasks => {
            for n in TaskConfig::builtin_names() {
                println!("{n}");
            }
            (Ok(()), false)
        }
        Cmd::Rollout(a) => (rollout_cmd(a), a.backend == BackendArg::Gpu),
        Cmd::Bench(a) => (bench_cmd(a), a.backend == BackendArg::Gpu),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(LabError::Batch(BatchError::NoAdapter(reason))) if gpu => {
            println!("SKIP: no GPU adapter ({reason})");
            ExitCode::from(3)
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Zero actions after a fixed sleep.
    struct SlowPolicy(Duration);

    impl Policy for SlowPolicy {
        fn act(&mut self, _obs: &[f32], actions: &mut [f32]) -> Result<(), LabError> {
            std::thread::sleep(self.0);
            actions.fill(0.0);
            Ok(())
        }
    }

    /// The bench's env-steps/s exclude the policy: `BenchLoop::step` times
    /// only `env.step`. With the policy inside the timer the returned
    /// seconds would include the sleep, and `dt + sleep` would exceed the
    /// wall time of the whole call.
    #[test]
    fn bench_step_times_the_env_step_without_the_policy() {
        let sleep = Duration::from_millis(50);
        let env = VecEnv::new(
            TaskConfig::builtin("Landing-v0").unwrap(),
            4,
            Backend::Cpu,
            7,
        )
        .unwrap();
        let mut b = BenchLoop::new(env, Box::new(SlowPolicy(sleep)));
        b.env.reset_all(&mut b.out).unwrap();
        for _ in 0..3 {
            let t = Instant::now();
            let dt = b.step().unwrap();
            let wall = t.elapsed().as_secs_f64();
            assert!(
                dt + sleep.as_secs_f64() <= wall,
                "timed {dt} s of a {wall} s step with a {sleep:?} policy"
            );
        }
    }
}
