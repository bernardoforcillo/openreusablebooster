//! `orb-lab`: task listing, baseline rollouts and steady-state throughput.

use clap::{Args, Parser, Subcommand, ValueEnum};
use orb_lab::heuristic::{HeuristicGains, HeuristicPolicy};
use orb_lab::{
    Backend, EndReason, LabError, Policy, RandomPolicy, StepBuffers, TaskConfig, VecEnv, rollout,
};
use orb_lab_gpu::BatchError;
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::layout::{SIG_DIM, SIG_FIRST_CONTACT_T};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Propellant of the contact scenario, kg.
const CONTACT_PROP_KG: f64 = 4500.0;
/// Policy steps run after every env has ended an episode, in the auto warmup.
const WARMUP_EXTRA_STEPS: u32 = 20;
/// Smallest timed window, policy steps (unless the warmup is a number).
const MIN_STEPS: u32 = 200;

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
    /// `auto` (until every env has ended an episode, then 20 more steps) or
    /// an exact number of steps.
    #[arg(long, default_value = "auto")]
    warmup: String,
    /// Timed policy steps (at least 200 unless --warmup is a number).
    #[arg(long, default_value_t = 200)]
    steps: u32,
    #[arg(long, default_value_t = 7)]
    seed: u64,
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

/// One policy step of every env: act (untimed), then step (returned seconds).
fn timed_step(
    env: &mut VecEnv,
    policy: &mut dyn Policy,
    out: &mut StepBuffers,
    actions: &mut [f32],
    done: &mut [u8],
) -> Result<f64, LabError> {
    policy.act(&out.obs, actions)?;
    let t = Instant::now();
    env.step(actions, out)?;
    let dt = t.elapsed().as_secs_f64();
    for ((d, &a), &b) in done.iter_mut().zip(&out.terminated).zip(&out.truncated) {
        *d = a | b;
    }
    policy.reset_envs(done);
    Ok(dt)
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
        let mut env = VecEnv::new(task, n, a.backend.backend(), a.seed)?;
        if !header_done {
            let adapter = env.adapter_name().unwrap_or_else(|| "-".to_string());
            println!("adapter: {adapter}");
            println!(
                "backend,task,policy,scenario,n_envs,decimation,policy_steps,seconds,env_steps_per_s,resets,contact_share"
            );
            header_done = true;
        }
        let mut policy = make_policy(a.policy, &env, a.seed)?;
        let nu = n as usize;
        let mut out = StepBuffers::new(&env);
        let mut actions = vec![0.0f32; nu * env.act_dim()];
        let mut done = vec![0u8; nu];
        env.reset_all(&mut out)?;
        match warmup {
            Warmup::Steps(k) => {
                for _ in 0..k {
                    timed_step(&mut env, policy.as_mut(), &mut out, &mut actions, &mut done)?;
                }
            }
            Warmup::Auto => {
                let mut seen = vec![false; nu];
                let mut remaining = nu;
                let mut steps = 0u64;
                while remaining > 0 && steps < timeout_steps {
                    timed_step(&mut env, policy.as_mut(), &mut out, &mut actions, &mut done)?;
                    steps += 1;
                    for r in env.ended() {
                        let s = &mut seen[r.env as usize];
                        if !*s {
                            *s = true;
                            remaining -= 1;
                        }
                    }
                }
                for _ in 0..WARMUP_EXTRA_STEPS {
                    timed_step(&mut env, policy.as_mut(), &mut out, &mut actions, &mut done)?;
                }
            }
        }
        let mut seconds = 0.0f64;
        let mut resets = 0u64;
        let mut contact = 0u64;
        let sig_dim = SIG_DIM as usize;
        for _ in 0..a.steps {
            seconds += timed_step(&mut env, policy.as_mut(), &mut out, &mut actions, &mut done)?;
            resets += env.ended().len() as u64;
            contact += env
                .signals()
                .chunks_exact(sig_dim)
                .filter(|row| row[SIG_FIRST_CONTACT_T as usize] >= 0.0)
                .count() as u64;
        }
        let eps = f64::from(n) * f64::from(a.steps) / seconds;
        let share = contact as f64 / (f64::from(n) * f64::from(a.steps));
        println!(
            "{},{name},{},{},{n},{decimation},{},{seconds:.4},{eps:.0},{resets},{share:.3}",
            env.backend_name(),
            a.policy.name(),
            a.scenario.name(),
            a.steps
        );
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
