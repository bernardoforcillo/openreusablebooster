//! Throughput benchmark of the ORB Lab batch simulator (env-steps per second).

use clap::{Parser, ValueEnum};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::layout::ACT_DIM;
use orb_lab_gpu::{
    Backend, BatchConfig, BatchError, BatchSim, EnvInit, InitialCondition, PassTime,
};
use std::process::ExitCode;
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    Gpu,
    Cpu,
    Auto,
}

/// What every env flies during the measurement.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    /// The default sampled reset (free flight at 3-6 km) with a 0.7 burn.
    Free,
    /// Gear locked, feet 0.3 m above the ground, sinking at 1 m/s, engine
    /// off and gear down: every tick runs the contact sub-steps.
    Contact,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Scenario::Free => "free",
            Scenario::Contact => "contact",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Readback {
    Obs,
    State,
    None,
}

/// Env-steps per second of the ORB Lab batch simulator.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Backend to measure.
    #[arg(long, value_enum, default_value = "gpu")]
    backend: BackendArg,
    /// Comma-separated env counts.
    #[arg(long, value_delimiter = ',', default_values_t = [1024u32, 4096, 16384, 65536])]
    n: Vec<u32>,
    /// Physics ticks per policy step (20 = 50 Hz policy at 1 kHz).
    #[arg(long, default_value_t = 20)]
    substeps: u32,
    /// Timed policy steps.
    #[arg(long, default_value_t = 200)]
    steps: u32,
    /// Untimed warmup policy steps.
    #[arg(long, default_value_t = 10)]
    warmup: u32,
    /// What is read back to the host after every policy step.
    #[arg(long, value_enum, default_value = "obs")]
    readback: Readback,
    /// The flight phase measured.
    #[arg(long, value_enum, default_value = "free")]
    scenario: Scenario,
    /// Time the GPU passes of the timed steps and print a `# gpu passes`
    /// line after each row. Each timed step waits for its timestamps, so
    /// the row's rates are not throughput numbers.
    #[arg(long)]
    profile: bool,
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

fn actions(n: u32) -> Vec<f32> {
    let mut a = Vec::with_capacity(n as usize * ACT_DIM as usize);
    for i in 0..n {
        let pitch = (2.0_f64.to_radians() * f64::from(i).sin()) as f32;
        a.extend_from_slice(&[1.0, 0.7, pitch, 0.0, 0.0]);
    }
    a
}

/// Engine off, gear down, for every env.
fn gear_down_actions(n: u32) -> Vec<f32> {
    (0..n).flat_map(|_| [0.0, 0.0, 0.0, 0.0, 1.0]).collect()
}

/// Propellant of the contact scenario, kg.
const CONTACT_PROP_KG: f64 = 1500.0;

/// The contact-scenario init of env `i`: gear locked, the feet 0.3 m above
/// the ground (`alt_m = cg_x + foot_below_nozzle + 0.3`), sinking at 1 m/s,
/// tilted `2·(i % 5)/4` deg towards the East, nominal params.
fn contact_init(config: &BatchConfig, i: u32) -> EnvInit {
    let params = config.nominal.clone();
    let cg_x = mass_props(&config.vehicle, &params, CONTACT_PROP_KG).cg_x;
    let below = config.vehicle.landing_gear.foot_below_nozzle_m;
    EnvInit {
        ic: InitialCondition {
            alt_m: cg_x + below + 0.3,
            offset_en_m: [0.0, 0.0],
            vel_enu_mps: [0.0, 0.0, -1.0],
            tilt_deg: 2.0 * f64::from(i % 5) / 4.0,
            tilt_azimuth_deg: 90.0,
            omega_b: [0.0; 3],
            prop_mass_kg: CONTACT_PROP_KG,
            gear_pos: 1.0,
        },
        params,
        seed: config.seed.wrapping_add(u64::from(i)),
    }
}

/// A batch of `n` envs on `backend` set up for `scenario`, with its actions.
fn setup(
    config: &BatchConfig,
    n: u32,
    backend: Backend,
    scenario: Scenario,
) -> Result<(BatchSim, Vec<f32>), BatchError> {
    let mut sim = BatchSim::new(config, n, backend)?;
    match scenario {
        Scenario::Free => Ok((sim, actions(n))),
        Scenario::Contact => {
            let inits: Vec<EnvInit> = (0..n).map(|i| contact_init(config, i)).collect();
            sim.reset_explicit(&vec![1; n as usize], &inits)?;
            Ok((sim, gear_down_actions(n)))
        }
    }
}

/// One RL-style policy step: upload the actions, advance, then read back.
fn policy_step(
    sim: &mut BatchSim,
    acts: &[f32],
    substeps: u32,
    rb: Readback,
) -> Result<(), BatchError> {
    sim.set_actions(acts)?;
    sim.step(substeps)?;
    match rb {
        Readback::Obs => {
            sim.read_obs()?;
        }
        Readback::State => {
            sim.read_state()?;
        }
        Readback::None => {}
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), BatchError> {
    let config = BatchConfig::booster_default()?;
    let backend = match args.backend {
        BackendArg::Gpu => Backend::Gpu,
        BackendArg::Cpu => Backend::Cpu,
        BackendArg::Auto => Backend::Auto,
    };
    let mut header_done = false;
    for &n in &args.n {
        let (mut sim, acts) = setup(&config, n, backend, args.scenario)?;
        if !header_done {
            match sim.adapter_name() {
                Some(name) => println!("adapter: {name}"),
                None => println!("adapter: cpu ({} threads)", rayon::current_num_threads()),
            }
            println!(
                "backend,n_envs,substeps,policy_steps,seconds,env_steps_per_s,physics_steps_per_s,scenario"
            );
            header_done = true;
        }
        for _ in 0..args.warmup {
            policy_step(&mut sim, &acts, args.substeps, args.readback)?;
        }
        sim.sync()?;
        let timing = args.profile && sim.enable_pass_timing()?;
        let t0 = Instant::now();
        for _ in 0..args.steps {
            policy_step(&mut sim, &acts, args.substeps, args.readback)?;
        }
        sim.sync()?;
        let seconds = t0.elapsed().as_secs_f64();
        let env_rate = f64::from(n) * f64::from(args.steps) / seconds;
        println!(
            "{},{},{},{},{:.6},{:.1},{:.1},{}",
            sim.backend_name(),
            n,
            args.substeps,
            args.steps,
            seconds,
            env_rate,
            env_rate * f64::from(args.substeps),
            args.scenario.name()
        );
        if args.profile {
            let times = sim.pass_times();
            println!("{}", pass_line(n, args.steps, timing.then_some(&times[..])));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(BatchError::NoAdapter(reason)) => {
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
    use orb_lab_gpu::layout::{OBS_DIM, SIG_DIM, SIG_FOOT_ALT, TICK_NONE};

    fn sim(n: u32) -> BatchSim {
        let config = BatchConfig::booster_default().unwrap();
        BatchSim::new(&config, n, Backend::Cpu).unwrap()
    }

    /// Every policy step must apply the actions it is given (set_actions inside the timed step).
    #[test]
    fn policy_step_sets_actions_every_step() {
        let n = 4;
        let a = actions(n);
        let b: Vec<f32> = a.iter().map(|_| 0.0).collect();
        let mut s1 = sim(n);
        policy_step(&mut s1, &a, 20, Readback::None).unwrap();
        policy_step(&mut s1, &b, 20, Readback::None).unwrap();
        let mut s2 = sim(n);
        s2.set_actions(&a).unwrap();
        s2.step(20).unwrap();
        s2.set_actions(&b).unwrap();
        s2.step(20).unwrap();
        let mut s3 = sim(n);
        policy_step(&mut s3, &a, 20, Readback::None).unwrap();
        policy_step(&mut s3, &a, 20, Readback::None).unwrap();
        let o1 = s1.read_obs().unwrap();
        assert_eq!(o1, s2.read_obs().unwrap());
        assert_ne!(o1, s3.read_obs().unwrap());
    }

    /// The contact scenario starts every env gear-locked with its feet
    /// 0.3 m above the ground, and its batch reaches ground contact.
    #[test]
    fn contact_scenario_touches_down() {
        let config = BatchConfig::booster_default().unwrap();
        let n = 10;
        let (mut s, a) = setup(&config, n, Backend::Cpu, Scenario::Contact).unwrap();
        let (od, sd) = (OBS_DIM as usize, SIG_DIM as usize);
        let mut obs = vec![0.0; n as usize * od];
        let mut sig = vec![0.0; n as usize * sd];
        s.read_outputs(&mut obs, &mut sig).unwrap();
        let st = s.read_state().unwrap();
        for i in 0..n as usize {
            assert_eq!(st.envs[i].gear_pos, 1.0);
            // The lowest foot: 0.3 m upright, a little lower when tilted.
            let foot = f64::from(sig[i * sd + SIG_FOOT_ALT as usize]);
            if i % 5 == 0 {
                assert!((foot - 0.3).abs() < 1e-3, "env {i}: foot {foot}");
            } else {
                assert!(foot > 0.0 && foot < 0.3, "env {i}: foot {foot}");
            }
        }
        for _ in 0..50 {
            policy_step(&mut s, &a, 20, Readback::None).unwrap();
        }
        let st = s.read_state().unwrap();
        assert!(
            st.envs.iter().all(|e| e.first_contact_tick != TICK_NONE),
            "every env touches down within 1 s"
        );
    }
}
