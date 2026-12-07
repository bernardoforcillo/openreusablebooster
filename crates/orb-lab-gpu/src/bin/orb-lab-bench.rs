//! Throughput benchmark of the ORB Lab batch simulator (env-steps per second).

use clap::{Parser, ValueEnum};
use orb_lab_gpu::layout::ACT_DIM;
use orb_lab_gpu::{Backend, BatchConfig, BatchError, BatchSim};
use std::process::ExitCode;
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    Gpu,
    Cpu,
    Auto,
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
}

fn actions(n: u32) -> Vec<f32> {
    let mut a = Vec::with_capacity(n as usize * ACT_DIM as usize);
    for i in 0..n {
        let pitch = (2.0_f64.to_radians() * f64::from(i).sin()) as f32;
        a.extend_from_slice(&[1.0, 0.7, pitch, 0.0, 0.0]);
    }
    a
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
        let mut sim = BatchSim::new(&config, n, backend)?;
        if !header_done {
            match sim.adapter_name() {
                Some(name) => println!("adapter: {name}"),
                None => println!("adapter: cpu ({} threads)", rayon::current_num_threads()),
            }
            println!(
                "backend,n_envs,substeps,policy_steps,seconds,env_steps_per_s,physics_steps_per_s"
            );
            header_done = true;
        }
        let acts = actions(n);
        for _ in 0..args.warmup {
            policy_step(&mut sim, &acts, args.substeps, args.readback)?;
        }
        sim.sync()?;
        let t0 = Instant::now();
        for _ in 0..args.steps {
            policy_step(&mut sim, &acts, args.substeps, args.readback)?;
        }
        sim.sync()?;
        let seconds = t0.elapsed().as_secs_f64();
        let env_rate = f64::from(n) * f64::from(args.steps) / seconds;
        println!(
            "{},{},{},{},{:.6},{:.1},{:.1}",
            sim.backend_name(),
            n,
            args.substeps,
            args.steps,
            seconds,
            env_rate,
            env_rate * f64::from(args.substeps)
        );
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
}
