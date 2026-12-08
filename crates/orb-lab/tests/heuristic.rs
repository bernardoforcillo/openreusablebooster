//! Scripted PD landing baseline (Task 9): required obs terms, the landing
//! rate over the full `Landing-v0` envelope on the CPU, and CPU/GPU agreement.

mod common;

use common::gpu_available;
use orb_lab::config::{ObsTerm, TaskConfig};
use orb_lab::heuristic::{HeuristicGains, HeuristicPolicy};
use orb_lab::{Backend, EpisodeStats, LabError, VecEnv, rollout};
use std::sync::OnceLock;

const SEED: u64 = 7;
const N: u32 = 1024;
const MAX_STEPS: u64 = 8000;

/// `Landing-v0` without curriculum: the full M1 envelope, aimed as M1 aims it.
fn full_envelope() -> TaskConfig {
    let mut t = TaskConfig::builtin("Landing-v0").expect("Landing-v0");
    t.curriculum.enabled = false;
    t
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

fn run(backend: Backend) -> EpisodeStats {
    let mut env = VecEnv::new(full_envelope(), N, backend, SEED).expect("VecEnv::new");
    let mut policy = heuristic_for(&env);
    let stats = rollout(&mut env, &mut policy, MAX_STEPS).expect("rollout");
    println!(
        "{}: landing rate {:.4} ({} of {}), mean return {:.2}, mean length {:.1}",
        env.backend_name(),
        stats.landing_rate(),
        stats.landed,
        stats.episodes,
        stats.mean_return(),
        stats.mean_length()
    );
    println!("{}: reasons {:?}", env.backend_name(), stats.reasons);
    for (i, name) in stats.term_names.iter().enumerate() {
        println!(
            "{}:   {name:>14} {:+.3}",
            env.backend_name(),
            stats.mean_term(i)
        );
    }
    stats
}

/// The CPU rollout, run once and shared by the CPU and the GPU test (the
/// CPU run of 1024 full-envelope episodes takes minutes).
fn cpu_stats() -> &'static EpisodeStats {
    static CPU: OnceLock<EpisodeStats> = OnceLock::new();
    CPU.get_or_init(|| run(Backend::Cpu))
}

#[test]
fn heuristic_requires_its_terms() {
    let mut t = TaskConfig::builtin("Landing-v0").expect("Landing-v0");
    t.observations.terms.retain(|c| c.name != ObsTerm::FootAlt);
    let env = VecEnv::new(t, 4, Backend::Cpu, SEED).expect("VecEnv::new");
    let bc = env.task().batch_config().expect("batch config");
    match HeuristicPolicy::new(env.obs_layout(), 4, &bc.vehicle, HeuristicGains::default()) {
        Err(LabError::Policy(m)) => assert!(m.contains("foot_alt"), "message: {m}"),
        Err(e) => panic!("expected LabError::Policy, got {e}"),
        Ok(_) => panic!("expected an error without foot_alt"),
    }
}

#[test]
#[ignore = "slow (~5 min): run with --include-ignored, see readme"]
fn heuristic_lands_a_meaningful_fraction_cpu() {
    let stats = cpu_stats();
    assert_eq!(stats.episodes, u64::from(N));
    assert_eq!(stats.reasons[8], 0, "NonFinite episodes");
    assert!(
        stats.landing_rate() >= 0.25,
        "landing rate {:.4} < 0.25",
        stats.landing_rate()
    );
}

#[test]
#[ignore = "slow (~5 min): run with --include-ignored, see readme"]
fn heuristic_gpu_matches_cpu_rate() {
    if !gpu_available() {
        return;
    }
    let gpu = run(Backend::Gpu);
    let cpu = cpu_stats();
    assert_eq!(gpu.episodes, u64::from(N));
    assert_eq!(gpu.reasons[8], 0, "NonFinite episodes on the GPU");
    assert!(
        gpu.landing_rate() >= 0.25,
        "GPU landing rate {:.4} < 0.25",
        gpu.landing_rate()
    );
    let d = (gpu.landing_rate() - cpu.landing_rate()).abs();
    println!(
        "landing rate gpu {:.4} cpu {:.4} |diff| {d:.4}",
        gpu.landing_rate(),
        cpu.landing_rate()
    );
    assert!(d <= 0.05, "|rate_gpu - rate_cpu| = {d:.4} > 0.05");
}
