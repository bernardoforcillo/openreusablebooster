//! Unbiased rollout statistics: one episode per env (Decision 7).

use crate::LabError;
use crate::env::{StepBuffers, VecEnv};
use crate::policy::Policy;
use crate::stats::EpisodeStats;

/// Runs `reset_all`, then steps `policy` until every env has ended its first
/// episode after that reset, or `max_steps` steps are done, and returns the
/// statistics of those first episodes only (N episodes at most), so short
/// crash episodes are not over-represented. On a fresh `VecEnv` these are
/// the records with episode index 0. `policy.reset_envs(terminated |
/// truncated)` is called after each step.
pub fn rollout(
    env: &mut VecEnv,
    policy: &mut dyn Policy,
    max_steps: u64,
) -> Result<EpisodeStats, LabError> {
    let n = env.n_envs();
    let mut out = StepBuffers::new(env);
    let mut actions = vec![0.0f32; n * env.act_dim()];
    let mut done = vec![0u8; n];
    let mut counted = vec![false; n];
    let mut remaining = n;
    let mut stats = EpisodeStats::new(env.term_names());
    env.reset_all(&mut out)?;
    let mut steps = 0u64;
    while remaining > 0 && steps < max_steps {
        policy.act(&out.obs, &mut actions)?;
        env.step(&actions, &mut out)?;
        steps += 1;
        for r in env.ended() {
            let seen = &mut counted[r.env as usize];
            if !*seen {
                *seen = true;
                remaining -= 1;
                stats.add(r);
            }
        }
        for ((d, &t), &u) in done.iter_mut().zip(&out.terminated).zip(&out.truncated) {
            *d = t | u;
        }
        policy.reset_envs(&done);
    }
    Ok(stats)
}
