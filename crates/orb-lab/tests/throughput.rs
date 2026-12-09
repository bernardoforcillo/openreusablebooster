//! Throughput acceptance (spec decision 8, Piano 5b-perf Task 6 Step 2):
//! `orb-lab bench --backend gpu --task Landing-v0 --policy heuristic
//! --scenario flight --n 65536`, three runs, median at least 2 M
//! env-steps/s, every row in the steady state. Release build and a GPU
//! only; about ten minutes, so it is ignored by default:
//!
//! ```text
//! ORB_REQUIRE_GPU=1 cargo test --release -p orb-lab --test throughput -- --include-ignored
//! ```

mod common;

use common::gpu_available;
use std::process::Command;

/// Spec decision 8.
const TARGET_ENV_STEPS_PER_S: f64 = 2_000_000.0;
const N: u32 = 65536;
const RUNS: usize = 3;
/// Mean episode length of `orb-lab rollout --backend gpu --n 1024
/// --no-curriculum` on `Landing-v0` (heuristic), policy steps.
const ROLLOUT_MEAN_LEN: f64 = 1802.8;

/// The value after `key ` in a `# steady state` line, up to the next comma.
fn field(line: &str, key: &str) -> f64 {
    let at = line
        .find(key)
        .unwrap_or_else(|| panic!("{key:?} in {line}"))
        + key.len();
    line[at..]
        .trim_start()
        .split([',', ' '])
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|e| panic!("{key:?} in {line}: {e}"))
}

/// One gate run: its env-steps/s after checking that the row is steady state.
fn gate_run() -> f64 {
    let o = Command::new(env!("CARGO_BIN_EXE_orb-lab"))
        .args([
            "bench",
            "--backend",
            "gpu",
            "--task",
            "Landing-v0",
            "--policy",
            "heuristic",
            "--scenario",
            "flight",
            "--n",
            &N.to_string(),
        ])
        .output()
        .expect("run orb-lab");
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "{out}{}",
        String::from_utf8_lossy(&o.stderr)
    );
    println!("{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    let row: Vec<&str> = lines[2].split(',').collect();
    assert_eq!(row[0], "gpu", "{out}");
    let ss = lines[3];
    assert!(ss.starts_with("# steady state n=65536: "), "{out}");
    let steps: f64 = row[6].parse().unwrap();
    let eps: f64 = row[8].parse().unwrap();
    let resets: f64 = row[9].parse().unwrap();
    let expected = field(ss, "expected resets");
    let mean_len = field(ss, "mean_len");
    assert!(
        resets >= 0.5 * f64::from(N) * steps / ROLLOUT_MEAN_LEN,
        "resets {resets} below half of N·steps/L_r: {out}"
    );
    assert!(
        (0.5 * expected..=1.5 * expected).contains(&resets),
        "resets {resets} vs expected {expected}: {out}"
    );
    assert!(
        (mean_len / ROLLOUT_MEAN_LEN - 1.0).abs() <= 0.05,
        "mean_len {mean_len} vs rollout {ROLLOUT_MEAN_LEN}: {out}"
    );
    eps
}

#[test]
#[ignore = "slow (~10 min), release build and GPU: run with --release --include-ignored, see readme"]
fn landing_v0_meets_two_million_env_steps_per_s() {
    if cfg!(debug_assertions) {
        panic!("the throughput gate needs a release build (cargo test --release)");
    }
    if !gpu_available() {
        return;
    }
    let mut eps: Vec<f64> = (0..RUNS).map(|_| gate_run()).collect();
    eps.sort_by(f64::total_cmp);
    let median = eps[RUNS / 2];
    println!("median {median:.0} env-steps/s over {eps:?}");
    assert!(
        median >= TARGET_ENV_STEPS_PER_S,
        "median {median:.0} env-steps/s < {TARGET_ENV_STEPS_PER_S:.0} ({eps:?})"
    );
}
