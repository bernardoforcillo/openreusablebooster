//! `orb-lab-bench` command line: CSV output, exit codes.

use std::process::{Command, Output};

const HEADER: &str =
    "backend,n_envs,substeps,policy_steps,seconds,env_steps_per_s,physics_steps_per_s,scenario";

fn run(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_orb-lab-bench"));
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    c.output().expect("run orb-lab-bench")
}

/// Checks one CSV row: finite positive rates, and `physics_steps_per_s =
/// env_steps_per_s·substeps` up to the one-decimal rounding of both.
fn check_row(row: &str) {
    let f: Vec<&str> = row.split(',').collect();
    assert_eq!(f.len(), 8, "{row}");
    let substeps: f64 = f[2].parse().expect("substeps");
    let env: f64 = f[5].parse().expect("env_steps_per_s");
    let phys: f64 = f[6].parse().expect("physics_steps_per_s");
    assert!(env.is_finite() && env > 0.0, "{row}");
    let err = (phys - env * substeps).abs();
    assert!(
        err <= 0.05 * (substeps + 1.0) + 1e-12 * phys,
        "{row}: physics_steps_per_s off by {err}"
    );
}

#[test]
fn bench_cpu_smoke() {
    let out = run(
        &[
            "--backend",
            "cpu",
            "--n",
            "64,128",
            "--substeps",
            "2",
            "--steps",
            "3",
            "--warmup",
            "1",
        ],
        &[],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "{text}");
    assert!(lines[0].starts_with("adapter: cpu ("), "{text}");
    assert_eq!(lines[1], HEADER);
    for (row, prefix) in lines[2..].iter().zip(["cpu,64,2,3,", "cpu,128,2,3,"]) {
        assert!(row.starts_with(prefix), "{row}");
        assert!(row.ends_with(",free"), "{row}");
        check_row(row);
    }
}

#[test]
fn contact_scenario_prints_its_row() {
    let out = run(
        &[
            "--backend",
            "cpu",
            "--n",
            "64",
            "--steps",
            "5",
            "--warmup",
            "1",
            "--scenario",
            "contact",
        ],
        &[],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert_eq!(lines[1], HEADER);
    assert!(lines[2].starts_with("cpu,64,20,5,"), "{text}");
    assert!(lines[2].ends_with(",contact"), "{text}");
    check_row(lines[2]);
}

#[test]
fn bench_gpu_without_adapter_exits_3() {
    let out = run(
        &["--backend", "gpu", "--n", "64", "--steps", "1"],
        &[("WGPU_BACKEND", "gl")],
    );
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.status.code(), Some(3), "{all}");
    assert!(all.contains("SKIP: no GPU adapter"), "{all}");
}

#[test]
fn bench_rejects_bad_args() {
    let out = run(&["--n", "abc"], &[]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let out = run(&["--scenario", "orbit"], &[]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
}

#[test]
fn profile_prints_one_line_per_row_cpu() {
    let out = run(
        &[
            "--backend",
            "cpu",
            "--n",
            "64,128",
            "--steps",
            "2",
            "--warmup",
            "0",
            "--profile",
        ],
        &[],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "{text}");
    assert_eq!(lines[1], HEADER);
    assert!(lines[2].starts_with("cpu,64,20,2,"), "{text}");
    check_row(lines[2]);
    assert_eq!(lines[3], "# gpu passes n=64: unavailable", "{text}");
    assert!(lines[4].starts_with("cpu,128,20,2,"), "{text}");
    assert_eq!(lines[5], "# gpu passes n=128: unavailable", "{text}");
}
