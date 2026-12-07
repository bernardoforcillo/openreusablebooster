//! `orb-lab-bench` command line: CSV output, exit codes.

use std::process::{Command, Output};

fn run(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_orb-lab-bench"));
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    c.output().expect("run orb-lab-bench")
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
    assert!(lines[0].starts_with("adapter: cpu ("), "{text}");
    assert_eq!(
        lines[1],
        "backend,n_envs,substeps,policy_steps,seconds,env_steps_per_s,physics_steps_per_s"
    );
    assert_eq!(lines.len(), 4, "{text}");
    for (row, prefix) in lines[2..].iter().zip(["cpu,64,2,3,", "cpu,128,2,3,"]) {
        assert!(row.starts_with(prefix), "{row}");
        let f: Vec<&str> = row.split(',').collect();
        let v: f64 = f[5].parse().expect("env_steps_per_s");
        assert!(v.is_finite() && v > 0.0, "{row}");
    }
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
}
