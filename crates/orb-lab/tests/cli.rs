//! Tests of the `orb-lab` binary.

use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_orb-lab"))
        .args(args)
        .output()
        .expect("run orb-lab")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn tasks_lists_builtins() {
    let o = run(&["tasks"]);
    assert!(o.status.success());
    assert_eq!(stdout(&o), "Landing-v0\nLanding-Hard-v0\n");
}

#[test]
fn rollout_random_smoke_cpu() {
    let o = run(&[
        "rollout",
        "--policy",
        "random",
        "--backend",
        "cpu",
        "--n",
        "32",
        "--task",
        "Landing-Hard-v0",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    let mut at = 0;
    for prefix in [
        "task: Landing-Hard-v0",
        "landing rate: ",
        "mean return: ",
        "reward terms (mean per episode):",
        "end reasons:",
    ] {
        let i = lines[at..]
            .iter()
            .position(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no line starting with {prefix:?} in:\n{out}"));
        at += i + 1;
    }
    for term in orb_lab::TaskConfig::builtin("Landing-Hard-v0")
        .unwrap()
        .rewards
        .terms
        .iter()
        .map(|t| t.name())
    {
        assert!(
            lines.iter().any(|l| l.trim_start().starts_with(term)),
            "no line for term {term} in:\n{out}"
        );
    }
}

#[test]
fn rollout_heuristic_reports_landings_cpu() {
    let o = run(&[
        "rollout",
        "--n",
        "256",
        "--backend",
        "cpu",
        "--no-curriculum",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let line = out
        .lines()
        .find(|l| l.starts_with("landing rate: "))
        .expect("landing rate line");
    assert!(line.ends_with("/256)"), "{line}");
    let x: f64 = line["landing rate: ".len()..]
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(x >= 0.2, "landing rate {x}: {line}");
}

const HEADER: &str = "backend,task,policy,scenario,n_envs,decimation,policy_steps,seconds,env_steps_per_s,resets,contact_share";

#[test]
fn bench_prints_csv() {
    let o = run(&[
        "bench",
        "--backend",
        "cpu",
        "--n",
        "64",
        "--steps",
        "5",
        "--warmup",
        "1",
        "--policy",
        "random",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[1], HEADER, "{out}");
    assert!(
        lines[2].starts_with("cpu,Landing-v0,random,flight,64,20,5,"),
        "{out}"
    );
}

/// The contact scenario in the steady state (auto warmup, 200 timed steps):
/// the feet start 0.3 m up and touch down after about 8 policy steps, so a
/// 1-step warmup would time a window with no contact yet. 16 envs keep the
/// run under a second on the CPU.
#[test]
fn bench_contact_scenario_resets() {
    let o = run(&[
        "bench",
        "--backend",
        "cpu",
        "--n",
        "16",
        "--policy",
        "heuristic",
        "--scenario",
        "contact",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let row: Vec<&str> = out.lines().nth(2).expect("row").split(',').collect();
    assert_eq!(row[3], "contact", "{out}");
    let resets: u64 = row[9].parse().unwrap();
    assert!(resets > 0, "no resets in the timed window: {out}");
    let share: f64 = row[10].parse().unwrap();
    assert!(share > 0.9, "contact_share {share}: {out}");
}

#[test]
fn bad_task_exits_1() {
    let o = run(&["rollout", "--task", "Nope", "--backend", "cpu", "--n", "4"]);
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("unknown task \"Nope\""), "{err}");
}

#[test]
fn bench_profile_line_cpu() {
    let o = run(&[
        "bench",
        "--backend",
        "cpu",
        "--n",
        "64",
        "--steps",
        "5",
        "--warmup",
        "1",
        "--policy",
        "random",
        "--profile",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    assert!(
        lines[2].starts_with("cpu,Landing-v0,random,flight,64,"),
        "{out}"
    );
    assert_eq!(lines[3], "# gpu passes n=64: unavailable", "{out}");
}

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

/// Format and consistency of the stationary warmup's self-check. Contact
/// episodes are nearly equal in length (about 100 steps), so this window
/// would pass even unstaggered; the discriminating check is the 65536-env
/// heuristic flight measurement of the plan.
#[test]
fn bench_auto_warmup_is_stationary_cpu() {
    let o = run(&[
        "bench",
        "--backend",
        "cpu",
        "--n",
        "32",
        "--policy",
        "heuristic",
        "--scenario",
        "contact",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    let row: Vec<&str> = lines[2].split(',').collect();
    let ss = lines[3];
    assert!(ss.starts_with("# steady state n=32: warmup "), "{out}");
    let warmup = field(ss, "warmup");
    let mean_len = field(ss, "mean_len");
    let expected = field(ss, "expected resets");
    let share = field(ss, "expected contact_share");
    assert!(warmup >= mean_len && mean_len > 0.0, "{ss}");
    assert!((0.0..=1.0).contains(&share), "{ss}");
    let steps: f64 = row[6].parse().unwrap();
    assert!(
        (expected - 32.0 * steps / mean_len).abs() <= 0.5 + 1e-9,
        "{ss}"
    );
    let resets: f64 = row[9].parse().unwrap();
    assert!(
        (0.5 * expected..=1.5 * expected).contains(&resets),
        "resets {resets} vs expected {expected}: {out}"
    );
}

#[test]
fn bench_device_on_cpu_exits_1() {
    let o = run(&[
        "bench",
        "--backend",
        "cpu",
        "--managers",
        "device",
        "--n",
        "64",
        "--steps",
        "5",
        "--warmup",
        "1",
    ]);
    assert_eq!(o.status.code(), Some(1), "{}", stdout(&o));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("device managers need the gpu backend"),
        "{err}"
    );
}
