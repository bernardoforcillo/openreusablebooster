//! Tests of the Parquet telemetry and of the CLI `sim-runner` (Task 7).

use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::fsw_stubs::NullFsw;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use telemetry::{
    SCHEMA_VERSION, Telemetry, TelemetryError, TelemetryRow, column_names, read_parquet,
    schema_version, write_parquet,
};

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sim-runner"))
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn run_cli(args: &[&str]) -> Output {
    bin()
        .args(args)
        .output()
        .expect("failed to launch the binary")
}

fn drop_telemetry() -> Telemetry {
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let s = Scenario::load(&repo("scenarios/drop_5km.toml")).unwrap();
    let r = Simulation::new(v, s).unwrap().run(&mut NullFsw);
    assert_eq!(r.end, EndReason::StructuralImpact);
    r.telemetry
}

fn assert_bitwise_eq(a: &Telemetry, b: &Telemetry) {
    assert_eq!(a.rows.len(), b.rows.len());
    for (i, (x, y)) in a.rows.iter().zip(&b.rows).enumerate() {
        let (vx, vy) = (x.values(), y.values());
        for (c, name) in TelemetryRow::COLUMNS.iter().enumerate() {
            assert_eq!(
                vx[c].to_bits(),
                vy[c].to_bits(),
                "row {i}, column {name}: {} vs {}",
                vx[c],
                vy[c]
            );
        }
        assert_eq!(x.engine_on, y.engine_on);
        assert_eq!(x.mode, y.mode);
        assert_eq!(x.fault_code, y.fault_code);
        assert_eq!(x.invalid_cmd_count, y.invalid_cmd_count);
    }
}

#[test]
fn parquet_roundtrip() {
    let t = drop_telemetry();
    assert!(t.rows.len() > 100);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("drop.parquet");
    write_parquet(&t, &path).unwrap();
    let back = read_parquet(&path).unwrap();
    assert_bitwise_eq(&t, &back);
}

#[test]
fn parquet_roundtrip_preserves_special_values() {
    let mut row = drop_telemetry().rows[0];
    row.pos_e = -0.0;
    row.mach = f64::INFINITY;
    row.thrust = f64::NAN;
    row.engine_on = true;
    row.mode = 4;
    row.fault_code = u32::MAX;
    row.invalid_cmd_count = 7;
    let t = Telemetry {
        rows: vec![row, row],
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("special.parquet");
    write_parquet(&t, &path).unwrap();
    assert_bitwise_eq(&t, &read_parquet(&path).unwrap());
}

#[test]
fn parquet_empty_telemetry_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.parquet");
    write_parquet(&Telemetry::default(), &path).unwrap();
    assert_eq!(read_parquet(&path).unwrap(), Telemetry::default());
}

#[test]
fn parquet_columns_are_named_like_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cols.parquet");
    write_parquet(&Telemetry::default(), &path).unwrap();
    let names = column_names(&path).unwrap();
    assert_eq!(names, TelemetryRow::COLUMNS.map(String::from).to_vec());
    assert_eq!(schema_version(&path).unwrap(), Some(SCHEMA_VERSION));
}

#[test]
fn parquet_read_errors_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.parquet");
    let e = read_parquet(&missing).unwrap_err();
    assert!(matches!(e, TelemetryError::Io(_)), "{e:?}");
    assert!(!e.to_string().is_empty());

    let garbage = dir.path().join("garbage.parquet");
    std::fs::write(&garbage, b"not a parquet file").unwrap();
    let e = read_parquet(&garbage).unwrap_err();
    assert!(matches!(e, TelemetryError::Parquet(_)), "{e:?}");

    let bad_dir = dir.path().join("no/such/dir/out.parquet");
    let e = write_parquet(&Telemetry::default(), &bad_dir).unwrap_err();
    assert!(matches!(e, TelemetryError::Io(_)), "{e:?}");
}

#[test]
fn cli_runs_and_writes_file() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("drop.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    let stdout = text(&o.stdout);
    assert!(o.status.success(), "stderr: {}", text(&o.stderr));
    assert!(out.exists());
    assert!(stdout.contains("StructuralImpact"), "stdout: {stdout}");
    // The file is the same telemetry as the in-process simulation.
    assert_bitwise_eq(&drop_telemetry(), &read_parquet(&out).unwrap());
}

#[test]
fn cli_seed_overrides_scenario_seed() {
    let dir = tempfile::tempdir().unwrap();
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    let run_seed = |seed: Option<&str>, name: &str| {
        let out = dir.path().join(name);
        let mut args = vec![
            "run",
            "--vehicle",
            vehicle.to_str().unwrap(),
            "--scenario",
            scenario.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ];
        if let Some(s) = seed {
            args.extend(["--seed", s]);
        }
        let o = run_cli(&args);
        assert!(o.status.success(), "stderr: {}", text(&o.stderr));
        (text(&o.stdout), std::fs::read(&out).unwrap())
    };
    let (out_default, default) = run_seed(None, "a.parquet");
    let (out_same, same) = run_seed(Some("42"), "b.parquet");
    let (out_other, other) = run_seed(Some("43"), "c.parquet");
    assert!(out_default.contains("seed: 42"), "{out_default}");
    assert!(out_same.contains("seed: 42"), "{out_same}");
    assert!(out_other.contains("seed: 43"), "{out_other}");
    assert_eq!(default, same);
    // The null FSW does not use the sensors: the true state does not depend on the seed,
    // the recorded sensor readings do.
    let (a, b) = (
        read_parquet(&dir.path().join("a.parquet")).unwrap(),
        read_parquet(&dir.path().join("c.parquet")).unwrap(),
    );
    assert_ne!(default, other);
    assert_eq!(a.rows.len(), b.rows.len());
    let sensor_col =
        |n: &str| n.starts_with("imu_") || n.starts_with("gnss_") || n.starts_with("radar_");
    let mut sensors_differ = false;
    for (x, y) in a.rows.iter().zip(&b.rows) {
        for (c, name) in TelemetryRow::COLUMNS.iter().enumerate() {
            let (vx, vy) = (x.values()[c], y.values()[c]);
            if sensor_col(name) {
                sensors_differ |= vx.to_bits() != vy.to_bits();
            } else {
                assert_eq!(vx.to_bits(), vy.to_bits(), "column {name}");
            }
        }
    }
    assert!(sensors_differ);
}

#[test]
fn cli_creates_missing_out_dir() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("nested/dir/drop.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success(), "stderr: {}", text(&o.stderr));
    assert!(out.exists());
}

#[test]
fn cli_full_burn_exhausts_propellant() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("burn.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/full_burn.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--fsw",
        "const:1.0",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success(), "stderr: {}", text(&o.stderr));
    let t = read_parquet(&out).unwrap();
    let first = t.rows.first().unwrap();
    let last = t.rows.last().unwrap();
    assert!(first.engine_on && first.throttle == 1.0);
    // Booster ignition delay: 0.2 s without thrust, then ignition.
    assert!(
        t.rows
            .iter()
            .filter(|r| r.t < 0.195)
            .all(|r| r.thrust == 0.0)
    );
    assert!(t.rows.iter().any(|r| r.thrust > 0.0));
    assert_eq!(last.prop_mass, 0.0);
    assert_eq!(last.thrust, 0.0);
    assert!(t.rows.iter().all(|r| r.prop_mass >= 0.0));
}

#[test]
fn cli_bad_scenario_path_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.parquet");
    let missing = dir.path().join("does_not_exist.toml");
    let vehicle = repo("vehicles/booster.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        missing.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    let stderr = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains("does_not_exist.toml"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
    assert!(!out.exists());
}

#[test]
fn cli_bad_vehicle_toml_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.parquet");
    let bad = dir.path().join("bad_vehicle.toml");
    std::fs::write(&bad, "this is = = not toml").unwrap();
    let scenario = repo("scenarios/drop_5km.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        bad.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    let stderr = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains("bad_vehicle.toml"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
}

#[test]
fn cli_unwritable_out_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    // The output "directory" is a file: it cannot be created or written into.
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, b"").unwrap();
    let out = blocker.join("x.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    let stderr = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains("x.parquet"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
}

#[test]
fn cli_invalid_fsw_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    for bad in [
        "bogus",
        "const:",
        "const:abc",
        "const:NaN",
        "const:1.5",
        "const:-0.1",
    ] {
        let o = run_cli(&[
            "run",
            "--vehicle",
            vehicle.to_str().unwrap(),
            "--scenario",
            scenario.to_str().unwrap(),
            "--fsw",
            bad,
            "--out",
            out.to_str().unwrap(),
        ]);
        let stderr = text(&o.stderr);
        assert!(!o.status.success(), "{bad} accepted");
        assert!(stderr.contains("--fsw"), "{bad}: {stderr}");
        assert!(!stderr.contains("panicked"), "{bad}: {stderr}");
    }
    assert!(!out.exists());
}

#[test]
fn cli_summary_reports_mode_and_fault() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("null.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/drop_5km.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--fsw",
        "null",
        "--out",
        out.to_str().unwrap(),
    ]);
    let stdout = text(&o.stdout);
    assert!(o.status.success(), "stderr: {}", text(&o.stderr));
    assert!(stdout.contains("final mode: Coast"), "{stdout}");
    assert!(stdout.contains("fault code: 0x0000"), "{stdout}");
    assert!(stdout.contains("first abort: -"), "{stdout}");
    assert!(stdout.contains("end reason: "), "{stdout}");
    assert!(stdout.contains("end state: tilt "), "{stdout}");
}

#[test]
fn cli_runs_gnc() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("gnc.parquet");
    let vehicle = repo("vehicles/booster.toml");
    let scenario = repo("scenarios/landing_nominal.toml");
    let o = run_cli(&[
        "run",
        "--vehicle",
        vehicle.to_str().unwrap(),
        "--scenario",
        scenario.to_str().unwrap(),
        "--fsw",
        "gnc",
        "--out",
        out.to_str().unwrap(),
    ]);
    let stdout = text(&o.stdout);
    assert!(o.status.success(), "stderr: {}", text(&o.stderr));
    assert!(out.exists());
    assert!(stdout.contains("fsw: gnc"), "{stdout}");
    assert!(stdout.contains("Settled"), "{stdout}");
    assert!(stdout.contains("fault code: 0x0000"), "{stdout}");
}
