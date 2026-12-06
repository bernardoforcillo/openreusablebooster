//! IIP aiming of the campaign sampler, checked against the full simulator.

use sim_core::sim::{EndReason, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::campaign::ballistic::Ballistic;
use sim_runner::campaign::config::load;
use sim_runner::campaign::sampler::sample_run;
use sim_runner::fsw_stubs::NullFsw;
use std::path::{Path, PathBuf};

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

#[test]
fn iip_aiming_lands_near_pad_with_null_fsw() {
    let (mut cfg, base) = load(&repo("scenarios/m1_campaign.toml")).unwrap();
    cfg.envelope.iip_error_radius_m = 0.0;
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let ballistic = Ballistic::new(&v, cfg.faults.radar_onset_below_m).unwrap();
    let mut worst: f64 = 0.0;
    for i in 0..10 {
        let spec = sample_run(&cfg, &base, &ballistic, i);
        let off = spec.scenario.initial.offset_en_m;
        let mut sim = Simulation::new(v.clone(), spec.scenario).unwrap();
        let r = sim.run(&mut NullFsw);
        assert_eq!(r.end, EndReason::StructuralImpact, "run {i}");
        let td = r.touchdown.unwrap();
        println!(
            "run {i}: start offset {:.1} m, impact offset {:.2} m",
            off[0].hypot(off[1]),
            td.horiz_offset_m
        );
        worst = worst.max(td.horiz_offset_m);
    }
    println!("max impact offset over 10 runs: {worst:.2} m");
    // Aiming at 0 m the observed misses are under 10 m (9.65 m worst over
    // these seeded runs): 15 m catches an aiming error of a few metres.
    assert!(worst <= 15.0, "{worst}");
}

fn cli(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_sim-runner"))
        .arg("campaign")
        .args(["--vehicle", repo("vehicles/booster.toml").to_str().unwrap()])
        .args([
            "--campaign",
            repo("scenarios/m1_campaign.toml").to_str().unwrap(),
        ])
        .args(args)
        .output()
        .expect("spawn")
}

#[test]
fn campaign_independent_of_thread_count() {
    let mut csvs = Vec::new();
    for threads in ["1", "3"] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().to_str().unwrap();
        let o = cli(&["--runs", "6", "--threads", threads, "--out", out]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        csvs.push(std::fs::read(dir.path().join("summary.csv")).unwrap());
    }
    assert_eq!(csvs[0], csvs[1]);
}

#[test]
fn replay_matches_campaign_record() {
    use sim_core::scenario::Scenario;
    use sim_runner::campaign::report::{metrics, write_outputs};
    use sim_runner::campaign::runner::run_campaign;
    use sim_runner::fsw_stubs::FswChoice;

    let (mut cfg, base) = load(&repo("scenarios/m1_campaign.toml")).unwrap();
    cfg.runs = 3;
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let records = run_campaign(&cfg, &v, &base, 2).unwrap();
    assert_eq!(records.len(), 3);
    let rec = &records[1];
    let text = toml::to_string(&rec.spec.scenario).unwrap();
    let scenario: Scenario = toml::from_str(&text).unwrap();
    let mut sim = Simulation::new(v.clone(), scenario).unwrap();
    let mut fsw = FswChoice::Gnc(fsw::config::LateralLaw::Cascade)
        .build(&v, &sim)
        .unwrap();
    let replay = sim.run(fsw.as_mut());
    let want = rec.summary.unwrap().touchdown.unwrap();
    let got = replay.touchdown.unwrap();
    assert_eq!(got, want);

    let dir = tempfile::tempdir().unwrap();
    write_outputs(
        dir.path(),
        &records,
        &metrics(&records, &cfg.targets, &cfg.success),
        &cfg.success,
    )
    .unwrap();
    let csv = std::fs::read_to_string(dir.path().join("summary.csv")).unwrap();
    let row: Vec<&str> = csv.lines().nth(2).unwrap().split(',').collect();
    let td_vz: f64 = row[7].parse().unwrap();
    assert_eq!(td_vz.to_bits(), got.vel_enu.z.abs().to_bits());
}

#[test]
fn smoke_campaign_runs() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().to_str().unwrap();
    let o = cli(&["--runs", "8", "--seed", "1", "--threads", "2", "--out", out]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(stdout.contains("M1: "), "{stdout}");
    let m = std::fs::read_to_string(dir.path().join("metrics.txt")).unwrap();
    for key in [
        "landing_pct",
        "detection_pct",
        "false_abort_pct",
        "passed",
        "false_abort_bit.gnss_noisy",
    ] {
        assert!(m.contains(&format!("{key} = ")), "{key}");
    }
    let csv = std::fs::read_to_string(dir.path().join("summary.csv")).unwrap();
    assert_eq!(
        csv.lines().next().unwrap(),
        "index,seed,fault_kind,onset,outcome,end,td_t,td_vz,td_vh,td_tilt_deg,td_rate_deg_s,td_offset_m,td_prop_kg,final_mode,fault_code,first_abort_t,rejected_draws,error,end_t,end_tilt_deg,end_offset_m,failed_legs,peak_leg_load_n,first_contact_within"
    );
}
