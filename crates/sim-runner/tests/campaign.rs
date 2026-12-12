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

// --- Task 14: RTLS dispersion campaign --------------------------------------

use sim_runner::campaign::rtls::{
    Pct, RtlsCampaignConfig, RtlsRecord, RtlsTargets, load_rtls, rtls_metrics, sample_rtls,
};
use sim_runner::campaign::{CampaignKind, campaign_kind};

fn rtls_path() -> PathBuf {
    repo("scenarios/m2_rtls_campaign.toml")
}

#[test]
fn rtls_config_parses_and_rejects_unknown_keys() {
    let (cfg, base) = load_rtls(&rtls_path()).unwrap();
    assert_eq!(cfg.kind, "rtls");
    assert_eq!((cfg.runs, cfg.seed), (100, 2027));
    assert_eq!(base.name, "rtls_nominal");
    let e = &cfg.envelope;
    assert_eq!(e.alt_m, [58000.0, 66000.0]);
    assert_eq!(e.downrange_m, [45000.0, 55000.0]);
    assert_eq!(e.crossrange_m, [-2000.0, 2000.0]);
    assert_eq!(e.speed_mps, [1350.0, 1500.0]);
    assert_eq!(e.fpa_deg, [35.0, 45.0]);
    assert_eq!(e.prop_kg, [38000.0, 42000.0]);
    assert_eq!(e.aero_scale, [0.8, 1.2]);
    assert_eq!(e.thrust_scale, [0.97, 1.03]);
    assert_eq!(e.wind_max_mps, 10.0);
    assert_eq!(cfg.success, sim_runner::outcome::Tolerances::M1);
    assert_eq!(cfg.targets.min_landing_pct, 90.0);

    let text = std::fs::read_to_string(rtls_path())
        .unwrap()
        .replace("\r\n", "\n");
    for (anchor, extra) in [
        ("runs = 100\n", "runz = 1\n"),
        ("[envelope]\n", "alt_mm = [1.0, 2.0]\n"),
        ("[success]\n", "max_speed = 1.0\n"),
        ("[targets]\n", "min_pct = 1.0\n"),
    ] {
        assert!(text.contains(anchor), "{anchor:?}");
        let bad = text.replacen(anchor, &format!("{anchor}{extra}"), 1);
        let err = toml::from_str::<RtlsCampaignConfig>(&bad)
            .expect_err(extra)
            .to_string();
        assert!(err.contains("unknown field"), "{extra}: {err}");
    }
    // Wrong kind and reversed ranges are rejected by validation.
    for (from, to) in [
        ("kind = \"rtls\"", "kind = \"m1\""),
        ("fpa_deg = [35.0, 45.0]", "fpa_deg = [45.0, 35.0]"),
        ("runs = 100", "runs = 0"),
        ("wind_max_mps = 10.0", "wind_max_mps = -1.0"),
    ] {
        assert!(text.contains(from), "{from}");
        let cfg: RtlsCampaignConfig = toml::from_str(&text.replacen(from, to, 1)).unwrap();
        assert!(cfg.validate().is_err(), "{to}");
    }
}

#[test]
fn m1_campaign_file_still_takes_the_m1_path() {
    assert_eq!(
        campaign_kind(&repo("scenarios/m1_campaign.toml")).unwrap(),
        CampaignKind::M1
    );
    assert_eq!(campaign_kind(&rtls_path()).unwrap(), CampaignKind::Rtls);
    assert!(load_rtls(&repo("scenarios/m1_campaign.toml")).is_err());
    // An explicit kind = "m1" still loads on the M1 path; an unknown kind fails.
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(repo("scenarios/m1_campaign.toml")).unwrap();
    let base = std::fs::read_to_string(repo("scenarios/landing_nominal.toml")).unwrap();
    std::fs::write(dir.path().join("landing_nominal.toml"), base).unwrap();
    let m1 = dir.path().join("m1.toml");
    std::fs::write(&m1, format!("kind = \"m1\"\n{text}")).unwrap();
    assert_eq!(campaign_kind(&m1).unwrap(), CampaignKind::M1);
    let (cfg, _) = load(&m1).unwrap();
    assert_eq!(cfg.kind.as_deref(), Some("m1"));
    let odd = dir.path().join("odd.toml");
    std::fs::write(&odd, format!("kind = \"plan5\"\n{text}")).unwrap();
    assert!(campaign_kind(&odd).is_err());
}

#[test]
fn rtls_sampling_is_deterministic_and_in_envelope() {
    let (cfg, base) = load_rtls(&rtls_path()).unwrap();
    let e = &cfg.envelope;
    let inside = |r: [f64; 2], v: f64, what: &str| {
        assert!(r[0] <= v && v <= r[1], "{what} {v} outside {r:?}");
    };
    for i in 0..1000 {
        let s = sample_rtls(&cfg, &base, i);
        assert_eq!(s, sample_rtls(&cfg, &base, i), "run {i}");
        let init = &s.initial;
        inside(e.alt_m, init.alt_m, "alt");
        inside(e.downrange_m, init.offset_en_m[0], "downrange");
        inside(e.crossrange_m, init.offset_en_m[1], "crossrange");
        inside(e.prop_kg, init.prop_mass_kg, "prop");
        inside(e.aero_scale, s.dispersions.aero_scale, "aero");
        inside(e.thrust_scale, s.dispersions.thrust_scale, "thrust");
        let v = init.vel_enu_mps;
        let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        inside(e.speed_mps, speed, "speed");
        let fpa = (v[2] / speed).asin().to_degrees();
        inside(e.fpa_deg, fpa, "fpa");
        // The horizontal velocity points away from the pad along the offset.
        let off = init.offset_en_m;
        let cross = v[0] * off[1] - v[1] * off[0];
        assert!(
            cross.abs() <= 1e-9 * speed * off[0].hypot(off[1]),
            "run {i}"
        );
        assert!(v[0] * off[0] + v[1] * off[1] > 0.0, "run {i}");
        let w = s.env.wind_enu_mps;
        assert!(w[0].hypot(w[1]) <= e.wind_max_mps + 1e-12 && w[2] == 0.0);
        assert_eq!(init.frame, sim_core::scenario::InitFrame::Local);
        assert_eq!(init.attitude, sim_core::scenario::InitAttitude::Prograde);
        assert_eq!(s.seed, sim_runner::campaign::config::run_seed(cfg.seed, i));
        assert!(s.validate().is_ok(), "run {i}");
    }
    assert_ne!(sample_rtls(&cfg, &base, 0), sample_rtls(&cfg, &base, 1));
    let mut other = cfg.clone();
    other.seed = 1;
    assert_ne!(sample_rtls(&cfg, &base, 0), sample_rtls(&other, &base, 0));
    // Speed and flight-path angle are recovered to 1e-9 for given draws.
    let mut pinned = cfg.clone();
    pinned.envelope.speed_mps = [1421.0; 2];
    pinned.envelope.fpa_deg = [39.5; 2];
    for i in 0..20 {
        let v = sample_rtls(&pinned, &base, i).initial.vel_enu_mps;
        let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((speed - 1421.0).abs() <= 1e-9, "{speed}");
        let fpa = v[2].atan2(v[0].hypot(v[1])).to_degrees();
        assert!((fpa - 39.5).abs() <= 1e-9, "{fpa}");
    }
}

fn record(
    index: u64,
    summary: Option<sim_runner::outcome::RunSummary>,
    landed: bool,
    committed: bool,
    diverted: bool,
) -> RtlsRecord {
    RtlsRecord {
        index,
        seed: index,
        draw: Default::default(),
        error: summary.is_none().then(|| "x".to_string()),
        summary,
        landed,
        committed,
        diverted,
    }
}

#[test]
fn rtls_metrics_percentiles() {
    use msgs::{FswMode, FswStatus};
    use sim_core::sim::{EndReason, EndState, Peaks};
    use sim_runner::outcome::RunSummary;

    // Twenty runs: prop at contact k*100 kg, max q k kPa, max heat k MW/m^2
    // (k = 1..=20); runs 0..17 landed (18), runs 18, 19 not.
    let mut records: Vec<RtlsRecord> = (0..20u64)
        .map(|i| {
            let k = (i + 1) as f64;
            let summary = RunSummary {
                end: EndReason::Settled,
                touchdown: None,
                final_status: FswStatus {
                    mode: FswMode::Touchdown,
                    fault_code: 0,
                },
                first_abort_t: None,
                fault_onset_t: None,
                end_state: EndState::default(),
                peaks: Peaks {
                    max_q_pa: k * 1000.0,
                    max_heat_w_m2: k * 1e6,
                    max_specific_force_mps2: 30.0,
                },
                prop_at_contact_kg: Some(k * 100.0),
            };
            record(i, Some(summary), i < 18, i % 2 == 0, false)
        })
        .collect();
    // Run 18 diverted after a false fault; run 19 aborted (NAV class).
    records[18].diverted = true;
    records[18]
        .summary
        .as_mut()
        .unwrap()
        .final_status
        .fault_code = 0x2000;
    let s19 = records[19].summary.as_mut().unwrap();
    s19.first_abort_t = Some(100.0);
    s19.final_status = FswStatus {
        mode: FswMode::Abort,
        fault_code: 0x0010,
    };
    s19.prop_at_contact_kg = None;
    // A crashed run counts in `runs` but not in the percentiles.
    records.push(record(20, None, false, false, false));

    let m = rtls_metrics(
        &records,
        &RtlsTargets {
            min_landing_pct: 85.0,
        },
    );
    assert_eq!(m.runs, 21);
    assert_eq!(m.landed_pct, 100.0 * 18.0 / 21.0);
    assert_eq!((m.diverted, m.aborted, m.false_fault_runs), (1, 1, 2));
    assert_eq!(m.committed_pct, 100.0 * 10.0 / 21.0);
    assert_eq!(
        m.prop_at_contact_kg,
        Pct {
            min: 100.0,
            p5: 100.0,
            p50: 1000.0,
            p95: 1900.0,
            max: 1900.0
        }
    );
    assert_eq!(
        m.max_q_pa,
        Pct {
            min: 1000.0,
            p5: 1000.0,
            p50: 10000.0,
            p95: 19000.0,
            max: 20000.0
        }
    );
    assert_eq!(m.max_heat_w_m2.p50, 10e6);
    assert!(m.pass);
    let strict = rtls_metrics(
        &records,
        &RtlsTargets {
            min_landing_pct: 90.0,
        },
    );
    assert!(!strict.pass);
    let empty = Pct::of(&[f64::NAN]);
    assert!(empty.min.is_nan() && empty.p50.is_nan() && empty.max.is_nan());
}

fn rtls_cli(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_sim-runner"))
        .arg("campaign")
        .args(["--vehicle", repo("vehicles/booster.toml").to_str().unwrap()])
        .args(["--campaign", rtls_path().to_str().unwrap()])
        .args(args)
        .output()
        .expect("spawn")
}

#[test]
#[ignore = "release: four 450 s RTLS runs, twice"]
fn rtls_smoke_campaign_runs() {
    let mut csvs = Vec::new();
    for threads in ["1", "2"] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().to_str().unwrap();
        let o = rtls_cli(&[
            "--runs",
            "4",
            "--threads",
            threads,
            "--seed",
            "1",
            "--out",
            out,
        ]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let stdout = String::from_utf8_lossy(&o.stdout);
        println!("threads {threads}:\n{stdout}");
        assert!(stdout.contains("RTLS: "), "{stdout}");
        let m = std::fs::read_to_string(dir.path().join("metrics.txt")).unwrap();
        for key in [
            "runs",
            "landed_pct",
            "diverted",
            "aborted",
            "false_fault_runs",
            "committed_pct",
            "prop_at_contact_kg.p50",
            "max_q_pa.max",
            "max_heat_w_m2.p95",
            "pass",
        ] {
            assert!(m.contains(&format!("{key} = ")), "{key}");
        }
        assert!(dir.path().join("failures").is_dir());
        let csv = std::fs::read_to_string(dir.path().join("summary.csv")).unwrap();
        let mut lines = csv.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        assert_eq!(header[0], "campaign_seed");
        let rows: Vec<&str> = lines.collect();
        assert_eq!(rows.len(), 4, "{csv}");
        for (i, row) in rows.iter().enumerate() {
            let f: Vec<&str> = row.split(',').collect();
            assert_eq!(f.len(), header.len(), "{row}");
            assert_eq!(f[0], "1", "{row}");
            assert_ne!(f[0], "2027");
            assert_eq!(f[1], i.to_string());
        }
        // Every non-landed run has its telemetry in failures/.
        let landed_col = header.iter().position(|h| *h == "landed").unwrap();
        for (i, row) in rows.iter().enumerate() {
            let landed = row.split(',').nth(landed_col).unwrap() == "true";
            let file = dir.path().join(format!("failures/run_{i}.parquet"));
            assert_eq!(file.is_file(), !landed, "run {i}");
        }
        csvs.push(csv);
    }
    assert_eq!(csvs[0], csvs[1]);
}
