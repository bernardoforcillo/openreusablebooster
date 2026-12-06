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
        assert_eq!(r.end, EndReason::GroundContact, "run {i}");
        let td = r.touchdown.unwrap();
        println!(
            "run {i}: start offset {:.1} m, impact offset {:.2} m",
            off[0].hypot(off[1]),
            td.horiz_offset_m
        );
        worst = worst.max(td.horiz_offset_m);
    }
    println!("max impact offset over 10 runs: {worst:.2} m");
    assert!(worst <= 100.0, "{worst}");
}
