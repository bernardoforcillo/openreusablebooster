use orb_lab::config::TaskConfig;
use orb_lab_gpu::{BatchConfig, Randomization, ResetEnvelope};

const LANDING: &str = include_str!("../../../tasks/landing-v0.toml");

fn err_of(text: &str) -> String {
    TaskConfig::from_toml_str(text)
        .expect_err("config must be rejected")
        .to_string()
}

#[test]
fn builtin_tasks_parse_and_validate() {
    assert_eq!(
        TaskConfig::builtin_names(),
        ["Landing-v0", "Landing-Hard-v0"]
    );
    let l = TaskConfig::builtin("Landing-v0").unwrap();
    assert_eq!(l.observations.terms.len(), 14);
    assert_eq!(l.observations.history, 1);
    assert_eq!(l.policy_dt(), 0.02);
    assert_eq!(l.max_episode_steps(), 6000);
    assert!(l.curriculum.enabled);
    let h = TaskConfig::builtin("Landing-Hard-v0").unwrap();
    assert_eq!(h.observations.history, 3);
    assert_eq!(h.observations.latency_max_steps, 2);
    assert_eq!(h.max_episode_steps(), 7500);
    assert_eq!(h.events.faults.fraction, 0.3);
    assert!(TaskConfig::builtin("nope").is_err());
}

#[test]
fn unknown_key_is_rejected_with_its_name() {
    let text = LANDING.replace("[rewards]\n", "[rewards]\nfoo = 1\n");
    assert!(err_of(&text).contains("foo"));
}

#[test]
fn invalid_values_name_the_key() {
    let cases: &[(&str, &str, &str)] = &[
        ("decimation = 20", "decimation = 0", "\"sim.decimation\""),
        ("history = 1", "history = 0", "\"observations.history\""),
        ("clip = 10.0", "clip = 0.0", "\"observations.clip\""),
        (
            "{ term = \"progress\", weight = 1.0",
            "{ term = \"progress\", weight = nan",
            "\"rewards.terms[0].weight\"",
        ),
        (
            "a_ref_frac = 0.7",
            "a_ref_frac = 0.0",
            "\"rewards.terms[0].a_ref_frac\"",
        ),
        (
            "alt_m = [3000.0, 6000.0]",
            "alt_m = [6000.0, 3000.0]",
            "\"events.envelope.alt_m\"",
        ),
        (
            "descent_mps = [200.0, 350.0]",
            "descent_mps = [-10.0, 300.0]",
            "\"events.envelope.descent_mps\"",
        ),
        (
            "iip_error_radius_m = 50.0",
            "iip_error_radius_m = -1.0",
            "\"events.envelope.iip_error_radius_m\"",
        ),
        ("gamma = 0.99", "gamma = 1.5", "\"rewards.gamma\""),
        (
            "vehicle = \"booster\"",
            "vehicle = \"x\"",
            "\"task.vehicle\"",
        ),
        (
            "engine_cutoff = 0.05",
            "engine_cutoff = 1.0",
            "\"actions.engine_cutoff\"",
        ),
        (
            "success_threshold = 0.8",
            "success_threshold = 0",
            "\"curriculum.success_threshold\"",
        ),
        (
            "episode_s = 120.0",
            "episode_s = 0.0005",
            "\"terminations.episode_s\"",
        ),
        (
            "episode_s = 120.0",
            "episode_s = 5.0e6",
            "\"terminations.episode_s\"",
        ),
    ];
    for (from, to, key) in cases {
        assert!(LANDING.contains(from), "fixture lacks {from}");
        let e = err_of(&LANDING.replacen(from, to, 1));
        assert!(e.contains(key), "{to}: expected {key} in `{e}`");
    }
    let faults = format!("{LANDING}\n[events.faults]\nfraction = 0.3\n");
    assert!(err_of(&faults).contains("\"events.faults\""));
}

#[test]
fn episode_steps_are_tick_exact() {
    let mut c = TaskConfig::builtin("Landing-v0").unwrap();
    for (s, steps) in [
        (8.06, 403),
        (16.1, 805),
        (0.22, 11),
        (0.2, 10),
        (0.02, 1),
        (120.0, 6000),
    ] {
        c.terminations.episode_s = s;
        c.validate().unwrap();
        assert_eq!(c.max_episode_steps(), steps, "episode_s {s}");
    }
    c.sim.decimation = 1;
    c.terminations.episode_s = 8.06;
    c.validate().unwrap();
    assert_eq!(c.max_episode_steps(), 8060);
}

#[test]
fn batch_config_follows_the_task() {
    let b = TaskConfig::builtin("Landing-v0")
        .unwrap()
        .batch_config()
        .unwrap();
    assert_eq!(b.physics_hz, 1000);
    assert_eq!(b.randomization, Randomization::default());
}

#[test]
fn envelope_round_trips() {
    let c = TaskConfig::builtin("Landing-v0").unwrap();
    assert_eq!(c.events.envelope.to_envelope(), ResetEnvelope::default());
}

#[test]
fn landing_v0_envelope_matches_m1_campaign() {
    let m1: toml::Value =
        toml::from_str(include_str!("../../../scenarios/m1_campaign.toml")).unwrap();
    let env = &m1["envelope"];
    let e = &TaskConfig::builtin("Landing-v0").unwrap().events.envelope;
    let pair = |v: &toml::Value| -> [f64; 2] {
        let a = v.as_array().unwrap();
        [a[0].as_float().unwrap(), a[1].as_float().unwrap()]
    };
    let num = |k: &str| env[k].as_float().unwrap();
    assert_eq!(pair(&env["alt_m"]), e.alt_m);
    assert_eq!(pair(&env["descent_mps"]), e.descent_mps);
    assert_eq!(num("offset_radius_m"), e.offset_radius_m);
    assert_eq!(num("iip_error_radius_m"), e.iip_error_radius_m);
    assert_eq!(num("tilt_max_deg"), e.tilt_max_deg);
    assert_eq!(num("tilt_jitter_deg"), e.tilt_jitter_deg);
    assert_eq!(num("omega_max_deg_s"), e.omega_max_deg_s);
    let dry = BatchConfig::booster_default()
        .unwrap()
        .vehicle
        .mass
        .dry_mass;
    let frac = pair(&env["prop_margin_frac"]);
    let base = num("prop_base_kg");
    for (f, want) in frac.iter().zip(e.prop_kg) {
        assert!((base + f * dry - want).abs() < 1e-9);
    }
}
