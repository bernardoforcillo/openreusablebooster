use orb_lab_gpu::*;
use sim_core::Scenario;
use std::path::Path;

fn root(p: &str) -> String {
    format!("{}/../../{p}", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn booster_default_matches_toml() {
    let c = BatchConfig::booster_default().unwrap();
    assert_eq!(c.vehicle.mass.dry_mass, 22200.0);
    assert_eq!(c.vehicle.engine.thrust_vac, 914e3);
    assert_eq!(c.physics_hz, 1000);
    assert_eq!((c.pad_lat_deg, c.pad_lon_deg), (28.5, -80.6));
    assert_eq!(c.nominal.ignition_delay_s, 0.2);
    assert_eq!(c.nominal.throttle_tau_s, 0.1);
    assert_eq!(c.nominal.gimbal_tau_s, 0.05);
    c.validate().unwrap();
}

#[test]
fn envelope_defaults_match_m1_campaign() {
    let e = ResetEnvelope::default();
    assert_eq!(
        e.prop_kg,
        [2500.0 + 0.05 * 22200.0, 2500.0 + 0.15 * 22200.0]
    );
    assert_eq!(e.alt_m, [3000.0, 6000.0]);
    assert_eq!(e.descent_mps, [200.0, 350.0]);
    assert_eq!(e.offset_radius_m, 500.0);
    assert_eq!(e.tilt_max_deg, 10.0);
    assert_eq!(e.omega_max_deg_s, 0.5);
}

#[test]
fn invalid_params_rejected() {
    let c = BatchConfig::booster_default().unwrap();
    let check = |f: &dyn Fn(&mut EnvParams), field: &str| {
        let mut p = c.nominal.clone();
        f(&mut p);
        let e = p.validate().expect_err(field).to_string();
        assert!(e.contains(field), "{e}");
    };
    check(&|p| p.dry_mass_kg = 0.0, "dry_mass_kg");
    check(&|p| p.wind_enu_mps[1] = f64::NAN, "wind_enu_mps");
    check(&|p| p.thrust_loss_factor = 1.5, "thrust_loss_factor");
    check(&|p| p.cmd_delay_s = -1.0, "cmd_delay_s");
    check(&|p| p.inertia_scale = 0.4, "inertia_scale");
    let mut p = c.nominal.clone();
    p.dry_mass_kg = 0.0;
    assert_eq!(
        p.validate().unwrap_err().to_string(),
        "invalid config: env params: dry_mass_kg must be > 0"
    );
}

#[test]
fn gear_config_is_the_vehicle_landing_gear() {
    let text = std::fs::read_to_string(root("vehicles/booster.toml")).unwrap();
    let table: toml::Table = text.parse().unwrap();
    let gear = table["landing_gear"].as_table().unwrap();
    let g = BatchConfig::booster_default().unwrap().vehicle.landing_gear;
    let keys = [
        "azimuths_deg",
        "hinge_x_m",
        "hinge_radius_m",
        "foot_radius_m",
        "foot_below_nozzle_m",
        "deploy_s",
        "stow_s",
        "stiffness_n_per_m",
        "damping_n_s_per_m",
        "leg_max_load_n",
        "friction_mu",
        "friction_v_eps_mps",
        "aero_drag_area_m2",
        "aero_xcp_shift_m",
        "structural_impact_speed_mps",
        "structural_contact_max_s",
        "probe_spacing_m",
    ];
    for k in gear.keys() {
        assert!(
            keys.contains(&k.as_str()),
            "SYNC(Piano 4): unknown landing_gear key {k}"
        );
    }
    assert_eq!(gear.len(), keys.len());
    let num = |k: &str| gear[k].as_float().unwrap();
    let az: Vec<f64> = gear["azimuths_deg"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_float().unwrap())
        .collect();
    assert_eq!(az, g.azimuths_deg.to_vec(), "SYNC(Piano 4): azimuths_deg");
    let pairs = [
        ("hinge_x_m", g.hinge_x_m),
        ("hinge_radius_m", g.hinge_radius_m),
        ("foot_radius_m", g.foot_radius_m),
        ("foot_below_nozzle_m", g.foot_below_nozzle_m),
        ("deploy_s", g.deploy_s),
        ("stow_s", g.stow_s),
        ("stiffness_n_per_m", g.stiffness_n_per_m),
        ("damping_n_s_per_m", g.damping_n_s_per_m),
        ("leg_max_load_n", g.leg_max_load_n),
        ("friction_mu", g.friction_mu),
        ("friction_v_eps_mps", g.friction_v_eps_mps),
        ("aero_drag_area_m2", g.aero_drag_area_m2),
        ("aero_xcp_shift_m", g.aero_xcp_shift_m),
        ("structural_impact_speed_mps", g.structural_impact_speed_mps),
        ("structural_contact_max_s", g.structural_contact_max_s),
        ("probe_spacing_m", g.probe_spacing_m),
    ];
    for (k, v) in pairs {
        assert_eq!(num(k), v, "SYNC(Piano 4): {k}");
    }
    assert_eq!(g.leg_max_load_n, 3.4e5);
    assert_eq!(g.structural_contact_max_s, 0.1);
    assert_eq!(g.probe_spacing_m, 5.0);
}

#[test]
fn initial_condition_from_scenario() {
    let s = Scenario::load(Path::new(&root("scenarios/landing_6km.toml"))).unwrap();
    let ic = InitialCondition::from_scenario(&s);
    assert_eq!(ic.alt_m, 6000.0);
    assert_eq!(ic.vel_enu_mps, [0.0, 0.0, -300.0]);
    assert_eq!(ic.tilt_deg, 4.0);
    assert_eq!(ic.tilt_azimuth_deg, 30.0);
    assert_eq!(ic.prop_mass_kg, 5830.0);
    assert_eq!(ic.gear_pos, 0.0);
}

#[test]
fn initial_condition_to_scenario_round_trips() {
    let base = Scenario::load(Path::new(&root("scenarios/landing_6km.toml"))).unwrap();
    let ic = InitialCondition {
        alt_m: 4321.0,
        offset_en_m: [700.0, -300.0],
        vel_enu_mps: [5.0, -6.0, -250.0],
        tilt_deg: 7.5,
        tilt_azimuth_deg: 123.0,
        omega_b: [0.001, -0.002, 0.003],
        prop_mass_kg: 4000.0,
        gear_pos: 1.0,
    };
    let wind = [3.0, -4.0, 0.0];
    let s = ic.to_scenario(&base, wind);
    assert_eq!(InitialCondition::from_scenario(&s), ic);
    assert_eq!(s.env.wind_enu_mps, wind);
}

#[test]
fn negative_descent_is_rejected() {
    let mut c = BatchConfig::booster_default().unwrap();
    c.envelope.descent_mps = [-1.0, 10.0];
    let e = c.validate().unwrap_err().to_string();
    assert!(e.contains("descent_mps"), "{e}");
}

#[test]
fn new_flags_default_off() {
    let c = BatchConfig::booster_default().unwrap();
    assert!(!EnvParams::nominal(&c.vehicle).gear_lock_fails);
    assert!(!c.freeze_on_end);
}
