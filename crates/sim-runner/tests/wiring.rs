//! Cross-check between the FSW and the simulator models, and generation of the
//! navigation handover state (Plan 2, Task 5).

use fsw::config::{LateralLaw, MAX_AERO_POINTS};
use fsw::engine::ThrottleModel;
use fsw::env::{PadFrame, atmosphere, gravity_ecef};
use fsw::math::{Quat, Vec3};
use sim_core::scenario::Scenario;
use sim_core::sim::Simulation;
use sim_models::env::atmosphere::{Atmosphere, UsStd1976};
use sim_models::env::earth::{enu_basis, geodetic_to_ecef, geometric_to_geopotential};
use sim_models::env::gravity::{Gravity, PointMassJ2};
use sim_models::vehicle::VehicleConfig;
use sim_models::vehicle::engine::Engine;
use sim_runner::wiring::{HANDOVER_SEED_ID, fsw_config, nav_init, vehicle_params};

const VEHICLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

const SCENARIO: &str = r#"
name = "wiring"
seed = 7
duration_s = 60.0
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
alt_m = 4500.0
vel_enu_mps = [0.0, 0.0, -270.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 4720.0
omega_b = [0.0, 0.0, 0.0]

[env]
atmosphere = true
wind_enu_mps = [0.0, 0.0, 0.0]
"#;

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(std::path::Path::new(VEHICLE)).unwrap()
}

fn scenario(seed: u64) -> Scenario {
    let mut s: Scenario = SCENARIO.parse().unwrap();
    s.seed = seed;
    s
}

fn sim(seed: u64) -> Simulation {
    Simulation::new(vehicle(), scenario(seed)).unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn vehicle_params_from_booster() {
    let p = vehicle_params(&vehicle()).unwrap();
    assert_eq!(p.dry_mass, 22200.0);
    assert_eq!(p.thrust_vac, 914e3);
    assert_eq!(p.ignition_delay_s, 0.2);
    assert_eq!(p.throttle_tau_s, 0.1);
    assert_eq!(p.gimbal_max_rad, 5f64.to_radians());
    assert_eq!(p.ca0_len, 12);
    assert!((p.ca0_at(0.0) - 0.30).abs() < 1e-12);
    assert_eq!(p.dry_inertia_t, 3.0e6);
}

#[test]
fn ca0_is_the_magnitude_of_the_engine_first_column() {
    let v = vehicle();
    let p = vehicle_params(&v).unwrap();
    let last = v.aero.aoa_deg.len() - 1;
    assert_eq!(v.aero.aoa_deg[last], 180.0);
    for (i, row) in v.aero.ca.iter().enumerate() {
        assert_eq!(p.ca0_mach[i], v.aero.mach[i]);
        assert!((p.ca0[i] - row[last].abs()).abs() < 1e-12, "node {i}");
        assert!(p.ca0[i] > 0.0, "node {i}");
    }
}

#[test]
fn fsw_mass_props_match_sim_models() {
    let v = vehicle();
    let p = vehicle_params(&v).unwrap();
    let m = v.mass_model();
    for prop in [0.0, 1000.0, 3000.0, 6000.0] {
        let a = p.mass_props(prop);
        let b = m.properties(prop);
        assert!(rel(a.mass, b.mass) < 1e-12, "mass at {prop}");
        assert!(rel(a.cg_x, b.cg_x) < 1e-12, "cg at {prop}");
        assert!(
            rel(a.inertia_t, b.inertia_b[(1, 1)]) < 1e-12,
            "inertia at {prop}"
        );
    }
}

#[test]
fn fsw_engine_matches_linear_engine() {
    let v = vehicle();
    let p = vehicle_params(&v).unwrap();
    let e = v.engine();
    for thr in [0.1, 0.4, 0.7, 1.0] {
        for pa in [0.0, 50_000.0, 101_325.0] {
            let o = e.output(thr, pa, 1000.0);
            assert!(rel(p.thrust(thr, pa), o.thrust) < 1e-12, "{thr} {pa}");
            assert!(rel(p.mdot(thr), o.mdot) < 1e-12, "{thr}");
        }
    }
}

#[test]
fn fsw_throttle_model_matches_actuator() {
    let v = vehicle();
    let p = vehicle_params(&v).unwrap();
    let mut model = ThrottleModel::new(&p);
    let mut act = v.throttle();
    let seq: [(bool, f64, f64); 5] = [
        (false, 0.0, 0.1),
        (true, 0.8, 1.0),
        (true, 0.5, 1.0),
        (false, 0.0, 0.05),
        (true, 1.0, 0.5),
    ];
    let dt = 1e-3;
    for (on, cmd, dur) in seq {
        let n = (dur / dt).round() as usize;
        for i in 0..n {
            let a = act.update(on, cmd, dt);
            let b = model.update(on, cmd, dt);
            assert!(
                (a - b).abs() < 1e-12,
                "step {i} of ({on}, {cmd}): {a} vs {b}"
            );
            assert!((model.level() - act.level()).abs() < 1e-12);
        }
    }
}

#[test]
fn fsw_env_matches_sim_models() {
    // Gravity at five points.
    let re = 6378137.0;
    let pad = geodetic_to_ecef(28.5f64.to_radians(), (-80.6f64).to_radians(), 0.0);
    let pad6 = geodetic_to_ecef(28.5f64.to_radians(), (-80.6f64).to_radians(), 6000.0);
    let pts = [
        [re, 0.0, 0.0],
        [0.0, 0.0, re],
        [pad.x, pad.y, pad.z],
        [pad6.x, pad6.y, pad6.z],
        [3.1e6, -4.2e6, 2.9e6],
    ];
    for q in pts {
        let g = gravity_ecef(Vec3::new(q[0], q[1], q[2]));
        let r = PointMassJ2::EARTH.accel_i(&nalgebra::Vector3::new(q[0], q[1], q[2]));
        let scale = r.norm();
        for (a, b) in [(g.x, r.x), (g.y, r.y), (g.z, r.z)] {
            assert!((a - b).abs() / scale < 1e-12, "{q:?}");
        }
    }
    // Atmosphere.
    let mut h = 0.0;
    while h <= 20_000.0 {
        let a = atmosphere(h);
        let s = UsStd1976.sample(geometric_to_geopotential(h));
        assert!(rel(a.pressure, s.pressure) < 1e-9, "p at {h}");
        assert!(rel(a.density, s.density) < 1e-9, "rho at {h}");
        h += 500.0;
    }
    // Pad frame.
    let (lat, lon) = (28.5f64.to_radians(), (-80.6f64).to_radians());
    let f = PadFrame::new(lat, lon);
    let o = geodetic_to_ecef(lat, lon, 0.0);
    assert!((f.origin_ecef.x - o.x).abs() < 1e-6);
    assert!((f.origin_ecef.y - o.y).abs() < 1e-6);
    assert!((f.origin_ecef.z - o.z).abs() < 1e-6);
    let b = enu_basis(lat, lon);
    for c in 0..3 {
        for r in 0..3 {
            assert!((f.c_enu_ecef.m[r][c] - b[(r, c)]).abs() < 1e-15);
        }
    }
}

/// Small-angle rotation vector of `a * conj(b)` (sign of `w` folded in).
fn rotvec_err(a: [f64; 4], b: [f64; 4]) -> [f64; 3] {
    let qa = Quat::from_array(a);
    let qb = Quat::from_array(b);
    let e = qa.mul(&qb.conj());
    let s = if e.w < 0.0 { -2.0 } else { 2.0 };
    [s * e.x, s * e.y, s * e.z]
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn sd(xs: &[f64]) -> f64 {
    let m = mean(xs);
    (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() as f64 - 1.0)).sqrt()
}

#[test]
fn nav_init_errors_have_declared_sigma() {
    let (lat, lon) = (28.5f64.to_radians(), (-80.6f64).to_radians());
    let b = enu_basis(lat, lon);
    // True ground velocity in ECEF: the scenario's ENU velocity.
    let v_true = b * nalgebra::Vector3::new(0.0, 0.0, -270.0);
    let mut pos = [vec![], vec![], vec![]];
    let mut vel = [vec![], vec![], vec![]];
    let mut att = [vec![], vec![], vec![]];
    let mut prop = vec![];
    for seed in 0..2000u64 {
        let s = sim(seed);
        let truth = s.initial_state();
        let n = nav_init(&s);
        if seed == 0 {
            assert_eq!(n.sigma_pos_m, 3.0);
            assert_eq!(n.sigma_vel_mps, 0.3);
            assert_eq!(n.sigma_att_rad, 0.5f64.to_radians());
            // max(1 % of 4720, 50) = 50 kg.
            assert_eq!(n.sigma_prop_kg, 50.0);
        }
        let tp = [truth.pos_i.x, truth.pos_i.y, truth.pos_i.z];
        for i in 0..3 {
            pos[i].push(n.pos_ecef[i] - tp[i]);
            vel[i].push(n.vel_ecef[i] - v_true[i]);
        }
        let q = truth.att_ib;
        let e = rotvec_err(n.q_ecef_b, [q.w, q.i, q.j, q.k]);
        for i in 0..3 {
            att[i].push(e[i].to_degrees());
        }
        prop.push(n.prop_mass_kg - truth.prop_mass);
    }
    for i in 0..3 {
        let p = sd(&pos[i]);
        assert!((2.7..=3.3).contains(&p), "position axis {i}: {p}");
        let v = sd(&vel[i]);
        assert!((0.27..=0.33).contains(&v), "velocity axis {i}: {v}");
        // Unbiased: the ECEF velocity excludes the Earth rotation term
        // (Omega x r is ~400 m/s at this latitude).
        let m = mean(&vel[i]);
        assert!(m.abs() < 0.05, "velocity bias axis {i}: {m}");
        let a = sd(&att[i]);
        assert!((0.45..=0.55).contains(&a), "attitude axis {i}: {a}");
    }
    let p = sd(&prop);
    assert!((45.0..=55.0).contains(&p), "propellant: {p}");
}

#[test]
fn nav_init_draw_order_and_attitude_composition() {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Normal};
    let s = sim(42);
    let truth = s.initial_state();
    let n = nav_init(&s);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42 ^ HANDOVER_SEED_ID);
    let mut draw = |sigma: f64| Normal::new(0.0, sigma).unwrap().sample(&mut rng);
    let sa = 0.5f64.to_radians();
    let dp = [draw(3.0), draw(3.0), draw(3.0)];
    let dv = [draw(0.3), draw(0.3), draw(0.3)];
    let da = Vec3::new(draw(sa), draw(sa), draw(sa));
    let dm = draw(50.0);
    let tp = [truth.pos_i.x, truth.pos_i.y, truth.pos_i.z];
    let w = nalgebra::Vector3::new(0.0, 0.0, sim_models::env::earth::OMEGA_EARTH);
    let ve = truth.vel_i - w.cross(&truth.pos_i);
    for i in 0..3 {
        assert_eq!(n.pos_ecef[i], tp[i] + dp[i], "position axis {i}");
        assert_eq!(n.vel_ecef[i], ve[i] + dv[i], "velocity axis {i}");
    }
    let q = truth.att_ib;
    let q_true = Quat::from_array([q.w, q.i, q.j, q.k]);
    let q_est = Quat::from_rotvec(da).mul(&q_true).normalized();
    assert_eq!(n.q_ecef_b, q_est.to_array());
    assert_eq!(n.prop_mass_kg, 4720.0 + dm);
}

#[test]
fn nav_init_sigma_prop_scales_with_propellant() {
    let mut sc = scenario(5);
    sc.initial.prop_mass_kg = 8000.0;
    let s = Simulation::new(vehicle(), sc).unwrap();
    assert!((nav_init(&s).sigma_prop_kg - 80.0).abs() < 1e-12);
}

#[test]
fn nav_init_is_deterministic() {
    let a = nav_init(&sim(11));
    let b = nav_init(&sim(11));
    let c = nav_init(&sim(12));
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(HANDOVER_SEED_ID, 0x4841_4E44_0000_0005);
    assert_eq!(a.t, msgs::TimeNs(0));
}

#[test]
fn fsw_config_assembles_pad_and_init() {
    let s = sim(3);
    let c = fsw_config(&vehicle(), &s, LateralLaw::Cascade).unwrap();
    assert_eq!(c.vehicle, vehicle_params(&vehicle()).unwrap());
    assert_eq!(c.pad_lat_rad, 28.5f64.to_radians());
    assert_eq!(c.pad_lon_rad, (-80.6f64).to_radians());
    assert_eq!(c.init, nav_init(&s));
    assert_eq!(c.lateral, LateralLaw::Cascade);
}

#[test]
fn invalid_fsw_config_is_rejected_with_context() {
    let s = sim(1);
    let mut v = vehicle();
    v.gimbal.max_angle_deg = -5.0;
    let e = fsw_config(&v, &s, LateralLaw::Cascade).unwrap_err();
    assert!(e.contains("invalid FSW configuration"), "{e}");
    assert!(e.contains("vehicle.gimbal_max_rad"), "{e}");

    let mut v = vehicle();
    v.engine.min_throttle = v.engine.max_throttle + 0.1;
    let e = fsw_config(&v, &s, LateralLaw::Cascade).unwrap_err();
    assert!(e.contains("vehicle.min_throttle"), "{e}");
}

#[test]
fn oversized_aero_grid_is_rejected() {
    let mut v = vehicle();
    let n = MAX_AERO_POINTS + 1;
    assert_eq!(n, 17);
    v.aero.mach = (0..n).map(|i| i as f64).collect();
    v.aero.ca = vec![v.aero.ca[0].clone(); n];
    v.aero.cn = vec![v.aero.cn[0].clone(); n];
    v.aero.xcp = vec![v.aero.xcp[0].clone(); n];
    let e = vehicle_params(&v).unwrap_err();
    assert!(e.to_lowercase().contains("mach"), "{e}");
    let e = fsw_config(&v, &sim(1), LateralLaw::Cascade).unwrap_err();
    assert!(e.to_lowercase().contains("mach"), "{e}");
}
