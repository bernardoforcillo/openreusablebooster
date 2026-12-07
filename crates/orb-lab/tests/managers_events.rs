use orb_lab::config::{ObsMode, TaskConfig};
use orb_lab::curriculum::Curriculum;
use orb_lab::events::{EpisodeSetup, EventManager, EventSetup, Fault};
use orb_lab::fall::FallModel;
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::layout::{PURPOSE_EVENT, PURPOSE_FAULT};
use orb_lab_gpu::rng::{counter, key_from_seed, uniforms4};
use orb_lab_gpu::{EnvParams, NoiseSigmas};
use rayon::prelude::*;
use sim_models::vehicle::VehicleConfig;

const SEED: u64 = 42;
const G: f64 = 9.80;

fn task(name: &str) -> TaskConfig {
    TaskConfig::builtin(name).unwrap()
}

fn vehicle_and_nominal() -> (VehicleConfig, EnvParams) {
    let b = task("Landing-v0").batch_config().unwrap();
    (b.vehicle, b.nominal)
}

fn manager(t: &TaskConfig, mode: ObsMode, seed: u64) -> EventManager {
    let (vehicle, nominal) = vehicle_and_nominal();
    EventManager::new(EventSetup {
        cfg: &t.events,
        vehicle: &vehicle,
        nominal: &nominal,
        obs_mode: mode,
        latency_max_steps: t.observations.latency_max_steps,
        seed,
    })
    .unwrap()
}

/// `n` samples of env `i % 64`, episode `i / 64`, in index order.
fn samples(m: &EventManager, t: &TaskConfig, n: u32) -> Vec<(u32, u32, EpisodeSetup)> {
    let env = t.events.envelope.clone();
    (0..n)
        .into_par_iter()
        .map(|i| (i % 64, i / 64, m.sample(i % 64, i / 64, &env)))
        .collect()
}

fn hyp(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Angle difference wrapped to [-180, 180).
fn ang_diff_deg(a: f64, b: f64) -> f64 {
    (a - b + 540.0).rem_euclid(360.0) - 180.0
}

#[test]
fn sampling_is_deterministic_and_episode_dependent() {
    let t = task("Landing-Hard-v0");
    let m = manager(&t, ObsMode::Sensors, SEED);
    let m2 = manager(&t, ObsMode::Sensors, SEED);
    let env = &t.events.envelope;
    let a = m.sample(3, 7, env);
    assert_eq!(a, m.sample(3, 7, env));
    assert_eq!(a, m2.sample(3, 7, env));
    assert_ne!(m.sample(0, 0, env), m.sample(0, 1, env));
    assert_ne!(m.sample(0, 0, env), m.sample(1, 0, env));
    assert_ne!(
        m.sample(0, 0, env),
        manager(&t, ObsMode::Sensors, SEED + 1).sample(0, 0, env)
    );
}

#[test]
fn samples_stay_in_the_envelope() {
    let t = task("Landing-v0");
    let m = manager(&t, ObsMode::Sensors, SEED);
    let (vehicle, nom) = vehicle_and_nominal();
    let fall = FallModel::new(&vehicle, &nom, true).unwrap();
    let all = samples(&m, &t, 10_000);
    let w = 0.5f64.to_radians() + 1e-12;
    let within = |v: f64, lo: f64, hi: f64| v >= lo - 1e-9 && v <= hi + 1e-9;
    let worst_miss = all
        .par_iter()
        .map(|(env_id, _, s)| {
            let ic = &s.init.ic;
            let p = &s.init.params;
            ic.validate().unwrap();
            p.validate().unwrap();
            assert!(within(ic.alt_m, 3000.0, 6000.0), "{ic:?}");
            assert!(within(ic.vel_enu_mps[2], -350.0, -200.0), "{ic:?}");
            assert!(hyp(&ic.offset_en_m) <= 500.0 + 1e-9, "{ic:?}");
            assert!(within(ic.tilt_deg, 0.0, 10.0), "{ic:?}");
            assert_eq!(ic.omega_b[0], 0.0);
            assert!(
                ic.omega_b[1].abs() <= w && ic.omega_b[2].abs() <= w,
                "{ic:?}"
            );
            assert!(within(ic.prop_mass_kg, 3610.0, 5830.0), "{ic:?}");
            assert_eq!(ic.gear_pos, 0.0);
            assert!(within(p.dry_mass_kg / nom.dry_mass_kg, 0.98, 1.02), "{p:?}");
            assert!(
                within(p.thrust_vac_n / nom.thrust_vac_n, 0.98, 1.02),
                "{p:?}"
            );
            assert!(within(p.isp_vac_s / nom.isp_vac_s, 0.99, 1.01), "{p:?}");
            assert!(within(p.ca_scale / nom.ca_scale, 0.9, 1.1), "{p:?}");
            assert!(within(p.cn_scale / nom.cn_scale, 0.9, 1.1), "{p:?}");
            assert!(hyp(&p.wind_enu_mps[..2]) <= 10.0 + 1e-9, "{p:?}");
            assert_eq!(p.wind_enu_mps[2], 0.0);
            assert!(within(p.cmd_delay_s, 0.0, 0.01), "{p:?}");
            assert!(p.inertia_scale >= 0.5, "{p:?}");
            assert_eq!(s.fault, Fault::None);
            assert_eq!(s.latency_steps, 0);
            assert_eq!(s.init.seed, SEED + u64::from(*env_id));
            assert!(!p.gear_lock_fails);
            assert_eq!(p.thrust_loss_factor, 1.0);
            let imp = fall.impact_en(ic.alt_m, ic.vel_enu_mps, ic.prop_mass_kg);
            let miss = (ic.offset_en_m[0] + imp[0]).hypot(ic.offset_en_m[1] + imp[1]);
            assert!(miss <= 50.0 + 2.0, "impact {miss} m from the pad: {ic:?}");
            miss
        })
        .reduce(|| 0.0, f64::max);
    let mean_alt = all.iter().map(|(_, _, s)| s.init.ic.alt_m).sum::<f64>() / all.len() as f64;
    assert!((mean_alt - 4500.0).abs() <= 50.0, "mean alt {mean_alt}");
    let vh_max = all
        .iter()
        .map(|(_, _, s)| hyp(&s.init.ic.vel_enu_mps[..2]))
        .fold(0.0, f64::max);
    println!(
        "mean alt {mean_alt:.1} m, largest horizontal speed {vh_max:.2} m/s, worst impact distance {worst_miss:.2} m"
    );
}

#[test]
fn tilt_points_against_the_horizontal_velocity() {
    let mut t = task("Landing-v0");
    t.events.envelope.tilt_jitter_deg = 0.0;
    let m = manager(&t, ObsMode::Sensors, SEED);
    let mut checked = 0;
    for (_, _, s) in samples(&m, &t, 2000) {
        let ic = &s.init.ic;
        let [ve, vn, vu] = ic.vel_enu_mps;
        let vh = ve.hypot(vn);
        if vh <= 0.1 {
            continue;
        }
        checked += 1;
        let want = (vh / -vu).atan().to_degrees().min(10.0);
        assert!((ic.tilt_deg - want).abs() <= 1e-9, "{ic:?} want {want}");
        let az = (-ve).atan2(-vn).to_degrees();
        assert!(
            ang_diff_deg(ic.tilt_azimuth_deg, az).abs() <= 1e-6,
            "{ic:?} want az {az}"
        );
    }
    assert!(checked > 1500, "only {checked} samples with v_h > 0.1");
}

#[test]
fn state_mode_zeroes_noise() {
    for name in ["Landing-v0", "Landing-Hard-v0"] {
        let t = task(name);
        let m = manager(&t, ObsMode::State, SEED);
        for (_, _, s) in samples(&m, &t, 500) {
            assert_eq!(s.init.params.noise, NoiseSigmas::ZERO, "{name}");
        }
    }
    // Sensor mode keeps the nominal noise on Landing-v0 (noise_scale = 1).
    let t = task("Landing-v0");
    let s = manager(&t, ObsMode::Sensors, SEED).sample(0, 0, &t.events.envelope);
    assert_eq!(s.init.params.noise, vehicle_and_nominal().1.noise);
}

#[test]
fn hard_faults_follow_the_fractions() {
    let t = task("Landing-Hard-v0");
    let m = manager(&t, ObsMode::Sensors, SEED);
    let (_, nom) = vehicle_and_nominal();
    let key = key_from_seed(SEED);
    let all = samples(&m, &t, 20_000);
    let n = all.len() as f64;
    let mut counts = [0usize; 4];
    let mut lat = [0usize; 3];
    for (env_id, ep, s) in &all {
        counts[s.fault as usize] += 1;
        assert!(s.latency_steps <= 2, "{}", s.latency_steps);
        lat[s.latency_steps as usize] += 1;
        let p = &s.init.params;
        p.validate().unwrap();
        s.init.ic.validate().unwrap();
        let ctr = counter(*env_id, *ep, 0, PURPOSE_EVENT, 6);
        let u = f64::from(uniforms4(key, ctr)[0]);
        let noise_scale = 0.8 + (1.5 - 0.8) * u;
        let ratios = [
            (p.noise.pos_m, nom.noise.pos_m),
            (p.noise.vel_mps, nom.noise.vel_mps),
            (p.noise.att_rad, nom.noise.att_rad),
            (p.noise.gyro_rps, nom.noise.gyro_rps),
            (p.noise.accel_mps2, nom.noise.accel_mps2),
            (p.noise.alt_m, nom.noise.alt_m),
        ];
        assert_eq!(s.fault == Fault::GearLock, p.gear_lock_fails);
        match s.fault {
            Fault::ThrustLoss => {
                assert!(
                    (0.5..=0.75).contains(&p.thrust_loss_factor),
                    "{}",
                    p.thrust_loss_factor
                );
                assert!(
                    (2.0..=40.0).contains(&p.thrust_loss_onset_s),
                    "{}",
                    p.thrust_loss_onset_s
                );
            }
            _ => {
                assert_eq!(p.thrust_loss_factor, 1.0);
                assert_eq!(p.thrust_loss_onset_s, nom.thrust_loss_onset_s);
            }
        }
        for (got, base) in ratios {
            let base = base * noise_scale;
            if s.fault == Fault::SensorNoise {
                assert!(
                    got >= 10.0 * base * (1.0 - 1e-12) && got <= 20.0 * base * (1.0 + 1e-12),
                    "sigma {got} vs base {base}"
                );
            } else {
                assert!(
                    (got - base).abs() <= 1e-12 * base.max(1.0),
                    "{got} vs {base}"
                );
            }
        }
    }
    let faults = (counts[1] + counts[2] + counts[3]) as f64;
    let frac = faults / n;
    let shares = [
        counts[1] as f64 / faults,
        counts[2] as f64 / faults,
        counts[3] as f64 / faults,
    ];
    let lat_shares = lat.map(|c| c as f64 / n);
    println!(
        "fault fraction {frac:.4}, shares (thrust loss, sensor noise, gear lock) {shares:.4?}, latency shares {lat_shares:.4?}"
    );
    assert!((frac - 0.3).abs() <= 0.015, "{frac}");
    assert!((shares[0] - 0.5).abs() <= 0.03, "{shares:?}");
    assert!((shares[1] - 0.43).abs() <= 0.03, "{shares:?}");
    assert!((shares[2] - 0.07).abs() <= 0.01, "{shares:?}");
    for s in lat_shares {
        assert!((s - 1.0 / 3.0).abs() <= 0.02, "{lat_shares:?}");
    }
    // The fault draw uses PURPOSE_FAULT block 0, lane 0 against the fraction.
    for (env_id, ep, s) in all.iter().take(2000) {
        let u = uniforms4(key, counter(*env_id, *ep, 0, PURPOSE_FAULT, 0)).map(f64::from);
        assert_eq!(s.fault != Fault::None, u[0] < 0.3);
    }
}

fn curriculum(window: u32) -> Curriculum {
    let t = task("Landing-v0");
    let mut c = t.curriculum.clone();
    c.window = window;
    c.step = 0.1;
    c.success_threshold = 0.8;
    c.start_level = 0.0;
    c.enabled = true;
    Curriculum::new(&c, &t.events.envelope)
}

#[test]
fn curriculum_grows_on_success_only() {
    let mut c = curriculum(4);
    assert_eq!(c.level(), 0.0);
    for landed in [true, true, true, false] {
        let l = c.level();
        c.record(landed, l);
    }
    assert_eq!(c.level(), 0.0, "0.75 < 0.8 must not grow");
    for _ in 0..4 {
        let l = c.level();
        c.record(true, l);
    }
    assert!((c.level() - 0.1).abs() <= 1e-12, "{}", c.level());
    let mut prev = c.level();
    for _ in 0..40 {
        let l = c.level();
        c.record(true, l);
        assert!(c.level() >= prev, "the level decreased");
        prev = c.level();
    }
    assert_eq!(c.level(), 1.0);
    // Failures never lower it.
    for _ in 0..8 {
        let l = c.level();
        c.record(false, l);
    }
    assert_eq!(c.level(), 1.0);
}

#[test]
fn curriculum_counts_only_current_level_episodes() {
    let mut c = curriculum(4);
    // One policy step ends 40 episodes, all started at level 0.0.
    for _ in 0..40 {
        c.record(true, 0.0);
    }
    assert!((c.level() - 0.1).abs() <= 1e-12, "{}", c.level());
    let l1 = c.level();
    for _ in 0..3 {
        c.record(true, l1);
    }
    c.record(true, 0.0);
    assert_eq!(c.level(), l1, "a stale episode completed the window");
    // The fourth current-level episode completes it.
    c.record(true, l1);
    assert!((c.level() - 0.2).abs() <= 1e-12, "{}", c.level());
}

#[test]
fn curriculum_envelope_interpolates() {
    let t = task("Landing-v0");
    let mut cfg = t.curriculum.clone();
    cfg.start_level = 0.5;
    let e = Curriculum::new(&cfg, &t.events.envelope).envelope();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9;
    assert!(
        close(e.alt_m[0], 1750.0) && close(e.alt_m[1], 3400.0),
        "{e:?}"
    );
    assert!(
        close(e.descent_mps[0], 130.0) && close(e.descent_mps[1], 220.0),
        "{e:?}"
    );
    assert!(close(e.offset_radius_m, 260.0), "{e:?}");
    assert!(close(e.iip_error_radius_m, 27.5), "{e:?}");
    assert!(close(e.tilt_max_deg, 6.0), "{e:?}");
    assert!(close(e.tilt_jitter_deg, 3.0), "{e:?}");
    assert_eq!(e.gear_pos, t.events.envelope.gear_pos);

    cfg.start_level = 1.0;
    let c = Curriculum::new(&cfg, &t.events.envelope);
    assert_eq!(c.envelope(), t.events.envelope);
    cfg.start_level = 0.0;
    assert_eq!(
        Curriculum::new(&cfg, &t.events.envelope).envelope(),
        t.curriculum.easy
    );

    cfg.enabled = false;
    let c = Curriculum::new(&cfg, &t.events.envelope);
    assert_eq!(c.level(), 1.0);
    assert_eq!(c.envelope(), t.events.envelope);
}

#[test]
fn aim_lands_near_the_aim_point() {
    let t = task("Landing-v0");
    let e = &t.events.envelope;
    let (vehicle, nom) = vehicle_and_nominal();
    let fall = FallModel::new(&vehicle, &nom, true).unwrap();
    let key = key_from_seed(7);
    let lerp = |r: [f64; 2], u: f64| r[0] + (r[1] - r[0]) * u;
    let worst = (0..200u32)
        .into_par_iter()
        .map(|i| {
            let u = uniforms4(key, counter(i, 0, 0, 9, 0)).map(f64::from);
            let v = uniforms4(key, counter(i, 0, 0, 9, 1)).map(f64::from);
            let alt = lerp(e.alt_m, u[0]);
            let descent = lerp(e.descent_mps, u[1]);
            let prop = lerp(e.prop_kg, u[2]);
            let dist = 550.0 * u[3];
            let az = std::f64::consts::TAU * v[0];
            let dir = [az.sin(), az.cos()];
            let r = fall.reach(alt, descent, prop);
            assert!(r.t_fall_s > 0.0 && r.reach_s > 0.0 && r.reach_s <= r.t_fall_s);
            let s = dist / r.reach_s;
            let imp = fall.impact_en(alt, [s * dir[0], s * dir[1], -descent], prop);
            let err = (imp[0] - dist * dir[0]).hypot(imp[1] - dist * dir[1]);
            assert!(
                err <= 2.0,
                "aim error {err} m at alt {alt}, descent {descent}, dist {dist}"
            );
            err
        })
        .reduce(|| 0.0, f64::max);
    println!("worst aim error {worst:.4} m");
}

#[test]
fn drag_free_fall_matches_the_closed_form() {
    let (vehicle, nom) = vehicle_and_nominal();
    let fall = FallModel::new(&vehicle, &nom, false).unwrap();
    let mut worst: f64 = 0.0;
    for (alt, descent, prop) in [
        (3000.0, 200.0, 3610.0),
        (4500.0, 275.0, 4720.0),
        (6000.0, 350.0, 5830.0),
        (600.0, 60.0, 4000.0),
    ] {
        let base = mass_props(&vehicle, &nom, prop).cg_x + vehicle.landing_gear.foot_below_nozzle_m;
        assert_eq!(fall.base_height_m(prop), base);
        let dh = alt - base;
        let want = (-descent + (descent * descent + 2.0 * G * dh).sqrt()) / G;
        let r = fall.reach(alt, descent, prop);
        let err = (r.t_fall_s - want).abs();
        worst = worst.max(err);
        assert!(err <= 1e-3, "t_fall {} vs {want}", r.t_fall_s);
        assert!((r.reach_s - r.t_fall_s).abs() <= 1e-9, "{r:?}");
        // The 3-D fall moves a horizontal speed by speed * t_fall.
        let imp = fall.impact_en(alt, [3.0, -4.0, -descent], prop);
        assert!((imp[0] - 3.0 * want).abs() <= 1e-2, "{imp:?}");
        assert!((imp[1] + 4.0 * want).abs() <= 1e-2, "{imp:?}");
    }
    println!("worst drag-free t_fall error {worst:.3e} s");
}
