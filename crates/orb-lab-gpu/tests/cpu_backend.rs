//! rayon CPU batch backend (Task 9): batch API, masked resets, Philox
//! sampling of the initial conditions and observations.

mod common;

use common::booster;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::backend::BatchBackend;
use orb_lab_gpu::cpu::backend::CpuBackend;
use orb_lab_gpu::cpu::contact::foot_altitudes;
use orb_lab_gpu::cpu::dynamics::{CpuEnv, apply_actions, body_state, substep};
use orb_lab_gpu::cpu::reset::sample_init;
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::layout::{
    ACT_DIM, FLAG_NONFINITE, OBS_ALT, OBS_CONTACT_COUNT, OBS_DIM, OBS_FLAGS, OBS_FOOT_ALT,
    OBS_GEAR_POS, OBS_GIMBAL, OBS_INVALID, OBS_LEG_LOAD, OBS_OMEGA, OBS_POS, OBS_PROP, OBS_Q,
    OBS_SPEC_FORCE, OBS_T, OBS_THROTTLE, OBS_TILT, OBS_VEL, PURPOSE_OBS,
};
use orb_lab_gpu::rng::{counter, key_from_seed, normals4};
use orb_lab_gpu::{
    BatchConfig, BatchError, BatchState, EnvInit, EnvParams, InitialCondition, NoiseSigmas,
};
use sim_models::env::earth::RE;

const ON_08: [f32; 5] = [1.0, 0.8, 0.0, 0.0, 0.0];
/// The commanded 0.8 throttle as the f64 the actuator receives.
const L08: f64 = 0.8f32 as f64;

fn backend(cfg: &BatchConfig, n: u32) -> CpuBackend {
    CpuBackend::new(cfg, n).expect("cpu backend")
}

fn state(b: &mut CpuBackend) -> BatchState {
    b.read_state().expect("read_state")
}

/// The same action row for every env.
fn rows(n: u32, a: [f32; 5]) -> Vec<f32> {
    (0..n).flat_map(|_| a).collect()
}

/// A per-env burn with a small gimbal wobble that depends on the env and `t`.
fn varied_actions(n: u32, t: f64) -> Vec<f32> {
    (0..n)
        .flat_map(|i| {
            let w = std::f64::consts::TAU * 0.5 * t + f64::from(i);
            let on = if t >= 0.1 { 1.0 } else { 0.0 };
            [
                on,
                0.6 + 0.01 * (i % 20) as f32,
                (0.02 * w.sin()) as f32,
                (0.01 * w.cos()) as f32,
                0.0,
            ]
        })
        .collect()
}

fn seeds(cfg: &BatchConfig, n: u32) -> Vec<u64> {
    (0..n)
        .map(|i| cfg.seed.wrapping_add(u64::from(i)))
        .collect()
}

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

/// Angle between body x and `up`, rad.
fn tilt_from(q: [f64; 4], up: &Vector3<f64>) -> f64 {
    let bx = quat(q) * Vector3::x();
    bx.cross(up).norm().atan2(bx.dot(up))
}

#[test]
fn new_initialises_every_env() {
    let cfg = booster();
    let mut b = backend(&cfg, 64);
    assert_eq!(b.name(), "cpu");
    assert_eq!(b.n_envs(), 64);
    let s = state(&mut b);
    assert_eq!(s.envs.len(), 64);
    for (i, e) in s.envs.iter().enumerate() {
        assert_eq!(e.episode_id, 1, "env {i}");
        assert_eq!(e.tick, 0, "env {i}");
        assert_eq!(e.flags, 0, "env {i}");
    }
    assert_eq!(b.read_obs().unwrap().len(), 64 * OBS_DIM as usize);
    assert_eq!(
        CpuBackend::new(&cfg, 0).err(),
        Some(BatchError::EnvCount {
            n: 0,
            max: orb_lab_gpu::layout::MAX_ENVS
        })
    );
}

#[test]
fn sampled_init_within_envelope() {
    const N: u32 = 4096;
    let cfg = booster();
    let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
    let mut b = backend(&cfg, N);
    let s = state(&mut b);
    let (mut alt_min, mut alt_max) = (f64::MAX, f64::MIN);
    let w_max = 0.5f64.to_radians();
    for i in 0..N {
        let key = key_from_seed(cfg.seed.wrapping_add(u64::from(i)));
        let (ic, params) = sample_init(&cfg, key, i, 1);
        assert_eq!(params, cfg.nominal, "env {i}: no randomization configured");
        assert!((3000.0..=6000.0).contains(&ic.alt_m), "env {i}: {ic:?}");
        alt_min = alt_min.min(ic.alt_m);
        alt_max = alt_max.max(ic.alt_m);
        assert!(
            (-350.0..=-200.0).contains(&ic.vel_enu_mps[2]),
            "env {i}: {ic:?}"
        );
        assert_eq!(&ic.vel_enu_mps[..2], &[0.0, 0.0], "env {i}: h_max = 0");
        assert!(
            Vector3::new(ic.offset_en_m[0], ic.offset_en_m[1], 0.0).norm() <= 500.0,
            "env {i}: {ic:?}"
        );
        assert!((0.0..=10.0).contains(&ic.tilt_deg), "env {i}: {ic:?}");
        assert!((0.0..360.0).contains(&ic.tilt_azimuth_deg), "env {i}");
        assert_eq!(ic.omega_b[0], 0.0, "env {i}");
        assert!(ic.omega_b[1].abs() <= w_max, "env {i}: {ic:?}");
        assert!(ic.omega_b[2].abs() <= w_max, "env {i}: {ic:?}");
        assert!((3610.0..=5830.0).contains(&ic.prop_mass_kg), "env {i}");
        assert_eq!(ic.gear_pos, cfg.envelope.gear_pos, "env {i}");

        // The backend state is the kinematics of the same draw.
        let e = &s.envs[i as usize];
        let k = pad.initial_state(&ic);
        assert_eq!(e.pos_enu, <[f64; 3]>::from(k.pos), "env {i}");
        assert_eq!(e.vel_enu, <[f64; 3]>::from(k.vel), "env {i}");
        let p = Vector3::from(e.pos_enu);
        let alt = pad.alt_sphere(&p);
        assert!((3000.0 - 1e-6..=6000.0 + 1e-6).contains(&alt), "env {i}");
        assert!((-350.0..=-200.0).contains(&e.vel_enu[2]), "env {i}");
        // The position is on the ray through the offset point: its ground
        // offset is `|p_h|·RE/(RE + p_u)`.
        let ground = Vector3::new(p.x, p.y, 0.0).norm() * RE / (RE + p.z);
        assert!(ground <= 500.0 + 1e-6, "env {i}: ground offset {ground}");
        let tilt = tilt_from(e.q_eb, &Vector3::z());
        assert!(tilt <= 10f64.to_radians() + 1e-9, "env {i}: tilt {tilt}");
        assert!(e.omega_b[1].abs() <= w_max && e.omega_b[2].abs() <= w_max);
        assert!((3610.0..=5830.0).contains(&e.prop_mass), "env {i}");
    }
    println!("alt spread: [{alt_min:.1}, {alt_max:.1}]");
    assert!(alt_min < 3100.0, "min alt {alt_min}");
    assert!(alt_max > 5900.0, "max alt {alt_max}");
    sampled_params_follow_randomization();
}

/// With randomization on, every sampled parameter stays within its band and
/// everything outside the Task 9 table stays nominal.
fn sampled_params_follow_randomization() {
    let mut cfg = booster();
    cfg.randomization.dry_mass_frac = 0.1;
    cfg.randomization.thrust_frac = 0.1;
    cfg.randomization.isp_frac = 0.1;
    cfg.randomization.aero_frac = 0.1;
    cfg.randomization.wind_max_mps = 10.0;
    cfg.randomization.throttle_tau_frac = 0.1;
    cfg.randomization.cmd_delay_max_s = 0.005;
    cfg.envelope.horiz_speed_max_mps = 20.0;
    let nom = cfg.nominal.clone();
    let within = |v: f64, n: f64, f: f64| (v - n).abs() <= n.abs() * f * (1.0 + 1e-12);
    for i in 0..1024 {
        let (ic, p) = sample_init(&cfg, key_from_seed(77 + u64::from(i)), i, 3);
        assert!(within(p.dry_mass_kg, nom.dry_mass_kg, 0.1));
        assert!(within(p.thrust_vac_n, nom.thrust_vac_n, 0.1));
        assert!(within(p.isp_vac_s, nom.isp_vac_s, 0.1));
        assert!(within(p.ca_scale, 1.0, 0.1));
        assert_eq!(p.ca_scale, p.cn_scale);
        assert!(within(p.throttle_tau_s, nom.throttle_tau_s, 0.1));
        assert!((0.0..=0.005).contains(&p.cmd_delay_s));
        assert_eq!(p.wind_enu_mps[2], 0.0);
        assert!(Vector3::from(p.wind_enu_mps).norm() <= 10.0 + 1e-9);
        assert!(Vector3::new(ic.vel_enu_mps[0], ic.vel_enu_mps[1], 0.0).norm() <= 20.0 + 1e-9);
        // Everything not in the table stays nominal.
        assert_eq!(p.dry_cg_x_m, nom.dry_cg_x_m);
        assert_eq!(p.inertia_scale, nom.inertia_scale);
        assert_eq!(p.ignition_delay_s, nom.ignition_delay_s);
        assert_eq!(p.gimbal_tau_s, nom.gimbal_tau_s);
        assert_eq!(p.thrust_loss_factor, nom.thrust_loss_factor);
        assert_eq!(p.thrust_loss_onset_s, nom.thrust_loss_onset_s);
        assert_eq!(p.noise, nom.noise);
        p.validate().expect("sampled params valid");
        ic.validate().expect("sampled ic valid");
    }
}

#[test]
fn same_seed_same_state() {
    let cfg = booster();
    let mut a = backend(&cfg, 32);
    let mut b = backend(&cfg, 32);
    assert_eq!(state(&mut a), state(&mut b));
    for k in 0..20 {
        let act = varied_actions(32, f64::from(k) * 0.01);
        a.set_actions(&act).unwrap();
        b.set_actions(&act).unwrap();
        a.step(10).unwrap();
        b.step(10).unwrap();
    }
    assert_eq!(state(&mut a), state(&mut b));
    assert_eq!(a.read_obs().unwrap(), b.read_obs().unwrap());
}

#[test]
fn different_seed_differs() {
    let cfg = booster();
    let mut other = cfg.clone();
    other.seed = cfg.seed.wrapping_add(1_000_003);
    let sa = state(&mut backend(&cfg, 8));
    let sb = state(&mut backend(&other, 8));
    assert_ne!(sa, sb);
    for (a, b) in sa.envs.iter().zip(&sb.envs) {
        assert_ne!(a.pos_enu, b.pos_enu);
    }
}

#[test]
fn reset_mask_touches_only_masked() {
    let cfg = booster();
    let mut a = backend(&cfg, 4);
    let mut b = backend(&cfg, 4);
    let initial = state(&mut b);
    for k in 0..50 {
        let act = varied_actions(4, f64::from(k) * 0.01);
        a.set_actions(&act).unwrap();
        b.set_actions(&act).unwrap();
        a.step(10).unwrap();
        b.step(10).unwrap();
    }
    b.reset(&[0, 1, 0, 1], &seeds(&cfg, 4)).unwrap();
    let (sa, sb) = (state(&mut a), state(&mut b));
    let (oa, ob) = (a.read_obs().unwrap(), b.read_obs().unwrap());
    let d = OBS_DIM as usize;
    for i in [0, 2] {
        assert_eq!(sb.envs[i], sa.envs[i], "unmasked env {i}");
        assert_eq!(ob[i * d..(i + 1) * d], oa[i * d..(i + 1) * d], "obs {i}");
    }
    for i in [1, 3] {
        let e = &sb.envs[i];
        assert_eq!((e.tick, e.episode_id, e.flags), (0, 2, 0), "env {i}");
        assert_eq!(e.invalid_cmd_count, 0);
        assert_ne!(e.pos_enu, initial.envs[i].pos_enu, "episode 2 draws anew");
        assert_ne!(e.q_eb, initial.envs[i].q_eb, "episode 2 draws anew");
        assert_eq!(ob[i * d + OBS_T as usize], 0.0);
    }
    // Unmasked envs keep evolving exactly as in the twin.
    for k in 50..60 {
        let act = varied_actions(4, f64::from(k) * 0.01);
        a.set_actions(&act).unwrap();
        b.set_actions(&act).unwrap();
        a.step(10).unwrap();
        b.step(10).unwrap();
    }
    let (sa, sb) = (state(&mut a), state(&mut b));
    assert_eq!(sb.envs[0], sa.envs[0]);
    assert_eq!(sb.envs[2], sa.envs[2]);
}

fn explicit_ic() -> InitialCondition {
    InitialCondition {
        alt_m: 2500.0,
        offset_en_m: [30.0, -40.0],
        vel_enu_mps: [1.0, 2.0, -100.0],
        tilt_deg: 3.0,
        tilt_azimuth_deg: 45.0,
        omega_b: [0.01, 0.02, -0.03],
        prop_mass_kg: 4000.0,
        gear_pos: 0.0,
    }
}

#[test]
fn reset_explicit_uses_given_init() {
    let cfg = booster();
    let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
    let mut b = backend(&cfg, 2);
    let before = state(&mut b);
    let ic = explicit_ic();
    let init = EnvInit {
        ic: ic.clone(),
        params: cfg.nominal.clone(),
        seed: 99,
    };
    b.reset_explicit(&[0, 1], &[init.clone(), init]).unwrap();
    let s = state(&mut b);
    assert_eq!(s.envs[0], before.envs[0], "unmasked env untouched");
    let e = &s.envs[1];
    let k = pad.initial_state(&ic);
    let q = k.q_eb.into_inner();
    assert_eq!(e.pos_enu, <[f64; 3]>::from(k.pos));
    assert_eq!(e.vel_enu, <[f64; 3]>::from(k.vel));
    assert_eq!(e.q_eb, [q.w, q.i, q.j, q.k]);
    assert_eq!(e.omega_b, <[f64; 3]>::from(k.omega_b));
    assert_eq!(e.prop_mass, k.prop_mass);
    assert_eq!((e.tick, e.episode_id), (0, 2));
}

/// Ignition delay 0 and throttle time constant 0 for every env.
fn instant_engine() -> BatchConfig {
    let mut cfg = booster();
    cfg.nominal.ignition_delay_s = 0.0;
    cfg.nominal.throttle_tau_s = 0.0;
    cfg
}

fn levels(b: &mut CpuBackend) -> Vec<f64> {
    state(b).envs.iter().map(|e| e.throttle_level).collect()
}

#[test]
fn write_params_masked() {
    let cfg = instant_engine();
    let mut b = backend(&cfg, 2);
    let mut delayed = cfg.nominal.clone();
    delayed.cmd_delay_s = 0.005;
    b.write_params(&[0, 1], &[cfg.nominal.clone(), delayed])
        .unwrap();
    b.set_actions(&rows(2, ON_08)).unwrap();
    b.step(5).unwrap();
    assert_eq!(levels(&mut b), vec![L08, 0.0]);
    b.step(1).unwrap();
    assert_eq!(levels(&mut b), vec![L08, 0.4]);
    write_params_updates_actuators_at_once();
}

/// `write_params` rewrites the actuator constants at once, and invalid
/// params or inits are rejected.
fn write_params_updates_actuators_at_once() {
    let cfg = booster();
    let mut b = backend(&cfg, 2);
    let mut p = cfg.nominal.clone();
    p.ignition_delay_s = 0.0;
    p.throttle_tau_s = 0.0;
    b.write_params(&[1, 0], &[p.clone(), p]).unwrap();
    b.set_actions(&rows(2, ON_08)).unwrap();
    b.step(2).unwrap();
    // Env 0: lit on tick 1 at 0.4, jumped to 0.8 on tick 2. Env 1 still
    // waits for the nominal 0.2 s ignition delay.
    assert_eq!(levels(&mut b), vec![L08, 0.0]);
    let bad = EnvInit {
        ic: explicit_ic(),
        params: EnvParams {
            inertia_scale: 0.1,
            ..cfg.nominal.clone()
        },
        seed: 0,
    };
    assert!(matches!(
        b.write_params(&[1, 0], &[bad.params.clone(), cfg.nominal.clone()]),
        Err(BatchError::InvalidConfig(_))
    ));
    assert!(matches!(
        b.reset_explicit(&[1, 0], &[bad.clone(), bad]),
        Err(BatchError::InvalidConfig(_))
    ));
}

#[test]
fn reset_env_holds_safe_command_until_new_actions() {
    let cfg = booster();
    let mut b = backend(&cfg, 2);
    b.set_actions(&rows(2, ON_08)).unwrap();
    b.step(300).unwrap();
    assert!(levels(&mut b).iter().all(|&l| l > 0.0), "both lit");
    b.reset(&[1, 0], &seeds(&cfg, 2)).unwrap();
    b.step(300).unwrap();
    let l = levels(&mut b);
    assert_eq!(l[0], 0.0, "reset env flies SAFE");
    assert!(l[1] > 0.0, "unmasked env still lit");
}

#[test]
fn nan_actions_are_sanitized() {
    let cfg = booster();
    let mut b = backend(&cfg, 4);
    b.set_actions(&[f32::NAN; 20]).unwrap();
    b.step(10).unwrap();
    for (i, e) in state(&mut b).envs.iter().enumerate() {
        assert_eq!(e.invalid_cmd_count, 5, "env {i}");
        assert_eq!(e.throttle_level, 0.0, "env {i}");
        assert_eq!(e.flags & FLAG_NONFINITE, 0, "env {i}");
        assert!(e.pos_enu.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn actions_apply_once_per_set_actions() {
    let cfg = instant_engine();
    let mut p = cfg.nominal.clone();
    p.cmd_delay_s = 0.015;
    let all = [p.clone(), p.clone(), p.clone(), p.clone()];

    // NaN actions are counted once per set_actions, not once per step.
    let mut b = backend(&cfg, 4);
    b.write_params(&[1; 4], &all).unwrap();
    b.set_actions(&[f32::NAN; 20]).unwrap();
    b.step(10).unwrap();
    b.step(10).unwrap();
    for e in &state(&mut b).envs {
        assert_eq!(e.invalid_cmd_count, 5);
    }

    // Valid actions: the 15-tick delay is not restarted by a later step, so
    // the engine lights on tick 16.
    let mut b = backend(&cfg, 4);
    b.write_params(&[1; 4], &all).unwrap();
    b.set_actions(&rows(4, ON_08)).unwrap();
    b.step(10).unwrap();
    b.step(5).unwrap();
    assert_eq!(levels(&mut b), vec![0.0; 4]);
    b.step(1).unwrap();
    assert_eq!(levels(&mut b), vec![0.4; 4], "lit on tick 16");

    // step(10) twice equals one apply_actions followed by 20 ticks.
    let mut b = backend(&cfg, 4);
    b.write_params(&[1; 4], &all).unwrap();
    b.set_actions(&rows(4, ON_08)).unwrap();
    b.step(10).unwrap();
    b.step(10).unwrap();
    let s = state(&mut b);
    let m = b.model();
    for i in 0..4u32 {
        let key_seed = cfg.seed.wrapping_add(u64::from(i));
        let (ic, _) = sample_init(&cfg, key_from_seed(key_seed), i, 1);
        let init = EnvInit {
            ic,
            params: p.clone(),
            seed: key_seed,
        };
        let mut env = CpuEnv::from_init(m, &init, 1);
        apply_actions(m, &mut env, &ON_08);
        for _ in 0..20 {
            substep(m, &mut env);
        }
        assert_eq!(s.envs[i as usize], env.to_state(), "env {i}");
        assert_eq!(env.throttle.level(), L08);
    }
}

#[test]
fn length_mismatch_errors() {
    let cfg = booster();
    let mut b = backend(&cfg, 4);
    let lm = |what, expected, got| BatchError::LengthMismatch {
        what,
        expected,
        got,
    };
    assert_eq!(b.set_actions(&[0.0; 7]), Err(lm("actions", 20, 7)));
    assert_eq!(b.reset(&[1; 3], &[0; 4]), Err(lm("mask", 4, 3)));
    assert_eq!(b.reset(&[1; 4], &[0; 5]), Err(lm("seeds", 4, 5)));
    let init = EnvInit {
        ic: explicit_ic(),
        params: cfg.nominal.clone(),
        seed: 0,
    };
    assert_eq!(
        b.reset_explicit(&[1; 4], &[init.clone(), init]),
        Err(lm("inits", 4, 2))
    );
    assert_eq!(
        b.write_params(&[1; 5], std::slice::from_ref(&cfg.nominal)),
        Err(lm("mask", 4, 5))
    );
    assert_eq!(
        b.write_params(&[1; 4], std::slice::from_ref(&cfg.nominal)),
        Err(lm("params", 4, 1))
    );
    // Nothing changed.
    for e in &state(&mut b).envs {
        assert_eq!((e.tick, e.episode_id), (0, 1));
    }
    assert!(b.step(0).is_ok());
    assert!(b.sync().is_ok());
}

fn thread_run(cfg: &BatchConfig) -> (BatchState, Vec<f32>) {
    const N: u32 = 64;
    let mut b = backend(cfg, N);
    for k in 0..30 {
        b.set_actions(&varied_actions(N, f64::from(k) * 0.01))
            .unwrap();
        b.step(10).unwrap();
    }
    let mask: Vec<u32> = (0..N).map(|i| u32::from(i % 3 == 0)).collect();
    b.reset(&mask, &seeds(cfg, N)).unwrap();
    for k in 30..40 {
        b.set_actions(&varied_actions(N, f64::from(k) * 0.01))
            .unwrap();
        b.step(10).unwrap();
    }
    (b.read_state().unwrap(), b.read_obs().unwrap())
}

#[test]
fn thread_count_does_not_change_results() {
    let mut cfg = booster();
    cfg.randomization.thrust_frac = 0.05;
    cfg.randomization.wind_max_mps = 5.0;
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool")
    };
    let (s1, o1) = pool(1).install(|| thread_run(&cfg));
    let (s4, o4) = pool(4).install(|| thread_run(&cfg));
    assert_eq!(s1, s4);
    let bits = |o: &[f32]| o.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&o1), bits(&o4));
}

fn as_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

fn check_obs_noise_free(b: &CpuBackend, s: &BatchState, obs: &[f32]) {
    let m = b.model();
    let d = OBS_DIM as usize;
    for (i, (e, env)) in s.envs.iter().zip(b.envs()).enumerate() {
        let o = &obs[i * d..(i + 1) * d];
        let f = |k: u32, n: usize| o[k as usize..k as usize + n].to_vec();
        assert_eq!(f(OBS_POS, 3), as_f32(&e.pos_enu), "env {i} pos");
        assert_eq!(f(OBS_VEL, 3), as_f32(&e.vel_enu), "env {i} vel");
        assert_eq!(f(OBS_Q, 4), as_f32(&e.q_eb), "env {i} q");
        assert_eq!(f(OBS_OMEGA, 3), as_f32(&e.omega_b), "env {i} omega");
        assert_eq!(f(OBS_SPEC_FORCE, 3), as_f32(&e.spec_force_b), "env {i}");
        assert_eq!(o[OBS_PROP as usize], e.prop_mass as f32);
        assert_eq!(o[OBS_THROTTLE as usize], e.throttle_level as f32);
        assert_eq!(f(OBS_GIMBAL, 2), as_f32(&e.gimbal));
        assert_eq!(o[OBS_GEAR_POS as usize], e.gear_pos as f32);
        assert_eq!(f(OBS_LEG_LOAD, 4), as_f32(&e.leg_load_n));
        assert_eq!(o[OBS_CONTACT_COUNT as usize], e.contact_count as f32);
        assert_eq!(o[OBS_FLAGS as usize], e.flags as f32);
        assert_eq!(o[OBS_INVALID as usize], e.invalid_cmd_count as f32);
        assert_eq!(o[OBS_T as usize], (f64::from(e.tick) / 1000.0) as f32);
        let p = Vector3::from(e.pos_enu);
        assert_eq!(o[OBS_ALT as usize], m.pad.alt_sphere(&p) as f32);
        let tilt = tilt_from(e.q_eb, &m.pad.local_up(&p));
        assert_eq!(o[OBS_TILT as usize], tilt as f32, "env {i} tilt");
        let feet = foot_altitudes(&m.contact, &body_state(m, env), e.gear_pos);
        let lowest = feet.iter().copied().fold(f64::MAX, f64::min);
        assert_eq!(o[OBS_FOOT_ALT as usize], lowest as f32, "env {i} foot alt");
    }
}

#[test]
fn obs_layout_noise_free() {
    let mut cfg = booster();
    cfg.nominal.noise = NoiseSigmas::ZERO;
    let mut b = backend(&cfg, 8);
    let s = state(&mut b);
    let o = b.read_obs().unwrap();
    check_obs_noise_free(&b, &s, &o);
    // Gear deploying, engine burning: every field is non-trivial.
    for k in 0..30 {
        let mut a = varied_actions(8, 0.2 + f64::from(k) * 0.01);
        for row in a.chunks_mut(ACT_DIM as usize) {
            row[4] = 1.0;
        }
        b.set_actions(&a).unwrap();
        b.step(10).unwrap();
    }
    let s = state(&mut b);
    let o = b.read_obs().unwrap();
    assert!(s.envs.iter().all(|e| e.gear_pos > 0.0 && e.tick == 300));
    check_obs_noise_free(&b, &s, &o);
}

#[test]
fn obs_noise_statistics() {
    const N: u32 = 4096;
    let mut cfg = booster();
    cfg.nominal.noise = NoiseSigmas {
        pos_m: 2.0,
        ..NoiseSigmas::ZERO
    };
    let mut b = backend(&cfg, N);
    let s = state(&mut b);
    let o = b.read_obs().unwrap();
    let d = OBS_DIM as usize;
    let err: Vec<f64> = s
        .envs
        .iter()
        .enumerate()
        .map(|(i, e)| f64::from(o[i * d + OBS_POS as usize]) - e.pos_enu[0])
        .collect();
    let mean = err.iter().sum::<f64>() / f64::from(N);
    let var = err.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(N - 1);
    let sd = var.sqrt();
    println!("pos_e noise: mean {mean:.4} sd {sd:.4}");
    assert!((1.9..=2.1).contains(&sd), "sd {sd}");
    // Channels with zero sigma are exact.
    for (i, e) in s.envs.iter().enumerate() {
        assert_eq!(o[i * d + OBS_VEL as usize], e.vel_enu[0] as f32);
    }
}

/// Every channel with its own non-zero sigma: each residual (obs minus
/// truth) is `sigma·n[k]` of its own normal `k`, as `cpu::obs` draws them.
#[test]
fn obs_noise_channels_match_their_sigmas() {
    const N: u32 = 16;
    let mut cfg = booster();
    cfg.nominal.noise = NoiseSigmas {
        pos_m: 2.0,
        vel_mps: 0.3,
        att_rad: 0.01,
        gyro_rps: 0.002,
        accel_mps2: 0.05,
        alt_m: 0.7,
    };
    let sg = cfg.nominal.noise.clone();
    let mut b = backend(&cfg, N);
    b.set_actions(&varied_actions(N, 0.5)).unwrap();
    b.step(30).unwrap();
    let s = state(&mut b);
    let o = b.read_obs().unwrap();
    let m = b.model();
    let d = OBS_DIM as usize;
    // |got - want| within the f32 rounding of `want`.
    let close = |what: &str, i: usize, got: f32, want: f64| {
        let tol = want.abs() * 1.2e-7 + 1e-30;
        let err = (f64::from(got) - want).abs();
        assert!(
            err <= tol,
            "env {i} {what}: obs {got} want {want} (|d| {err:.3e})"
        );
    };
    for (i, (e, env)) in s.envs.iter().zip(b.envs()).enumerate() {
        assert_eq!(e.tick, 30);
        let key = key_from_seed(cfg.seed.wrapping_add(i as u64));
        let mut n = [0.0f64; 16];
        for blk in 0..4u32 {
            let c = counter(i as u32, e.episode_id, e.tick, PURPOSE_OBS, blk);
            let v = normals4(key, c);
            n[4 * blk as usize..4 * blk as usize + 4].copy_from_slice(&v);
        }
        let row = &o[i * d..(i + 1) * d];
        let vec3 = |what: &str, at: u32, truth: [f64; 3], sigma: f64, k: usize| {
            for c in 0..3 {
                close(what, i, row[at as usize + c], truth[c] + sigma * n[k + c]);
            }
        };
        vec3("pos", OBS_POS, e.pos_enu, sg.pos_m, 0);
        vec3("vel", OBS_VEL, e.vel_enu, sg.vel_mps, 3);
        vec3("gyro", OBS_OMEGA, e.omega_b, sg.gyro_rps, 9);
        vec3("accel", OBS_SPEC_FORCE, e.spec_force_b, sg.accel_mps2, 12);
        let h = 0.5 * sg.att_rad;
        let q = UnitQuaternion::new_normalize(
            quat(e.q_eb).into_inner() * Quaternion::new(1.0, h * n[6], h * n[7], h * n[8]),
        )
        .into_inner();
        for (c, want) in [q.w, q.i, q.j, q.k].into_iter().enumerate() {
            close("att", i, row[OBS_Q as usize + c], want);
        }
        let feet = foot_altitudes(&m.contact, &body_state(m, env), e.gear_pos);
        let lowest = feet.iter().copied().fold(f64::MAX, f64::min);
        close(
            "foot alt",
            i,
            row[OBS_FOOT_ALT as usize],
            lowest + sg.alt_m * n[15],
        );
    }
}
