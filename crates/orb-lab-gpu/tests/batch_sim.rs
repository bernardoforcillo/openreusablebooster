//! `BatchSim` facade (Task 11): backend selection, the CPU fallback of
//! `Backend::Auto` and agreement of the two backends behind one API.

mod common;

use common::open_loop_action;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::loss_onset_tick;
use orb_lab_gpu::layout::{ACT_DIM, MAX_ENVS, OBS_DIM, OBS_T, SIG_DIM, SIG_T};
use orb_lab_gpu::{
    Backend, BatchConfig, BatchError, BatchSim, EnvInit, EnvParams, EnvState, InitialCondition,
    NoiseSigmas,
};

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

/// Worst GPU-vs-CPU errors of the flight rollout (Task 10 tolerances).
#[derive(Debug, Default)]
struct Worst {
    pos: f64,
    vel: f64,
    att: f64,
    omega: f64,
    prop: f64,
    thr: f64,
    gimbal: f64,
}

impl Worst {
    fn add(&mut self, g: &EnvState, c: &EnvState) {
        self.pos = self.pos.max((v3(g.pos_enu) - v3(c.pos_enu)).norm());
        self.vel = self.vel.max((v3(g.vel_enu) - v3(c.vel_enu)).norm());
        self.att = self.att.max(quat(g.q_eb).angle_to(&quat(c.q_eb)));
        self.omega = self.omega.max((v3(g.omega_b) - v3(c.omega_b)).norm());
        self.prop = self.prop.max((g.prop_mass - c.prop_mass).abs());
        self.thr = self.thr.max((g.throttle_level - c.throttle_level).abs());
        for k in 0..2 {
            self.gimbal = self.gimbal.max((g.gimbal[k] - c.gimbal[k]).abs());
        }
    }
}

#[test]
fn batch_sim_backends_agree() {
    // Only probes for an adapter; `BatchSim` opens its own context.
    if common::gpu().is_none() {
        return;
    }
    let cfg = common::booster();
    let n = 1024u32;
    let mut g = BatchSim::new(&cfg, n, Backend::Gpu).expect("gpu batch");
    let mut c = BatchSim::new(&cfg, n, Backend::Cpu).expect("cpu batch");
    assert_eq!((g.backend_name(), c.backend_name()), ("gpu", "cpu"));
    assert_eq!((g.n_envs(), c.n_envs()), (n, n));
    let mut w = Worst::default();
    let mut flags_ok = true;
    for k in 0..200u32 {
        let row = open_loop_action(f64::from(k) * 0.01);
        let a: Vec<f32> = (0..n).flat_map(|_| row).collect();
        assert_eq!(a.len(), (n * ACT_DIM) as usize);
        g.set_actions(&a).expect("gpu set_actions");
        c.set_actions(&a).expect("cpu set_actions");
        g.step(10).expect("gpu step");
        c.step(10).expect("cpu step");
        if (k + 1) % 50 == 0 {
            g.sync().expect("gpu sync");
            c.sync().expect("cpu sync");
            let (sg, sc) = (
                g.read_state().expect("gpu state"),
                c.read_state().expect("cpu state"),
            );
            for (a, b) in sg.envs.iter().zip(&sc.envs) {
                assert_eq!((a.tick, a.episode_id), (b.tick, b.episode_id));
                flags_ok &= a.flags == b.flags;
                w.add(a, b);
            }
        }
    }
    let (og, oc) = (
        g.read_obs().expect("gpu obs"),
        c.read_obs().expect("cpu obs"),
    );
    assert_eq!(og.len(), oc.len());
    println!("BatchSim gpu vs cpu over {n} envs, 2 s: {w:?}");
    assert!(flags_ok, "flags differ");
    assert!(w.pos <= 1.0, "pos {}", w.pos);
    assert!(w.vel <= 0.05, "vel {}", w.vel);
    assert!(w.att <= 8.7e-4, "att {}", w.att);
    assert!(w.omega <= 1e-3, "omega {}", w.omega);
    assert!(w.prop <= 1.0, "prop {}", w.prop);
    assert!(w.thr <= 1e-4, "throttle {}", w.thr);
    assert!(w.gimbal <= 1e-5, "gimbal {}", w.gimbal);
}

#[test]
fn batch_sim_names() {
    let cfg = common::booster();
    let c = BatchSim::new(&cfg, 8, Backend::Cpu).expect("cpu batch");
    assert_eq!(c.backend_name(), "cpu");
    let a = BatchSim::new(&cfg, 8, Backend::Auto).expect("auto batch");
    let name = a.backend_name();
    println!("Backend::Auto chose {name}");
    assert!(name == "gpu" || name == "cpu", "{name}");
    if std::env::var("ORB_REQUIRE_GPU").as_deref() == Ok("1") {
        assert_eq!(name, "gpu");
    }
}

#[test]
fn batch_sim_rejects_bad_env_count() {
    let cfg = common::booster();
    assert_eq!(
        BatchSim::new(&cfg, 0, Backend::Cpu).err(),
        Some(BatchError::EnvCount {
            n: 0,
            max: MAX_ENVS
        })
    );
    if common::gpu().is_none() {
        return;
    }
    match BatchSim::new(&cfg, 0, Backend::Gpu).err() {
        Some(BatchError::EnvCount { n: 0, max }) => {
            println!("GPU max_envs {max}");
            assert!((1..=MAX_ENVS).contains(&max), "max {max}");
        }
        other => panic!("expected EnvCount, got {other:?}"),
    }
}

#[test]
fn step_zero_is_a_noop_on_both_backends() {
    let cfg = common::booster();
    let n = 8u32;
    let mut backends = vec![Backend::Cpu];
    if common::gpu().is_some() {
        backends.push(Backend::Gpu);
    }
    for backend in backends {
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        let nan: Vec<f32> = vec![f32::NAN; (n * ACT_DIM) as usize];
        b.set_actions(&nan).expect("set_actions");
        b.sync().expect("sync");
        let (s0, o0) = (b.read_state().expect("state"), b.read_obs().expect("obs"));
        b.step(0).expect("step(0)");
        b.sync().expect("sync");
        let (s1, o1) = (b.read_state().expect("state"), b.read_obs().expect("obs"));
        // Debug prints every f64 exactly (and -0.0 apart from 0.0).
        assert!(
            format!("{s0:?}") == format!("{s1:?}"),
            "{backend:?}: step(0) changed the state"
        );
        let bits = |o: &[f32]| o.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&o0), bits(&o1), "{backend:?}: step(0) changed the obs");
        assert!(
            s1.envs.iter().all(|e| e.invalid_cmd_count == 0),
            "{backend:?}: step(0) applied the actions"
        );
        b.step(1).expect("step(1)");
        let s2 = b.read_state().expect("state");
        assert!(
            s2.envs.iter().all(|e| e.invalid_cmd_count > 0),
            "{backend:?}: the pending actions were lost"
        );
    }
}

fn batch_backends() -> Vec<Backend> {
    let mut b = vec![Backend::Cpu];
    if common::gpu().is_some() {
        b.push(Backend::Gpu);
    }
    b
}

#[test]
fn read_outputs_matches_read_obs() {
    let cfg = common::booster();
    let n = 64u32;
    for backend in batch_backends() {
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        let a: Vec<f32> = (0..n).flat_map(|_| open_loop_action(1.5)).collect();
        b.set_actions(&a).expect("set_actions");
        b.step(40).expect("step");
        let o = b.read_obs().expect("read_obs");
        let mut obs = vec![f32::NAN; (n * OBS_DIM) as usize];
        let mut sig = vec![f32::NAN; (n * SIG_DIM) as usize];
        assert_eq!(sig.len(), n as usize * 24);
        b.read_outputs(&mut obs, &mut sig).expect("read_outputs");
        let bits = |o: &[f32]| o.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&o), bits(&obs), "{backend:?}: obs columns");
        assert!(sig.iter().all(|x| x.is_finite()), "{backend:?}: signals");
        for i in 0..n as usize {
            let t = sig[i * SIG_DIM as usize + SIG_T as usize];
            assert_eq!(t, obs[i * OBS_DIM as usize + OBS_T as usize], "{backend:?}");
        }
    }
}

#[test]
fn read_outputs_rejects_wrong_lengths() {
    let cfg = common::booster();
    let n = 8u32;
    for backend in batch_backends() {
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        let mut obs = vec![0.0; (n * OBS_DIM) as usize];
        let mut sig = vec![0.0; (n * SIG_DIM) as usize - 1];
        assert!(matches!(
            b.read_outputs(&mut obs, &mut sig),
            Err(BatchError::LengthMismatch { what: "sig", .. })
        ));
        let mut obs = vec![0.0; (n * OBS_DIM) as usize + 1];
        let mut sig = vec![0.0; (n * SIG_DIM) as usize];
        assert!(matches!(
            b.read_outputs(&mut obs, &mut sig),
            Err(BatchError::LengthMismatch { what: "obs", .. })
        ));
    }
}

// ---- Indexed resets and row readback (Piano 5b Task 4) ----

const OD: usize = OBS_DIM as usize;
const SD: usize = SIG_DIM as usize;

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The outputs of every env: `(obs, sig)`.
fn outputs(b: &mut BatchSim) -> (Vec<f32>, Vec<f32>) {
    let n = b.n_envs() as usize;
    let mut obs = vec![0.0; n * OD];
    let mut sig = vec![0.0; n * SD];
    b.read_outputs(&mut obs, &mut sig).expect("read_outputs");
    (obs, sig)
}

const INDEXED_IDS: [u32; 4] = [3, 17, 64, 999];
const LOSS_ONSET_S: f64 = 0.0137;

/// An init that moves every field off nominal, with a different value for
/// the `k`-th id. The attitude noise is 0 by default, so it gets an
/// absolute non-zero sigma instead of a multiple of its default.
fn varied_init(cfg: &BatchConfig, k: usize, id: u32) -> EnvInit {
    let nom = &cfg.nominal;
    let x = k as f64;
    let noise = NoiseSigmas::default();
    let s = 1.5 + 0.5 * x;
    EnvInit {
        ic: InitialCondition {
            alt_m: 800.0 + 100.0 * x,
            offset_en_m: [30.0 - 7.0 * x, -20.0 + 11.0 * x],
            vel_enu_mps: [4.0 + x, -3.0 + 0.5 * x, -60.0 - 5.0 * x],
            tilt_deg: 2.0 + x,
            tilt_azimuth_deg: 30.0 + 70.0 * x,
            omega_b: [0.001 * (x + 1.0), 0.004 - 0.001 * x, -0.003 * (x + 1.0)],
            prop_mass_kg: 3000.0 + 250.0 * x,
            gear_pos: [0.0, 0.37, 1.0, 1.0][k],
        },
        params: EnvParams {
            dry_mass_kg: nom.dry_mass_kg * (1.02 + 0.01 * x),
            dry_cg_x_m: nom.dry_cg_x_m + 0.1 + 0.05 * x,
            inertia_scale: 1.1 + 0.05 * x,
            thrust_vac_n: nom.thrust_vac_n * (0.95 + 0.02 * x),
            isp_vac_s: nom.isp_vac_s * (0.98 + 0.01 * x),
            ca_scale: 1.1 + 0.05 * x,
            cn_scale: 0.9 - 0.05 * x,
            wind_enu_mps: [3.0 + x, -2.0 - 0.5 * x, 0.0],
            throttle_tau_s: nom.throttle_tau_s * (1.2 + 0.1 * x),
            ignition_delay_s: nom.ignition_delay_s * (0.5 + 0.1 * x) + 0.002,
            gimbal_tau_s: nom.gimbal_tau_s * (1.3 + 0.1 * x),
            thrust_loss_factor: 0.6,
            thrust_loss_onset_s: LOSS_ONSET_S,
            cmd_delay_s: 0.004,
            noise: NoiseSigmas {
                pos_m: noise.pos_m * s,
                vel_mps: noise.vel_mps * s,
                att_rad: 1e-3 * s,
                gyro_rps: noise.gyro_rps * s,
                accel_mps2: noise.accel_mps2 * s,
                alt_m: noise.alt_m * s,
            },
            gear_lock_fails: id == 3 || id == 64,
        },
        seed: 1000 + 37 * u64::from(id),
    }
}

#[test]
fn reset_indexed_matches_reset_explicit() {
    let cfg = common::booster();
    let n = 1000u32;
    let inits: Vec<EnvInit> = INDEXED_IDS
        .iter()
        .enumerate()
        .map(|(k, &id)| varied_init(&cfg, k, id))
        .collect();
    let mut mask = vec![0u32; n as usize];
    let mut full = vec![inits[0].clone(); n as usize];
    for (k, &id) in INDEXED_IDS.iter().enumerate() {
        mask[id as usize] = 1;
        full[id as usize] = inits[k].clone();
    }
    let act: Vec<f32> = (0..n).flat_map(|_| [1.0, 0.7, 0.0, 0.0, 1.0]).collect();
    for backend in batch_backends() {
        let mut a = BatchSim::new(&cfg, n, backend).expect("batch");
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        a.reset_indexed(&INDEXED_IDS, &inits)
            .expect("reset_indexed");
        b.reset_explicit(&mask, &full).expect("reset_explicit");
        let (oa, sa) = outputs(&mut a);
        let (ob, sb) = outputs(&mut b);
        assert_eq!(bits(&oa), bits(&ob), "{backend:?}: obs after the reset");
        assert_eq!(bits(&sa), bits(&sb), "{backend:?}: sig after the reset");
        for _ in 0..50 {
            a.set_actions(&act).expect("actions");
            b.set_actions(&act).expect("actions");
            a.step(20).expect("step");
            b.step(20).expect("step");
        }
        let (xa, xb) = (
            a.read_state().expect("state"),
            b.read_state().expect("state"),
        );
        // Debug prints every f64 exactly (and -0.0 apart from 0.0).
        assert!(
            format!("{xa:?}") == format!("{xb:?}"),
            "{backend:?}: states differ"
        );
        let (oa, sa) = outputs(&mut a);
        let (ob, sb) = outputs(&mut b);
        assert_eq!(bits(&oa), bits(&ob), "{backend:?}: obs");
        assert_eq!(bits(&sa), bits(&sb), "{backend:?}: sig");
        let onset = loss_onset_tick(LOSS_ONSET_S, cfg.physics_hz);
        assert_eq!(onset, 14);
        for (i, e) in xa.envs.iter().enumerate() {
            match INDEXED_IDS.iter().position(|&id| id as usize == i) {
                Some(k) => {
                    assert_eq!(e.episode_id, 2, "{backend:?}: env {i}");
                    assert_eq!(e.loss_onset_tick, onset, "{backend:?}: env {i}");
                    assert_eq!(
                        e.gear_lock_fails, inits[k].params.gear_lock_fails,
                        "{backend:?}: env {i}"
                    );
                    assert_eq!(e.tick, 1000, "{backend:?}: env {i}");
                }
                None => assert_eq!(e.episode_id, 1, "{backend:?}: env {i}"),
            }
        }
    }
}

#[test]
fn reset_indexed_rejects_bad_ids() {
    let cfg = common::booster();
    let n = 16u32;
    let init = varied_init(&cfg, 0, 3);
    let bad_ids = BatchError::InvalidConfig(
        "reset_indexed: ids must be strictly increasing and < n_envs".into(),
    );
    for backend in batch_backends() {
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        let two = vec![init.clone(); 2];
        assert_eq!(
            b.reset_indexed(&[3, 1], &two),
            Err(bad_ids.clone()),
            "{backend:?}: unsorted"
        );
        assert_eq!(
            b.reset_indexed(&[2, 2], &two),
            Err(bad_ids.clone()),
            "{backend:?}: duplicate"
        );
        assert_eq!(
            b.reset_indexed(&[n], std::slice::from_ref(&init)),
            Err(bad_ids.clone()),
            "{backend:?}: id == N"
        );
        assert!(
            matches!(
                b.reset_indexed(&[1, 2], std::slice::from_ref(&init)),
                Err(BatchError::LengthMismatch { what: "inits", .. })
            ),
            "{backend:?}: length mismatch"
        );
        let mut bad = init.clone();
        bad.params.thrust_vac_n = f64::NAN;
        assert!(
            matches!(
                b.reset_indexed(&[0, 5], &[init.clone(), bad]),
                Err(BatchError::InvalidConfig(_))
            ),
            "{backend:?}: invalid init"
        );
        assert_eq!(b.reset_indexed(&[], &[]), Ok(()), "{backend:?}: empty");
        let s = b.read_state().expect("state");
        assert!(
            s.envs.iter().all(|e| e.episode_id == 1),
            "{backend:?}: a rejected reset changed an env"
        );
    }
}

/// A deterministic pseudo-random permutation of `0..n`, cut to `k` ids.
fn random_ids(n: u32, k: usize, seed: u64) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..n).collect();
    let mut s = seed;
    for i in (1..ids.len()).rev() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((s >> 33) % (i as u64 + 1)) as usize;
        ids.swap(i, j);
    }
    ids.truncate(k);
    ids
}

#[test]
fn read_rows_matches_read_outputs() {
    let cfg = common::booster();
    let n = 1000u32;
    for backend in batch_backends() {
        let mut b = BatchSim::new(&cfg, n, backend).expect("batch");
        let a: Vec<f32> = (0..n).flat_map(|_| open_loop_action(1.5)).collect();
        b.set_actions(&a).expect("set_actions");
        b.step(40).expect("step");
        let (obs, sig) = outputs(&mut b);
        for (k, seed) in [(1usize, 11u64), (100, 12), (1000, 13)] {
            let ids = random_ids(n, k, seed);
            let mut ro = vec![f32::NAN; k * OD];
            let mut rs = vec![f32::NAN; k * SD];
            b.read_rows(&ids, &mut ro, &mut rs).expect("read_rows");
            for (r, &id) in ids.iter().enumerate() {
                let i = id as usize;
                assert_eq!(
                    bits(&ro[r * OD..(r + 1) * OD]),
                    bits(&obs[i * OD..(i + 1) * OD]),
                    "{backend:?}: obs row of env {id} ({k} ids)"
                );
                assert_eq!(
                    bits(&rs[r * SD..(r + 1) * SD]),
                    bits(&sig[i * SD..(i + 1) * SD]),
                    "{backend:?}: sig row of env {id} ({k} ids)"
                );
            }
        }
        let mut ro = vec![0.0; 2 * OD];
        let mut rs = vec![0.0; 2 * SD];
        assert!(matches!(
            b.read_rows(&[1], &mut ro, &mut rs[..SD]),
            Err(BatchError::LengthMismatch { what: "obs", .. })
        ));
        assert!(matches!(
            b.read_rows(&[1, 2], &mut ro, &mut rs[..SD]),
            Err(BatchError::LengthMismatch { what: "sig", .. })
        ));
        assert!(matches!(
            b.read_rows(&[1, n], &mut ro, &mut rs),
            Err(BatchError::InvalidConfig(_))
        ));
        assert_eq!(b.read_rows(&[], &mut [], &mut []), Ok(()));
    }
}
