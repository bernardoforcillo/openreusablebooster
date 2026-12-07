//! `BatchSim` facade (Task 11): backend selection, the CPU fallback of
//! `Backend::Auto` and agreement of the two backends behind one API.

mod common;

use common::open_loop_action;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::layout::{ACT_DIM, MAX_ENVS, OBS_DIM, OBS_T, SIG_DIM, SIG_T};
use orb_lab_gpu::{Backend, BatchError, BatchSim, EnvState};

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
