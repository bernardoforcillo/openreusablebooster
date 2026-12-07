//! `VecEnv` (Task 8): buffers, same-step auto-reset, final observations,
//! resets, end reasons on both backends, determinism and rollout statistics.

mod common;

use common::{backends, bits, fixed_hard_task, fixed_task, gpu_available, stand_alt, tile};
use orb_lab::config::{ObsTerm, TaskConfig};
use orb_lab::events::{EventManager, EventSetup};
use orb_lab::{
    Backend, EndReason, EpisodeRecord, EpisodeStats, Fault, LabError, Policy, RandomPolicy,
    StepBuffers, VecEnv, rollout,
};
use orb_lab_gpu::cpu::contact::lowest_point_alt;
use orb_lab_gpu::cpu::dynamics::{CpuEnv, CpuModel, body_state};
use orb_lab_gpu::layout::{
    ACT_DIM, OBS_DIM, SIG_DIM, SIG_END_REASON, SIG_END_T, SIG_MDOT, SIG_POS, SIG_VEL,
};
use orb_lab_gpu::{BatchSim, EnvInit};

const SEED: u64 = 7;
const SD: usize = SIG_DIM as usize;
/// Engine off, gimbal centred, gear up.
const SAFE: [f32; 4] = [-1.0, 0.0, 0.0, -1.0];
/// Engine off, gimbal centred, gear down.
const GEAR_DOWN: [f32; 4] = [-1.0, 0.0, 0.0, 1.0];
/// Full throttle, gear up.
const FULL: [f32; 4] = [1.0, 0.0, 0.0, -1.0];

fn started(task: TaskConfig, n: u32, backend: Backend, seed: u64) -> (VecEnv, StepBuffers) {
    let mut env = VecEnv::new(task, n, backend, seed).expect("VecEnv::new");
    let mut out = StepBuffers::new(&env);
    env.reset_all(&mut out).expect("reset_all");
    (env, out)
}

/// Steps with `action` until every env has ended its first episode (at
/// most `max_steps`); returns those records in env order.
fn first_episodes(
    env: &mut VecEnv,
    out: &mut StepBuffers,
    action: [f32; 4],
    max_steps: u32,
) -> Vec<EpisodeRecord> {
    let n = env.n_envs();
    let a = tile(action, n);
    let mut first: Vec<Option<EpisodeRecord>> = vec![None; n];
    for _ in 0..max_steps {
        env.step(&a, out).expect("step");
        for r in env.ended() {
            if r.index == 0 {
                first[r.env as usize] = Some(r.clone());
            }
        }
        if first.iter().all(Option::is_some) {
            break;
        }
    }
    first
        .into_iter()
        .enumerate()
        .map(|(i, r)| r.unwrap_or_else(|| panic!("env {i} did not end within {max_steps} steps")))
        .collect()
}

fn term_index(env: &VecEnv, name: &str) -> usize {
    env.term_names()
        .iter()
        .position(|n| *n == name)
        .unwrap_or_else(|| panic!("no reward term {name}"))
}

#[test]
fn buffers_have_the_declared_shapes() {
    for backend in backends() {
        let task = TaskConfig::builtin("Landing-v0").unwrap();
        let (env, out) = started(task, 7, backend, SEED);
        assert_eq!(env.n_envs(), 7);
        assert_eq!(env.obs_dim(), 32);
        assert_eq!(env.act_dim(), 4);
        assert_eq!(out.obs.len(), 7 * 32);
        for (what, len) in [
            ("reward", out.reward.len()),
            ("terminated", out.terminated.len()),
            ("truncated", out.truncated.len()),
            ("end_reason", out.info.end_reason.len()),
            ("final_mask", out.info.final_mask.len()),
        ] {
            assert_eq!(len, 7, "{what}");
        }
        assert_eq!(out.info.final_obs.len(), 7 * 32);
        assert_eq!(env.signals().len(), 7 * 24);
        assert_eq!(env.obs_layout().obs_dim(), 32);
        assert_eq!(env.term_names().len(), 10);
        assert_eq!(env.task().task.name, "Landing-v0");
        assert_eq!(env.curriculum_level(), 0.0);
        let name = env.backend_name();
        println!(
            "{backend:?}: backend {name}, adapter {:?}",
            env.adapter_name()
        );
        assert_eq!(
            name,
            if backend == Backend::Cpu {
                "cpu"
            } else {
                "gpu"
            }
        );
    }
}

#[test]
fn step_before_reset_is_an_error() {
    let mut env = VecEnv::new(
        TaskConfig::builtin("Landing-v0").unwrap(),
        7,
        Backend::Cpu,
        SEED,
    )
    .unwrap();
    let mut out = StepBuffers::new(&env);
    let e = env.step(&tile(SAFE, 7), &mut out).expect_err("an error");
    assert!(matches!(e, LabError::NotReset), "{e}");
}

#[test]
fn wrong_action_length_is_an_error() {
    let (mut env, mut out) = started(
        TaskConfig::builtin("Landing-v0").unwrap(),
        7,
        Backend::Cpu,
        SEED,
    );
    let e = env.step(&[0.0; 27], &mut out).expect_err("an error");
    match e {
        LabError::LengthMismatch {
            what,
            expected,
            got,
        } => assert_eq!((what, expected, got), ("actions", 28, 27)),
        other => panic!("unexpected error {other}"),
    }
}

#[test]
fn new_revalidates_the_task() {
    let mut t = TaskConfig::builtin("Landing-v0").unwrap();
    t.sim.decimation = 0;
    let e = VecEnv::new(t, 4, Backend::Cpu, SEED).expect_err("an error");
    assert!(e.to_string().contains("sim.decimation"), "{e}");
}

#[test]
fn truncation_at_timeout_is_not_termination() {
    for backend in backends() {
        let n = 3;
        let task = fixed_task(5000.0, 200.0, 0.0, 0.2);
        assert_eq!(task.max_episode_steps(), 10);
        let (mut env, mut out) = started(task, n as u32, backend, SEED);
        let a = tile(SAFE, n);
        for k in 1..=11 {
            env.step(&a, &mut out).unwrap();
            for i in 0..n {
                let flags = (
                    out.truncated[i],
                    out.terminated[i],
                    out.info.end_reason[i],
                    out.info.final_mask[i],
                );
                let want = if k == 10 { (1, 0, 1, 1) } else { (0, 0, 0, 0) };
                assert_eq!(flags, want, "{backend:?}: step {k} env {i}");
            }
            if k == 10 {
                assert_eq!(env.ended().len(), n);
                for (i, r) in env.ended().iter().enumerate() {
                    assert_eq!((r.env, r.index, r.len), (i as u32, 0, 10));
                    assert_eq!(r.reason, EndReason::Timeout);
                    assert!(!r.landed);
                }
            } else {
                assert!(env.ended().is_empty(), "step {k}");
            }
        }
    }
}

#[test]
fn final_obs_is_the_pre_reset_observation() {
    for backend in backends() {
        let (mut a, mut out_a) = started(fixed_task(5000.0, 200.0, 0.0, 0.2), 2, backend, SEED);
        let (mut b, mut out_b) = started(fixed_task(5000.0, 200.0, 0.0, 0.22), 2, backend, SEED);
        let act = tile(SAFE, 2);
        for _ in 0..10 {
            a.step(&act, &mut out_a).unwrap();
            b.step(&act, &mut out_b).unwrap();
        }
        assert_eq!(out_a.info.final_mask, vec![1, 1]);
        assert_eq!(out_b.info.final_mask, vec![0, 0]);
        assert_eq!(bits(&out_a.info.final_obs), bits(&out_b.obs), "{backend:?}");
        assert_ne!(bits(&out_a.obs), bits(&out_b.obs), "{backend:?}");
    }
}

#[test]
fn prev_action_obs_is_the_applied_action() {
    for backend in backends() {
        let n = 4;
        let a = tile([0.3, 2.0, -0.5, -1.0], n);
        for (episode_s, want) in [(120.0, [0.3, 1.0, -0.5, -1.0]), (0.02, [0.0; 4])] {
            let (mut env, mut out) = started(
                fixed_task(5000.0, 200.0, 0.0, episode_s),
                n as u32,
                backend,
                SEED,
            );
            let slot = env.obs_layout().slot(ObsTerm::PrevAction).unwrap();
            assert_eq!((slot.len, slot.scale), (4, 1.0));
            env.step(&a, &mut out).unwrap();
            let od = env.obs_dim();
            for i in 0..n {
                let got = &out.obs[i * od + slot.offset..i * od + slot.offset + 4];
                assert_eq!(got, &want, "{backend:?} episode_s {episode_s} env {i}");
                let auto_reset = u8::from(episode_s < 1.0);
                assert_eq!(out.info.final_mask[i], auto_reset);
            }
        }
    }
}

#[test]
fn crash_terminates_with_reason_and_penalty() {
    for backend in backends() {
        let probe = fixed_task(5000.0, 10.0, 0.0, 120.0);
        let task = fixed_task(stand_alt(&probe) + 20.0, 10.0, 0.0, 120.0);
        let n = 2;
        let (mut env, mut out) = started(task, n as u32, backend, SEED);
        let a = tile(SAFE, n);
        let mut ended = vec![false; n];
        for k in 1..=150 {
            env.step(&a, &mut out).unwrap();
            for (i, done) in ended.iter_mut().enumerate() {
                if out.info.final_mask[i] == 1 && !*done {
                    *done = true;
                    println!(
                        "{backend:?} env {i}: ended at step {k}, reason {}, reward {}",
                        out.info.end_reason[i], out.reward[i]
                    );
                    assert_eq!((out.terminated[i], out.truncated[i]), (1, 0));
                    assert_eq!(out.info.end_reason[i], 5);
                    assert!(out.reward[i] < -50.0, "reward {}", out.reward[i]);
                    let r = env.ended().iter().find(|r| r.env == i as u32).unwrap();
                    assert_eq!(r.reason, EndReason::StructuralImpact);
                    assert!(!r.landed);
                }
            }
            if ended.iter().all(|&e| e) {
                break;
            }
        }
        assert!(
            ended.iter().all(|&e| e),
            "{backend:?}: no crash within 150 steps"
        );
    }
}

/// The events sample of env 0, episode 0 of `task` (curriculum disabled).
fn init_of(task: &TaskConfig) -> EnvInit {
    let b = task.batch_config().unwrap();
    let m = EventManager::new(EventSetup {
        cfg: &task.events,
        vehicle: &b.vehicle,
        nominal: &b.nominal,
        obs_mode: task.observations.mode,
        latency_max_steps: task.observations.latency_max_steps,
        seed: SEED,
    })
    .unwrap();
    m.sample(0, 0, &task.events.envelope).init
}

#[test]
fn crash_penalty_uses_the_end_tick_speed() {
    // Lowest point 0.05 m above the ground at 20 m/s, gear stowed.
    let probe = fixed_task(100.0, 20.0, 0.0, 120.0);
    let mut bc = probe.batch_config().unwrap();
    let m = CpuModel::new(&bc).unwrap();
    let cpu = CpuEnv::from_init(&m, &init_of(&probe), 2);
    let low = lowest_point_alt(&m.contact, &body_state(&m, &cpu), 0.0);
    let task = fixed_task(100.0 + 0.05 - low, 20.0, 0.0, 120.0);

    // CPU single-tick reference: the speed after tick 3.
    bc.freeze_on_end = true;
    let mut r = BatchSim::new(&bc, 1, Backend::Cpu).unwrap();
    r.reset_explicit(&[1], &[init_of(&task)]).unwrap();
    r.set_actions(&[0.0; ACT_DIM as usize]).unwrap();
    for _ in 0..3 {
        r.step(1).unwrap();
    }
    let mut obs = vec![0.0; OBS_DIM as usize];
    let mut sig = vec![0.0; SD];
    r.read_outputs(&mut obs, &mut sig).unwrap();
    assert_eq!(sig[SIG_END_REASON as usize], 5.0, "reference end reason");
    assert_eq!(sig[SIG_END_T as usize], 0.003f32, "reference end time");
    let v = &sig[SIG_VEL as usize..SIG_VEL as usize + 3];
    let v3 = f64::from((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
    let want = -50.0 * (1.0 + 0.05 * v3);

    for backend in backends() {
        let (mut env, mut out) = started(task.clone(), 1, backend, SEED);
        env.step(&SAFE, &mut out).unwrap();
        assert_eq!(out.info.end_reason[0], 5, "{backend:?}");
        let rec = &env.ended()[0];
        let got = rec.terms[term_index(&env, "crash")];
        let rel = (got - want).abs() / want.abs();
        println!("{backend:?}: crash term {got}, want {want} (|v_3| {v3} m/s), rel {rel:.3e}");
        let tol = if backend == Backend::Cpu { 1e-4 } else { 1e-3 };
        assert!(rel <= tol, "{backend:?}: rel {rel}");
    }
}

#[test]
fn settled_landing_terminates_with_landed() {
    for backend in backends() {
        let probe = fixed_task(5000.0, 1.0, 1.0, 120.0);
        let task = fixed_task(stand_alt(&probe), 1.0, 1.0, 120.0);
        let (mut env, mut out) = started(task, 2, backend, SEED);
        let recs = first_episodes(&mut env, &mut out, GEAR_DOWN, 250);
        let landed = term_index(&env, "landed");
        for r in &recs {
            println!(
                "{backend:?} env {}: {:?} after {} steps, landed {}, landed term {}",
                r.env, r.reason, r.len, r.landed, r.terms[landed]
            );
            assert_eq!(r.reason, EndReason::Settled);
            assert!(r.landed);
            assert!(r.terms[landed] > 50.0);
        }
    }
}

#[test]
fn partial_reset_touches_only_masked_envs() {
    for backend in backends() {
        let n = 8;
        let mut task = TaskConfig::builtin("Landing-v0").unwrap();
        task.terminations.episode_s = 0.1;
        let (mut a, mut out_a) = started(task.clone(), n as u32, backend, SEED);
        let (mut b, mut out_b) = started(task, n as u32, backend, SEED);
        let od = a.obs_dim();
        let before = out_a.obs.clone();
        let mut mask = vec![0u8; n];
        mask[1] = 1;
        a.reset(&mask, &mut out_a).unwrap();
        for i in 0..n {
            let row = |o: &[f32]| bits(&o[i * od..(i + 1) * od]);
            if i == 1 {
                assert_ne!(
                    row(&out_a.obs),
                    row(&before),
                    "{backend:?}: row 1 must change"
                );
            } else {
                assert_eq!(row(&out_a.obs), row(&before), "{backend:?}: row {i}");
            }
        }
        let act = tile(SAFE, n);
        for k in 1..=8 {
            a.step(&act, &mut out_a).unwrap();
            b.step(&act, &mut out_b).unwrap();
            for i in (0..n).filter(|&i| i != 1) {
                let row = |o: &[f32]| bits(&o[i * od..(i + 1) * od]);
                assert_eq!(
                    row(&out_a.obs),
                    row(&out_b.obs),
                    "{backend:?}: step {k} row {i}"
                );
                assert_eq!(out_a.reward[i].to_bits(), out_b.reward[i].to_bits());
            }
            if k == 5 {
                let idx: Vec<u32> = a.ended().iter().map(|r| r.index).collect();
                assert_eq!(idx, vec![0, 1, 0, 0, 0, 0, 0, 0], "{backend:?}");
            }
        }
    }
}

#[test]
fn mass_reset_equals_full_reset() {
    for backend in backends() {
        let n = 64;
        let mut task = TaskConfig::builtin("Landing-v0").unwrap();
        task.terminations.episode_s = 0.02;
        let (mut a, mut out_a) = started(task.clone(), n as u32, backend, SEED);
        let (mut b, mut out_b) = started(task, n as u32, backend, SEED);
        let act = tile(SAFE, n);
        a.step(&act, &mut out_a).unwrap();
        assert_eq!(out_a.info.final_mask, vec![1; n]);
        let envs: Vec<u32> = a.ended().iter().map(|r| r.env).collect();
        assert_eq!(
            envs,
            (0..n as u32).collect::<Vec<_>>(),
            "each env ends once"
        );
        assert!(a.ended().iter().all(|r| r.index == 0));
        assert_eq!(a.curriculum_level(), 0.0);
        b.reset(&vec![1; n], &mut out_b).unwrap();
        assert_eq!(bits(&out_a.obs), bits(&out_b.obs), "{backend:?}: reset obs");
        // Same episode index and backend episode: the next step agrees too.
        a.step(&act, &mut out_a).unwrap();
        b.step(&act, &mut out_b).unwrap();
        assert_eq!(bits(&out_a.info.final_obs), bits(&out_b.info.final_obs));
        assert_eq!(bits(a.signals()), bits(b.signals()));
        assert!(a.ended().iter().all(|r| r.index == 1));
        assert_eq!(a.ended(), b.ended(), "{backend:?}");
    }
}

#[test]
fn nonfinite_actions_are_penalized_not_fatal() {
    for backend in backends() {
        let n = 4;
        let (mut env, mut out) = started(
            fixed_task(5000.0, 200.0, 0.0, 120.0),
            n as u32,
            backend,
            SEED,
        );
        let a = vec![f32::NAN; n * 4];
        let invalid = term_index(&env, "invalid");
        for k in 1..=5 {
            env.step(&a, &mut out).unwrap();
            for i in 0..n {
                let r = out.reward[i];
                assert!(
                    r.is_finite() && r < 0.0,
                    "{backend:?} step {k} env {i}: reward {r}"
                );
                assert_ne!(out.info.end_reason[i], 8);
            }
            assert!(out.obs.iter().all(|v| v.is_finite()));
            assert!(env.ended().is_empty());
        }
        // The invalid term carried the penalty (checked through a timeout).
        let (mut env, mut out) =
            started(fixed_task(5000.0, 200.0, 0.0, 0.1), n as u32, backend, SEED);
        for _ in 0..5 {
            env.step(&a, &mut out).unwrap();
        }
        for r in env.ended() {
            assert!(r.terms[invalid] < 0.0, "invalid term {}", r.terms[invalid]);
        }
    }
}

/// Everything one run produces: obs, reward and flags bits, and the records.
type Trace = (Vec<u32>, Vec<u8>, Vec<EpisodeRecord>);

fn deterministic_run(backend: Backend) -> Trace {
    let n = 32;
    let (mut env, mut out) = started(TaskConfig::builtin("Landing-v0").unwrap(), n, backend, 3);
    let mut policy = RandomPolicy::new(n as usize, env.act_dim(), 4);
    let mut actions = vec![0.0; n as usize * 4];
    let (mut f, mut u, mut recs) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..300 {
        policy.act(&out.obs, &mut actions).unwrap();
        env.step(&actions, &mut out).unwrap();
        f.extend(bits(&out.obs));
        f.extend(bits(&out.reward));
        f.extend(bits(&out.info.final_obs));
        u.extend(&out.terminated);
        u.extend(&out.truncated);
        u.extend(&out.info.end_reason);
        u.extend(&out.info.final_mask);
        recs.extend(env.ended().iter().cloned());
    }
    (f, u, recs)
}

#[test]
fn vecenv_is_deterministic() {
    for backend in backends() {
        let a = deterministic_run(backend);
        let b = deterministic_run(backend);
        println!("{backend:?}: {} episodes ended in 300 steps", a.2.len());
        assert!(a == b, "{backend:?}: two runs differ");
        if backend == Backend::Cpu {
            for k in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .unwrap();
                let c = pool.install(|| deterministic_run(backend));
                assert!(a == c, "{k} threads differ");
            }
        }
    }
}

#[test]
fn cpu_and_gpu_agree_on_end_reasons() {
    if !gpu_available() {
        return;
    }
    let probe = fixed_task(5000.0, 1.0, 1.0, 120.0);
    let stand = stand_alt(&probe);
    let cases = [
        ("crash", fixed_task(stand + 20.0, 10.0, 0.0, 120.0), SAFE),
        ("settle", fixed_task(stand, 1.0, 1.0, 120.0), GEAR_DOWN),
    ];
    for (name, task, action) in cases {
        let run = |backend| {
            let (mut env, mut out) = started(task.clone(), 4, backend, SEED);
            first_episodes(&mut env, &mut out, action, 300)
        };
        let (c, g) = (run(Backend::Cpu), run(Backend::Gpu));
        for (rc, rg) in c.iter().zip(&g) {
            println!(
                "{name} env {}: cpu {:?} in {} steps, gpu {:?} in {} steps",
                rc.env, rc.reason, rc.len, rg.reason, rg.len
            );
            assert_eq!(rc.reason, rg.reason, "{name}");
            assert!(rc.len.abs_diff(rg.len) <= 1, "{name}: lengths");
        }
    }
}

/// `SIG_MDOT` of every env after each of `steps` steps.
fn mdot_trace(task: TaskConfig, backend: Backend, n: u32, steps: u32) -> Vec<Vec<f32>> {
    let (mut env, mut out) = started(task, n, backend, SEED);
    let a = tile(FULL, n as usize);
    (0..steps)
        .map(|_| {
            env.step(&a, &mut out).unwrap();
            let s = env.signals();
            (0..n as usize)
                .map(|i| s[i * SD + SIG_MDOT as usize])
                .collect()
        })
        .collect()
}

/// RMS over envs and 10 steps of the newest-frame `Pos` obs (unscaled)
/// minus the true `SIG_POS`.
fn pos_noise_rms(task: TaskConfig, backend: Backend, n: u32) -> f64 {
    let (mut env, mut out) = started(task, n, backend, SEED);
    let slot = env.obs_layout().slot(ObsTerm::Pos).unwrap();
    let od = env.obs_dim();
    let a = tile(SAFE, n as usize);
    let (mut sum, mut count) = (0.0f64, 0usize);
    for _ in 0..10 {
        env.step(&a, &mut out).unwrap();
        let s = env.signals();
        for i in 0..n as usize {
            for c in 0..3 {
                let obs = f64::from(out.obs[i * od + slot.offset + c]) / f64::from(slot.scale);
                let d = obs - f64::from(s[i * SD + SIG_POS as usize + c]);
                sum += d * d;
                count += 1;
            }
        }
    }
    (sum / count as f64).sqrt()
}

#[test]
fn landing_hard_faults_reach_the_gpu() {
    let n = 64u32;
    let probe = fixed_hard_task(5000.0, 1.0, 1.0, 120.0, Fault::None);
    let stand = stand_alt(&probe);
    let mut gear_lock_reasons = Vec::new();
    for backend in backends() {
        // Gear lock: the unlocked gear touches down and the impact is structural.
        let reasons = |fault| {
            let task = fixed_hard_task(stand, 1.0, 1.0, 120.0, fault);
            let (mut env, mut out) = started(task, n, backend, SEED);
            let recs = first_episodes(&mut env, &mut out, GEAR_DOWN, 300);
            assert!(recs.iter().all(|r| r.fault == fault), "{backend:?}: fault");
            recs.iter().map(|r| r.reason).collect::<Vec<_>>()
        };
        let locked = reasons(Fault::GearLock);
        assert!(
            locked.iter().all(|&r| r == EndReason::StructuralImpact),
            "{backend:?}: gear lock {locked:?}"
        );
        let nominal = reasons(Fault::None);
        assert!(
            nominal.iter().all(|&r| r == EndReason::Settled),
            "{backend:?}: no fault {nominal:?}"
        );
        gear_lock_reasons.push(locked);

        // Thrust loss: half the mass flow from 0.5 s on.
        let mut lossy = fixed_hard_task(5000.0, 200.0, 0.0, 2.0, Fault::ThrustLoss);
        lossy.events.faults.thrust_loss_factor = [0.5, 0.5];
        lossy.events.faults.thrust_loss_onset_s = [0.5, 0.5];
        let clean = fixed_hard_task(5000.0, 200.0, 0.0, 2.0, Fault::None);
        let (fl, cl) = (
            mdot_trace(lossy, backend, n, 99),
            mdot_trace(clean, backend, n, 99),
        );
        let (mut worst_pre, mut worst_ratio) = (0.0f64, 0.0f64);
        for (k, (f, c)) in fl.iter().zip(&cl).enumerate() {
            let t = 0.02 * (k + 1) as f64;
            for (&f, &c) in f.iter().zip(c) {
                let (f, c) = (f64::from(f), f64::from(c));
                if t < 0.5 - 1e-9 {
                    let d = (f - c).abs() / c.abs().max(1e-12);
                    worst_pre = worst_pre.max(d);
                } else if t >= 0.8 - 1e-9 {
                    assert!(c > 0.0, "{backend:?}: engine off at t {t}");
                    worst_ratio = worst_ratio.max((f / c / 0.5 - 1.0).abs());
                }
            }
        }
        println!(
            "{backend:?}: thrust loss mdot worst rel diff before onset {worst_pre:.3e}, worst |ratio/0.5 - 1| after {worst_ratio:.3e}"
        );
        assert!(worst_pre <= 1e-6, "{backend:?}: pre-onset {worst_pre}");
        assert!(worst_ratio <= 1e-3, "{backend:?}: ratio {worst_ratio}");

        // Sensor noise: 10x the position noise. Latency 0, so the newest
        // delivered frame is the current one.
        let noisy_task = |fault| {
            let mut t = fixed_hard_task(5000.0, 200.0, 0.0, 2.0, fault);
            t.events.faults.sensor_noise_factor = [10.0, 10.0];
            t.observations.latency_max_steps = 0;
            t
        };
        let noisy = pos_noise_rms(noisy_task(Fault::SensorNoise), backend, n);
        let quiet = pos_noise_rms(noisy_task(Fault::None), backend, n);
        let ratio = noisy / quiet;
        println!("{backend:?}: pos noise rms {noisy:.3} m vs {quiet:.3} m, ratio {ratio:.2}");
        assert!((8.0..=12.0).contains(&ratio), "{backend:?}: ratio {ratio}");
    }
    if let [c, g] = gear_lock_reasons.as_slice() {
        assert_eq!(c, g, "gear lock reasons, cpu vs gpu");
    }
}

#[test]
fn rollout_counts_first_episode_of_each_env() {
    for backend in backends() {
        let task = fixed_task(5000.0, 200.0, 0.0, 0.1);
        let mut env = VecEnv::new(task, 16, backend, SEED).unwrap();
        let mut policy = RandomPolicy::new(16, env.act_dim(), 1);
        let stats: EpisodeStats = rollout(&mut env, &mut policy, 1000).unwrap();
        println!(
            "{backend:?}: {} episodes, reasons {:?}, mean return {:.3}, mean length {}",
            stats.episodes,
            stats.reasons,
            stats.mean_return(),
            stats.mean_length()
        );
        assert_eq!(stats.episodes, 16);
        assert_eq!(stats.reasons[1], 16);
        assert_eq!(stats.length_sum, 16 * 5);
        assert_eq!(stats.mean_length(), 5.0);
        assert_eq!(stats.landing_rate(), 0.0);
        assert_eq!(stats.faults[0], 16);
        assert_eq!(stats.term_names.len(), stats.term_sums.len());
    }
}
