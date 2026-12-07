//! GPU sampled reset and observation kernel (Task 11) against the CPU
//! backend: Philox-sampled initial conditions and params, masked resets and
//! the 32-float observation block with and without measurement noise.

mod common;

use common::open_loop_action;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use orb_lab_gpu::backend::BatchBackend;
use orb_lab_gpu::cpu::backend::CpuBackend;
use orb_lab_gpu::gpu::backend::GpuBackend;
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::layout::{
    ACT_DIM, OBS_DIM, OBS_FOOT_ALT, OBS_OMEGA, OBS_POS, OBS_Q, OBS_SPEC_FORCE, OBS_VEL,
};
use orb_lab_gpu::{BatchConfig, EnvParams, EnvState, NoiseSigmas, Randomization};

const AD: usize = ACT_DIM as usize;
const OD: usize = OBS_DIM as usize;

fn tile(a: [f32; AD], n: usize) -> Vec<f32> {
    (0..n).flat_map(|_| a).collect()
}

fn seeds(base: u64, n: usize) -> Vec<u64> {
    (0..n as u64).map(|i| base + i).collect()
}

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

/// Randomization fractions 0.1 everywhere, wind up to 10 m/s, command delay
/// up to 5 ms and horizontal speed up to 20 m/s.
fn randomized() -> BatchConfig {
    let mut cfg = common::booster();
    cfg.randomization = Randomization {
        dry_mass_frac: 0.1,
        thrust_frac: 0.1,
        isp_frac: 0.1,
        aero_frac: 0.1,
        wind_max_mps: 10.0,
        throttle_tau_frac: 0.1,
        cmd_delay_max_s: 0.005,
    };
    cfg.envelope.horiz_speed_max_mps = 20.0;
    cfg
}

fn with_noise(mut cfg: BatchConfig, noise: NoiseSigmas) -> BatchConfig {
    cfg.nominal = EnvParams {
        noise,
        ..cfg.nominal.clone()
    };
    cfg
}

fn gpu_backend(ctx: GpuContext, cfg: &BatchConfig, n: usize) -> GpuBackend {
    GpuBackend::with_context(ctx, cfg, n as u32).expect("gpu backend")
}

/// GPU and CPU backends of `n` envs, both reset with seeds `1000 + i`.
fn pair(ctx: GpuContext, cfg: &BatchConfig, n: usize) -> (GpuBackend, CpuBackend) {
    let mut g = gpu_backend(ctx, cfg, n);
    let mut c = CpuBackend::new(cfg, n as u32).expect("cpu backend");
    let s = seeds(1000, n);
    g.reset(&vec![1; n], &s).expect("gpu reset");
    c.reset(&vec![1; n], &s).expect("cpu reset");
    (g, c)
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

    fn assert_flight(&self) {
        assert!(self.pos <= 1.0, "pos {}", self.pos);
        assert!(self.vel <= 0.05, "vel {}", self.vel);
        assert!(self.att <= 8.7e-4, "att {}", self.att);
        assert!(self.omega <= 1e-3, "omega {}", self.omega);
        assert!(self.prop <= 1.0, "prop {}", self.prop);
        assert!(self.thr <= 1e-4, "throttle {}", self.thr);
        assert!(self.gimbal <= 1e-5, "gimbal {}", self.gimbal);
    }
}

#[test]
fn gpu_sampled_reset_matches_cpu() {
    let Some(ctx) = common::gpu() else { return };
    let cfg = randomized();
    let n = 4096;
    let (mut g, mut c) = pair(ctx, &cfg, n);
    let (sg, sc) = (
        g.read_state().expect("gpu state"),
        c.read_state().expect("cpu state"),
    );
    let (mut wp, mut wv, mut wq, mut ww, mut wm) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, (a, b)) in sg.envs.iter().zip(&sc.envs).enumerate() {
        assert_eq!((a.tick, a.episode_id), (b.tick, b.episode_id), "env {i}");
        assert_eq!(a.episode_id, 2, "env {i}");
        assert_eq!(a.gear_pos, b.gear_pos, "env {i}");
        wp = wp.max((v3(a.pos_enu) - v3(b.pos_enu)).norm());
        wv = wv.max((v3(a.vel_enu) - v3(b.vel_enu)).norm());
        for k in 0..4 {
            wq = wq.max((a.q_eb[k] - b.q_eb[k]).abs());
        }
        ww = ww.max((v3(a.omega_b) - v3(b.omega_b)).norm());
        wm = wm.max((a.prop_mass - b.prop_mass).abs());
    }
    println!(
        "sampled reset worst over {n} envs: |dpos| {wp:.3e} m, |dvel| {wv:.3e} m/s, |dq| {wq:.3e}, |domega| {ww:.3e} rad/s, |dprop| {wm:.3e} kg"
    );
    assert!(wp <= 1e-2, "pos {wp}");
    assert!(wv <= 1e-3, "vel {wv}");
    assert!(wq <= 1e-6, "q {wq}");
    assert!(ww <= 1e-7, "omega {ww}");
    assert!(wm <= 1e-2, "prop {wm}");

    // The sampled params, checked through a short flight.
    let a = tile(open_loop_action(1.5), n);
    g.set_actions(&a).expect("gpu set_actions");
    c.set_actions(&a).expect("cpu set_actions");
    g.step(200).expect("gpu step");
    c.step(200).expect("cpu step");
    let (sg, sc) = (
        g.read_state().expect("gpu state"),
        c.read_state().expect("cpu state"),
    );
    let mut w = Worst::default();
    for (i, (a, b)) in sg.envs.iter().zip(&sc.envs).enumerate() {
        assert_eq!(a.tick, 200, "env {i}");
        assert_eq!(a.flags, b.flags, "env {i} flags");
        w.add(a, b);
    }
    println!("sampled reset, 200 ticks of flight, worst over {n} envs: {w:?}");
    w.assert_flight();
}

#[test]
fn gpu_sampled_reset_is_deterministic() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = randomized();
    let n = 1000;
    let mut a = gpu_backend(ctx, &cfg, n);
    let mut b = gpu_backend(ctx2, &cfg, n);
    let s = seeds(1000, n);
    let act = tile(open_loop_action(1.5), n);
    for g in [&mut a, &mut b] {
        g.reset(&vec![1; n], &s).expect("reset");
    }
    assert!(a.read_state().expect("a") == b.read_state().expect("b"));
    assert_eq!(
        common::f2u(&a.read_obs().expect("a obs")),
        common::f2u(&b.read_obs().expect("b obs"))
    );
    for g in [&mut a, &mut b] {
        g.set_actions(&act).expect("set_actions");
        g.step(100).expect("step");
    }
    assert!(a.read_state().expect("a") == b.read_state().expect("b"));
    assert_eq!(
        common::f2u(&a.read_obs().expect("a obs")),
        common::f2u(&b.read_obs().expect("b obs"))
    );
}

#[test]
fn gpu_reset_mask_preserves_unmasked() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let cfg = randomized();
    let n = 1000;
    let mut a = gpu_backend(ctx, &cfg, n);
    let mut b = gpu_backend(ctx2, &cfg, n);
    let act = tile(open_loop_action(1.5), n);
    for g in [&mut a, &mut b] {
        g.set_actions(&act).expect("set_actions");
        for _ in 0..100 {
            g.step(10).expect("step");
        }
    }
    let mask: Vec<u32> = (0..n).map(|i| u32::from(i % 7 == 0)).collect();
    b.reset(&mask, &seeds(5000, n)).expect("reset");
    let (sa, sb) = (a.read_state().expect("a"), b.read_state().expect("b"));
    let (oa, ob) = (a.read_obs().expect("a obs"), b.read_obs().expect("b obs"));
    let mut masked = 0;
    for (i, &m) in mask.iter().enumerate() {
        let (ea, eb) = (&sa.envs[i], &sb.envs[i]);
        let rows = i * OD..(i + 1) * OD;
        if m == 0 {
            assert_eq!(ea, eb, "env {i}");
            assert_eq!(ea.tick, 1000, "env {i}");
            assert_eq!(
                common::f2u(&oa[rows.clone()]),
                common::f2u(&ob[rows]),
                "env {i} obs"
            );
        } else {
            masked += 1;
            assert_eq!((eb.tick, eb.episode_id), (0, 2), "env {i}");
            assert_eq!(
                (eb.flags, eb.contact_count, eb.invalid_cmd_count),
                (0, 0, 0)
            );
            assert_eq!(eb.throttle_level, 0.0, "env {i}");
            assert_ne!(ea.pos_enu, eb.pos_enu, "env {i}");
            assert_ne!(oa[rows.clone()], ob[rows], "env {i} obs");
        }
    }
    assert_eq!(masked, n.div_ceil(7));
}

/// The sigma applied to each observation element (0 for noise-free ones).
fn obs_sigmas(s: &NoiseSigmas) -> [f64; OD] {
    let mut sig = [0.0; OD];
    for k in 0..3 {
        sig[OBS_POS as usize + k] = s.pos_m;
        sig[OBS_VEL as usize + k] = s.vel_mps;
        sig[OBS_OMEGA as usize + k] = s.gyro_rps;
        sig[OBS_SPEC_FORCE as usize + k] = s.accel_mps2;
    }
    for k in 0..4 {
        sig[OBS_Q as usize + k] = s.att_rad;
    }
    sig[OBS_FOOT_ALT as usize] = s.alt_m;
    sig
}

/// The scale of element `k` of the CPU observation row `c`: `max(1, |x|)`,
/// except for the specific force, whose components are scaled by
/// `max(1, |f|)` of the whole vector. The f32 step kernel resolves a small
/// component of a larger specific force only to the f32 precision of the
/// vector (measured on DX12: |d| 1.6e-4 m/s² on a -1.18 m/s² component, the
/// element-wise bound 1e-4·max(1, |x|) would be 1.18e-4).
fn obs_scale(c: &[f32], k: usize) -> f64 {
    let f = OBS_SPEC_FORCE as usize;
    if (f..f + 3).contains(&k) {
        let n = c[f..f + 3]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        n.max(1.0)
    } else {
        f64::from(c[k]).abs().max(1.0)
    }
}

/// Asserts that every element satisfies
/// `|dx| ≤ 1e-4·obs_scale + 3e-3·σ_k` and prints the worst
/// `(|dx| − 3e-3·σ_k) / obs_scale`, overall and for the specific force
/// element-wise (`/ max(1, |x_cpu|)`).
fn compare_obs(what: &str, g: &[f32], c: &[f32], sig: &[f64; OD]) {
    assert_eq!(g.len(), c.len());
    let mut worst = (0.0f64, 0usize, 0.0f64, 0.0f64);
    let mut worst_sf_elem = 0.0f64;
    for (j, (&x, &y)) in g.iter().zip(c).enumerate() {
        let (env, k) = (j / OD, j % OD);
        let row = &c[env * OD..(env + 1) * OD];
        let (x, y) = (f64::from(x), f64::from(y));
        let d = (x - y).abs();
        let sc = obs_scale(row, k);
        let tol = 1e-4 * sc + 3e-3 * sig[k];
        assert!(
            d <= tol,
            "{what}: env {env} element {k}: gpu {x} cpu {y} (|d| {d:.3e} > {tol:.3e})"
        );
        let excess = (d - 3e-3 * sig[k]).max(0.0);
        if excess / sc > worst.0 {
            worst = (excess / sc, k, x, y);
        }
        if (OBS_SPEC_FORCE as usize..OBS_SPEC_FORCE as usize + 3).contains(&k) {
            worst_sf_elem = worst_sf_elem.max(excess / y.abs().max(1.0));
        }
    }
    println!(
        "{what}: worst relative obs error {:.3e} (element {}: gpu {} cpu {}); specific force element-wise {:.3e}",
        worst.0, worst.1, worst.2, worst.3, worst_sf_elem
    );
}

fn obs_parity(noise: NoiseSigmas, what: &str) {
    let Some(ctx) = common::gpu() else { return };
    let cfg = with_noise(randomized(), noise.clone());
    let sig = obs_sigmas(&noise);
    let n = 1024;
    let (mut g, mut c) = pair(ctx, &cfg, n);
    compare_obs(
        &format!("{what}, after reset"),
        &g.read_obs().expect("gpu obs"),
        &c.read_obs().expect("cpu obs"),
        &sig,
    );
    let a = tile(open_loop_action(1.5), n);
    g.set_actions(&a).expect("gpu set_actions");
    c.set_actions(&a).expect("cpu set_actions");
    g.step(100).expect("gpu step");
    c.step(100).expect("cpu step");
    compare_obs(
        &format!("{what}, after step(100)"),
        &g.read_obs().expect("gpu obs"),
        &c.read_obs().expect("cpu obs"),
        &sig,
    );
}

#[test]
fn gpu_obs_matches_cpu_noise_free() {
    obs_parity(NoiseSigmas::ZERO, "noise-free obs");
}

/// Every channel with its own non-zero sigma (the default `att_rad` is 0), so
/// the GPU follows the channel-to-normal mapping that `cpu_backend.rs`
/// `obs_noise_channels_match_their_sigmas` pins.
#[test]
fn gpu_obs_matches_cpu_with_noise() {
    let noise = NoiseSigmas {
        pos_m: 2.0,
        vel_mps: 0.1,
        att_rad: 1e-3,
        gyro_rps: 1e-4,
        accel_mps2: 0.01,
        alt_m: 0.5,
    };
    obs_parity(noise, "noisy obs");
}
