//! Device task kernels (Piano 5b-perf Task 4) on synthetic rows: the
//! observation shaping, history and latency, the action mapping, the
//! termination priority and status word, the f64 threshold semantics, the
//! reward terms and the compensated episode sums. Every expected value is
//! the host managers' arithmetic (`orb-lab/src/{action,obs,reward,
//! termination}.rs`), written out here in f32 or f64 as the host does it.
//!
//! GPU tests: skipped without an adapter, unless `ORB_REQUIRE_GPU=1`.

// Index loops mirror the host arithmetic row by row.
#![allow(clippy::needless_range_loop)]

mod common;

use orb_lab_gpu::cpu::reset::sample_init;
use orb_lab_gpu::layout::{
    ACT_DIM, ACT_ENGINE_ON, ACT_GEAR, ACT_GIMBAL_PITCH, ACT_GIMBAL_YAW, ACT_THROTTLE,
    FLAG_LEG_FAILED_0, FLAG_NONFINITE, OBS_DIM, OBS_FLAGS, OBS_INVALID, OBS_POS, OBS_VEL, SIG_ALT,
    SIG_DIM, SIG_END_REASON, SIG_FIRST_CONTACT_T, SIG_FOOT_ALT, SIG_FOOT_OFFSET, SIG_MDOT, SIG_POS,
    SIG_PROP, SIG_RATE_T, SIG_T, SIG_TD_OFFSET, SIG_TD_PROP, SIG_TD_RATE_T, SIG_TD_TILT, SIG_TD_VH,
    SIG_TD_VZ, SIG_TILT, SIG_VEL,
};
use orb_lab_gpu::rng::key_from_seed;
use orb_lab_gpu::task::{
    ActionSpec, DeviceTaskSpec, ObsSlotSpec, ObsSource, ObsSpec, RewardSpec, RewardTermSpec,
    TermSpec, WORD_CONTACT, WORD_LANDED, WORD_REASON_MASK, WORD_REASON_SHIFT, WORD_TERMINATED,
    WORD_TRUNCATED, f32_round_down,
};
use orb_lab_gpu::{Backend, BatchSim, EnvInit};

const N: usize = 64;
const OD: usize = OBS_DIM as usize;
const SD: usize = SIG_DIM as usize;
const AD: usize = ACT_DIM as usize;
const PA: usize = 4;
const G0_F32: f32 = 9.80665;

fn u(x: u32) -> usize {
    x as usize
}

// ---------------------------------------------------------------- specs

fn slot(source: ObsSource, len: u32, scale: f32) -> ObsSlotSpec {
    ObsSlotSpec { source, len, scale }
}

fn reward(terms: Vec<RewardTermSpec>) -> RewardSpec {
    RewardSpec {
        gamma: 0.99,
        dt: 0.02,
        mdot_max_kg_s: 300.0,
        thrust_vac_n: 9.0e5,
        dry_mass_kg: 25_000.0,
        terms,
    }
}

fn term_spec() -> TermSpec {
    TermSpec {
        max_steps: u32::MAX,
        oob_offset_m: 3000.0,
        oob_alt_margin_m: 1000.0,
        oob_climb_mps: 50.0,
        landed_max_tilt_rad: 5f64.to_radians() as f32,
        landed_max_offset_m: 10.0,
    }
}

/// One slot spec over one raw column, no rewards.
fn spec_with(slots: Vec<ObsSlotSpec>, clip: f32, history: u32, latency_max: u32) -> DeviceTaskSpec {
    DeviceTaskSpec {
        obs: ObsSpec {
            slots,
            clip,
            history,
            latency_max,
        },
        action: ActionSpec {
            engine_cutoff: 0.05,
            gimbal_rad: 0.12,
        },
        reward: reward(Vec::new()),
        term: term_spec(),
    }
}

fn progress(weight: f32) -> RewardTermSpec {
    RewardTermSpec::Progress {
        weight,
        offset_scale_m: 200.0,
        vel_scale_mps: 200.0,
        a_ref_frac: 0.7,
        v_td_mps: 2.0,
        v_max_mps: 80.0,
    }
}

/// Every term variant with weight `w`.
fn all_terms(w: f32) -> Vec<RewardTermSpec> {
    vec![
        progress(w),
        RewardTermSpec::Fuel { weight: w },
        RewardTermSpec::Attitude { weight: w },
        RewardTermSpec::AngRate { weight: w },
        RewardTermSpec::ActionRate { weight: w },
        RewardTermSpec::Invalid { weight: w },
        RewardTermSpec::Touchdown {
            weight: w,
            vz_mps: 4.0,
            vh_mps: 2.0,
            tilt_deg: 5.0,
            rate_deg_s: 5.0,
            offset_m: 5.0,
        },
        RewardTermSpec::Landed {
            weight: w,
            prop_bonus: 0.5,
            prop_ref_kg: 1000.0,
        },
        RewardTermSpec::Crash {
            weight: w,
            speed_coeff: 0.02,
        },
        RewardTermSpec::SettleTimeout { weight: w },
    ]
}

// ---------------------------------------------------------------- device

/// A probe: writes one test case into an env's rows.
type Probe = Box<dyn Fn(&mut Rows, usize)>;

/// Synthetic `[N][OBS_DIM]` raw and `[N][SIG_DIM]` signal rows.
#[derive(Clone)]
struct Rows {
    raw: Vec<f32>,
    sig: Vec<f32>,
}

impl Rows {
    fn zero() -> Rows {
        Rows {
            raw: vec![0.0; N * OD],
            sig: vec![0.0; N * SD],
        }
    }

    fn raw(&mut self, e: usize, k: u32) -> &mut f32 {
        &mut self.raw[e * OD + u(k)]
    }

    fn sig(&mut self, e: usize, k: u32) -> &mut f32 {
        &mut self.sig[e * SD + u(k)]
    }
}

/// A GPU sim with a device task, and the last compact rows.
struct Dev {
    sim: BatchSim,
    spec: DeviceTaskSpec,
    rows: Vec<u32>,
}

impl Dev {
    fn new(spec: DeviceTaskSpec) -> Option<Dev> {
        drop(common::gpu()?);
        let mut sim = BatchSim::new(&common::booster(), N as u32, Backend::Gpu).expect("gpu sim");
        sim.enable_device_task(&spec).expect("enable");
        assert!(sim.has_device_task());
        let rows = vec![0; N * u(spec.out_dim())];
        Some(Dev { sim, spec, rows })
    }

    fn set(&mut self, spec: DeviceTaskSpec) {
        self.sim.enable_device_task(&spec).expect("enable");
        self.rows = vec![0; N * u(spec.out_dim())];
        self.spec = spec;
    }

    fn reset(&mut self, r: &Rows, latency: &[u32]) {
        self.sim
            .debug_task_reset(&r.raw, &r.sig, latency, &mut self.rows)
            .expect("debug reset");
    }

    fn eval(&mut self, r: &Rows, act: &[f32]) {
        self.sim
            .debug_task_eval(&r.raw, &r.sig, act, &mut self.rows)
            .expect("debug eval");
    }

    fn od(&self) -> usize {
        u(self.spec.obs_dim())
    }

    fn row(&self, e: usize) -> &[u32] {
        let w = u(self.spec.out_dim());
        &self.rows[e * w..(e + 1) * w]
    }

    fn obs(&self, e: usize, k: usize) -> f32 {
        f32::from_bits(self.row(e)[k])
    }

    fn reward(&self, e: usize) -> f32 {
        f32::from_bits(self.row(e)[self.od()])
    }

    fn word(&self, e: usize) -> u32 {
        self.row(e)[self.od() + 1]
    }

    fn reason(&self, e: usize) -> u32 {
        (self.word(e) >> WORD_REASON_SHIFT) & WORD_REASON_MASK
    }

    fn landed(&self, e: usize) -> bool {
        self.word(e) & WORD_LANDED != 0
    }
}

/// Small deterministic generator (xorshift) for the synthetic rows.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

// ---------------------------------------------------------------- host arithmetic

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// `orb_lab::obs::shape`.
fn shape(v: f32, scale: f32, clip: f32) -> f32 {
    finite_or_zero((finite_or_zero(v) * scale).clamp(-clip, clip))
}

/// The host's `RewardSet` values, from the spec.
struct HostReward<'a> {
    spec: &'a RewardSpec,
}

impl HostReward<'_> {
    fn potential(&self, sig: &[f32]) -> Option<f32> {
        let RewardTermSpec::Progress {
            offset_scale_m,
            vel_scale_mps,
            a_ref_frac,
            v_td_mps,
            v_max_mps,
            ..
        } = *self
            .spec
            .terms
            .iter()
            .find(|t| matches!(t, RewardTermSpec::Progress { .. }))?
        else {
            return None;
        };
        let offset = sig[u(SIG_POS)].hypot(sig[u(SIG_POS) + 1]);
        let h = sig[u(SIG_FOOT_ALT)].max(0.0);
        let prop = sig[u(SIG_PROP)];
        let a_max = self.spec.thrust_vac_n / (self.spec.dry_mass_kg + prop.max(0.0)) - G0_F32;
        let a_ref = (a_ref_frac * a_max).max(1.0);
        let vz_ref = v_max_mps.min(v_td_mps + (2.0 * a_ref * h).sqrt());
        let v = &sig[u(SIG_VEL)..u(SIG_VEL) + 3];
        let (vx, vy, vz) = (v[0], v[1], v[2] + vz_ref);
        let dv = (vx * vx + vy * vy + vz * vz).sqrt();
        Some(-(offset / offset_scale_m + dv / vel_scale_mps))
    }

    /// One term's unweighted value (the host's `reward_env` arms).
    #[allow(clippy::too_many_arguments)]
    fn value(
        &self,
        t: &RewardTermSpec,
        prev: (&[f32], &[f32]),
        cur: (&[f32], &[f32]),
        act: (&[f32], &[f32]),
        reason: u32,
        landed: bool,
    ) -> f32 {
        let (obs0, sig0) = prev;
        let (obs, sig) = cur;
        let dt = self.spec.dt;
        match *t {
            RewardTermSpec::Progress { .. } => {
                let phi0 = finite_or_zero(self.potential(sig0).unwrap_or(0.0));
                self.spec.gamma * self.potential(sig).unwrap_or(0.0) - phi0
            }
            RewardTermSpec::Fuel { .. } => -sig[u(SIG_MDOT)] / self.spec.mdot_max_kg_s * dt,
            RewardTermSpec::Attitude { .. } => -sig[u(SIG_TILT)] * sig[u(SIG_TILT)] * dt,
            RewardTermSpec::AngRate { .. } => -sig[u(SIG_RATE_T)] * sig[u(SIG_RATE_T)] * dt,
            RewardTermSpec::ActionRate { .. } => {
                let s: f32 = act
                    .0
                    .iter()
                    .zip(act.1)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                -s * dt
            }
            RewardTermSpec::Invalid { .. } => -(obs[u(OBS_INVALID)] - obs0[u(OBS_INVALID)]),
            RewardTermSpec::Touchdown {
                vz_mps,
                vh_mps,
                tilt_deg,
                rate_deg_s,
                offset_m,
                ..
            } => {
                let contact = sig[u(SIG_FIRST_CONTACT_T)] >= 0.0;
                let has_prop = sig[u(SIG_TD_PROP)] > 0.0;
                if !(contact && has_prop) {
                    return 0.0;
                }
                [
                    (sig[u(SIG_TD_VZ)].abs(), vz_mps),
                    (sig[u(SIG_TD_VH)], vh_mps),
                    (sig[u(SIG_TD_TILT)].to_degrees(), tilt_deg),
                    (sig[u(SIG_TD_RATE_T)].to_degrees(), rate_deg_s),
                    (sig[u(SIG_TD_OFFSET)], offset_m),
                ]
                .iter()
                .map(|&(x, tol)| (1.0 - x / tol).max(0.0))
                .product()
            }
            RewardTermSpec::Landed {
                prop_bonus,
                prop_ref_kg,
                ..
            } => {
                if landed {
                    1.0 + prop_bonus * (sig[u(SIG_PROP)] / prop_ref_kg).min(1.0)
                } else {
                    0.0
                }
            }
            RewardTermSpec::Crash { speed_coeff, .. } => {
                if matches!(reason, 3 | 4 | 5 | 7 | 8) {
                    let v = &sig[u(SIG_VEL)..u(SIG_VEL) + 3];
                    let speed = finite_or_zero((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                    -(1.0 + speed_coeff * speed)
                } else {
                    0.0
                }
            }
            RewardTermSpec::SettleTimeout { .. } => {
                if reason == 6 {
                    -1.0
                } else {
                    0.0
                }
            }
        }
    }
}

// ---------------------------------------------------------------- tests

#[test]
fn obs_scale_clip_and_nonfinite() {
    let (scale, clip) = (1e-3f32, 10.0f32);
    let spec = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 3, scale)],
        clip,
        1,
        0,
    );
    let Some(mut d) = Dev::new(spec) else { return };
    let mut r = Rows::zero();
    d.reset(&r, &[0; N]);
    let mut g = Gen(0x1234_5678);
    for e in 0..N {
        for k in 0..3 {
            *r.raw(e, OBS_POS + k) = g.range(-2.0e4, 2.0e4);
        }
    }
    let special = [
        [1000.0, -1.0e9, f32::NAN],
        [f32::INFINITY, f32::NEG_INFINITY, 1.0e38],
        [-0.0, f32::MIN_POSITIVE, 9999.0],
    ];
    for (e, v) in special.iter().enumerate() {
        for (k, &x) in v.iter().enumerate() {
            *r.raw(e, OBS_POS + k as u32) = x;
        }
    }
    d.eval(&r, &[0.0; N * PA]);
    let frame0: Vec<f32> = (0..3).map(|k| d.obs(0, k)).collect();
    assert_eq!(frame0, [1.0, -10.0, 0.0]);
    assert_eq!(d.obs(1, 0).to_bits(), 0.0f32.to_bits(), "+inf becomes 0");
    assert_eq!(d.obs(1, 2), clip);
    for e in 0..N {
        for k in 0..3 {
            let want = shape(r.raw[e * OD + u(OBS_POS) + k], scale, clip);
            let got = d.obs(e, k);
            // WGSL may flush an f32 subnormal result to zero (Decision 9);
            // the flushed value keeps its sign.
            let flushed = want.is_subnormal()
                && got == 0.0
                && got.is_sign_negative() == want.is_sign_negative();
            assert!(
                got.to_bits() == want.to_bits() || flushed,
                "env {e} col {k}: {got:e} vs {want:e}"
            );
        }
    }
}

#[test]
fn history_and_latency_deliver_ring_entries() {
    let spec = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 1, 1.0)],
        1.0e6,
        3,
        2,
    );
    let Some(mut d) = Dev::new(spec) else { return };
    let mut r = Rows::zero();
    // Latency 2 everywhere but in envs 0-2 (0, 1, and 7 clamped to 2).
    let lat: Vec<u32> = (0..N as u32)
        .map(|e| match e {
            0 => 0,
            1 => 1,
            2 => 7,
            _ => 2,
        })
        .collect();
    d.reset(&r, &lat);
    for e in 0..N {
        for j in 0..3 {
            assert_eq!(d.obs(e, j), 0.0, "reset fill, env {e} frame {j}");
        }
        assert_eq!(d.reward(e), 0.0);
        assert_eq!(d.word(e), 0);
    }
    for k in 1..=6 {
        for e in 0..N {
            *r.raw(e, OBS_POS) = k as f32;
        }
        d.eval(&r, &[0.0; N * PA]);
        for e in 0..N {
            let l = lat[e].min(2) as i32;
            for j in 0..3 {
                let want = (k - l - j as i32).max(0) as f32;
                assert_eq!(d.obs(e, j), want, "eval {k} env {e} frame {j}");
            }
        }
    }
}

#[test]
fn prev_action_and_action_mapping() {
    let spec = spec_with(vec![slot(ObsSource::PrevAction, 4, 1.0)], 10.0, 1, 0);
    let (cutoff, g) = (spec.action.engine_cutoff, spec.action.gimbal_rad);
    let Some(mut d) = Dev::new(spec) else { return };
    let r = Rows::zero();
    d.reset(&r, &[0; N]);
    let mut rng = Gen(99);
    let mut act: Vec<f32> = (0..N * PA).map(|_| rng.range(-1.5, 1.5)).collect();
    let special = [
        [0.5, 2.0, -0.3, f32::NAN],
        [-1.5, f32::INFINITY, f32::NEG_INFINITY, 0.0],
        [f32::NAN, 0.0, -0.0, 1.0e-30],
        [-0.9, 0.25, 1.0, -1.0e-30],
    ];
    for (e, a) in special.iter().enumerate() {
        act[e * PA..(e + 1) * PA].copy_from_slice(a);
    }
    d.eval(&r, &act);
    assert_eq!(
        (0..4).map(|k| d.obs(0, k)).collect::<Vec<_>>(),
        [0.5, 1.0, -0.3, 0.0]
    );
    let sim_act = d.sim.debug_read_actions().expect("sim actions");
    // The host's `ActionManager::process` and its `flag`.
    let flag = |v: f32, c: bool| {
        if v.is_nan() {
            f32::NAN
        } else if c {
            1.0
        } else {
            0.0
        }
    };
    for e in 0..N {
        let c: Vec<f32> = act[e * PA..(e + 1) * PA]
            .iter()
            .map(|p| p.clamp(-1.0, 1.0))
            .collect();
        let throttle = 0.5 * (c[0] + 1.0);
        let mut want = [0.0f32; AD];
        want[u(ACT_THROTTLE)] = throttle;
        want[u(ACT_ENGINE_ON)] = flag(throttle, throttle > cutoff);
        want[u(ACT_GIMBAL_PITCH)] = c[1] * g;
        want[u(ACT_GIMBAL_YAW)] = c[2] * g;
        want[u(ACT_GEAR)] = flag(c[3], c[3] > 0.0);
        for k in 0..AD {
            let got = sim_act[e * AD + k];
            if want[k].is_nan() {
                assert!(got.is_nan(), "env {e} slot {k}: {got} not NaN");
            } else {
                assert_eq!(got.to_bits(), want[k].to_bits(), "env {e} slot {k}");
            }
        }
        for k in 0..PA {
            assert_eq!(d.obs(e, k).to_bits(), shape(c[k], 1.0, 10.0).to_bits());
        }
    }
    assert_eq!(sim_act[u(ACT_THROTTLE)], 0.75);
    assert_eq!(sim_act[u(ACT_ENGINE_ON)], 1.0);
    assert_eq!(sim_act[u(ACT_GIMBAL_PITCH)], g);
    assert_eq!(sim_act[u(ACT_GIMBAL_YAW)], -0.3 * g);
    assert!(sim_act[u(ACT_GEAR)].is_nan());
}

/// The expected status word of a reason, landed verdict and contact bit.
fn word_of(reason: u32, landed: bool, contact: bool) -> u32 {
    let mut w = reason << WORD_REASON_SHIFT;
    if reason == 1 {
        w |= WORD_TRUNCATED;
    } else if reason != 0 {
        w |= WORD_TERMINATED;
    }
    if landed {
        w |= WORD_LANDED;
    }
    if contact {
        w |= WORD_CONTACT;
    }
    w
}

#[test]
fn termination_priority_and_word() {
    let spec = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 1, 1.0)],
        1.0,
        1,
        0,
    );
    let Some(mut d) = Dev::new(spec.clone()) else {
        return;
    };
    let alt0 = 1000.0f32;
    let mut r0 = Rows::zero();
    for e in 0..N {
        *r0.sig(e, SIG_ALT) = alt0;
        *r0.sig(e, SIG_FIRST_CONTACT_T) = -1.0;
    }
    d.reset(&r0, &[0; N]);
    let mut r = r0.clone();
    let settled = |r: &mut Rows, e: usize| {
        *r.sig(e, SIG_END_REASON) = 2.0;
        *r.sig(e, SIG_TILT) = 0.01;
        *r.sig(e, SIG_FOOT_OFFSET) = 5.0;
        *r.sig(e, SIG_TD_PROP) = 100.0;
    };
    // (env, expected reason, landed, contact)
    let mut want = vec![(0u32, false, false); N];
    *r.sig(0, SIG_MDOT) = f32::NAN;
    want[0] = (8, false, false);
    *r.raw(1, OBS_FLAGS) = FLAG_NONFINITE as f32;
    want[1] = (8, false, false);
    *r.sig(2, SIG_END_REASON) = 4.0;
    *r.sig(2, SIG_POS) = 5000.0;
    want[2] = (4, false, false);
    *r.sig(3, SIG_POS) = 5000.0;
    want[3] = (7, false, false);
    *r.sig(4, SIG_ALT) = alt0 + 1500.0;
    want[4] = (7, false, false);
    *r.sig(5, SIG_VEL + 2) = 60.0;
    want[5] = (7, false, false);
    settled(&mut r, 6);
    want[6] = (2, true, false);
    settled(&mut r, 7);
    *r.sig(7, SIG_TILT) = spec.term.landed_max_tilt_rad;
    want[7] = (2, false, false);
    settled(&mut r, 8);
    *r.raw(8, OBS_FLAGS) = FLAG_LEG_FAILED_0 as f32;
    want[8] = (2, false, false);
    settled(&mut r, 9);
    *r.sig(9, SIG_FOOT_OFFSET) = 10.5;
    want[9] = (2, false, false);
    settled(&mut r, 10);
    *r.sig(10, SIG_TD_PROP) = 0.0;
    want[10] = (2, false, false);
    *r.sig(11, SIG_FIRST_CONTACT_T) = 0.0;
    want[11] = (0, false, true);
    *r.sig(13, SIG_END_REASON) = 6.0;
    want[13] = (6, false, false);
    *r.sig(14, SIG_END_REASON) = 3.0;
    *r.sig(14, SIG_FIRST_CONTACT_T) = 2.0;
    want[14] = (3, false, true);
    // Code 1 is not a monitor reason; 2.5 rounds half away from zero.
    *r.sig(15, SIG_END_REASON) = 1.0;
    *r.sig(16, SIG_END_REASON) = 2.5;
    want[16] = (3, false, false);
    // NaN outranks the monitor reason; a monitor reason outranks OOB.
    *r.sig(17, SIG_END_REASON) = 5.0;
    *r.sig(17, SIG_T) = f32::INFINITY;
    want[17] = (8, false, false);
    settled(&mut r, 18);
    *r.sig(18, SIG_FIRST_CONTACT_T) = 1.0;
    *r.sig(18, SIG_VEL + 2) = 60.0;
    want[18] = (2, true, true);
    d.eval(&r, &[0.0; N * PA]);
    for (e, &(reason, landed, contact)) in want.iter().enumerate() {
        let w = d.word(e);
        assert_eq!(w, word_of(reason, landed, contact), "env {e}: word {w:#x}");
        // Decision 9: every word is a small integer, an f32 subnormal or
        // zero pattern that a float load or store could flush.
        assert!(w < 256, "env {e}");
        assert!(w == 0 || f32::from_bits(w).is_subnormal(), "env {e}");
    }
    assert_eq!(d.word(0) & !(WORD_REASON_MASK << WORD_REASON_SHIFT), 1);

    // Timeout: steps == max_steps truncates; NaN still outranks it.
    let mut s2 = spec;
    s2.term.max_steps = 2;
    d.set(s2);
    d.reset(&r0, &[0; N]);
    let mut r = r0.clone();
    d.eval(&r, &[0.0; N * PA]);
    for e in 0..N {
        assert_eq!(d.word(e), 0, "step 1, env {e}");
    }
    *r.sig(0, SIG_MDOT) = f32::NAN;
    *r.sig(1, SIG_POS + 1) = -4000.0;
    d.eval(&r, &[0.0; N * PA]);
    assert_eq!(d.word(0), word_of(8, false, false));
    assert_eq!(d.word(1), word_of(7, false, false));
    for e in 2..N {
        assert_eq!(
            d.word(e),
            WORD_TRUNCATED | (1 << WORD_REASON_SHIFT),
            "env {e}"
        );
        assert_eq!(d.word(e) & WORD_TERMINATED, 0);
    }
}

/// Every f32 within `k` ulps of `x`, in increasing order.
fn ulps_around(x: f32, k: u32) -> Vec<f32> {
    let mut lo = x;
    for _ in 0..k {
        lo = lo.next_down();
    }
    let mut v = vec![lo];
    for _ in 0..2 * k {
        let n = v.last().expect("non-empty").next_up();
        v.push(n);
    }
    v
}

/// Runs every probe (a function writing one env's rows) after a reset to
/// `alt0`, `N` at a time; returns `(reason, landed)` per probe.
fn run_probes(d: &mut Dev, alt0: f32, probes: &[Probe]) -> Vec<(u32, bool)> {
    let mut out = Vec::with_capacity(probes.len());
    for chunk in probes.chunks(N) {
        let mut r0 = Rows::zero();
        for e in 0..N {
            *r0.sig(e, SIG_ALT) = alt0;
            *r0.sig(e, SIG_FIRST_CONTACT_T) = -1.0;
        }
        d.reset(&r0, &[0; N]);
        let mut r = r0.clone();
        for (e, p) in chunk.iter().enumerate() {
            p(&mut r, e);
        }
        d.eval(&r, &[0.0; N * PA]);
        out.extend((0..chunk.len()).map(|e| (d.reason(e), d.landed(e))));
    }
    out
}

/// Distance in f32 ulps between two positive floats.
fn ulp_dist(a: f32, b: f32) -> u32 {
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn thresholds_match_host_f64_semantics() {
    let (oob_offset, climb, landed_off) = (2999.9f64, 49.95f64, 9.95f64);
    let mut spec = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 1, 1.0)],
        1.0,
        1,
        0,
    );
    spec.term.oob_offset_m = oob_offset;
    spec.term.oob_climb_mps = climb;
    spec.term.landed_max_offset_m = landed_off;
    let Some(mut d) = Dev::new(spec.clone()) else {
        return;
    };

    // Climb and landed offset: no square root, exact equality.
    let probes: Vec<Probe> = ulps_around(climb as f32, 8)
        .into_iter()
        .map(|v| Box::new(move |r: &mut Rows, e: usize| *r.sig(e, SIG_VEL + 2) = v) as Probe)
        .collect();
    let got = run_probes(&mut d, 0.0, &probes);
    for (v, (reason, _)) in ulps_around(climb as f32, 8).into_iter().zip(got) {
        let host = f64::from(v) > climb;
        assert_eq!(reason == 7, host, "climb {v}");
    }
    let offs = ulps_around(landed_off as f32, 8);
    let probes: Vec<Probe> = offs
        .iter()
        .map(|&v| {
            Box::new(move |r: &mut Rows, e: usize| {
                *r.sig(e, SIG_END_REASON) = 2.0;
                *r.sig(e, SIG_TD_PROP) = 1.0;
                *r.sig(e, SIG_FOOT_OFFSET) = v;
            }) as Probe
        })
        .collect();
    let got = run_probes(&mut d, 0.0, &probes);
    for (&v, (reason, landed)) in offs.iter().zip(got) {
        assert_eq!(reason, 2);
        assert_eq!(landed, f64::from(v) <= landed_off, "foot offset {v}");
    }

    // The altitude margin: the split m_hi + m_lo, exact equality.
    let mut alt_probes = 0;
    for m in [1000.1f64, 1000.0 + 2f64.powi(-20), 1000.0] {
        let m_hi = m as f32;
        let m_lo = (m - f64::from(m_hi)) as f32;
        if m != 1000.1 {
            assert_eq!(
                f64::from(m_hi) + f64::from(m_lo),
                m,
                "{m} must split exactly"
            );
        }
        let mut s = spec.clone();
        s.term.oob_alt_margin_m = m;
        d.set(s);
        for alt0 in [0.0f32, 3000.0, 4567.25] {
            let alts = ulps_around((f64::from(alt0) + m) as f32, 8);
            let probes: Vec<Probe> = alts
                .iter()
                .map(|&a| Box::new(move |r: &mut Rows, e: usize| *r.sig(e, SIG_ALT) = a) as Probe)
                .collect();
            let got = run_probes(&mut d, alt0, &probes);
            for (&a, (reason, _)) in alts.iter().zip(got) {
                let host = f64::from(a) > f64::from(alt0) + m;
                // The premise: the device's exact split and the host's
                // rounded f64 sum put every probe on the same side.
                let exact = (f64::from(a) - f64::from(alt0)) - f64::from(m_hi) > f64::from(m_lo);
                assert_eq!(exact, host, "premise: alt0 {alt0} m {m} alt {a}");
                assert_eq!(reason == 7, host, "alt0 {alt0} m {m} alt {a}");
                alt_probes += 1;
            }
        }
    }

    // The offset: one axis and the diagonal, ±40 ulps; equality outside
    // a ±4-ulp band around the limit (WGSL sqrt is not correctly rounded).
    let limit = f32_round_down(oob_offset);
    let mut probes: Vec<Probe> = Vec::new();
    let mut host_offsets = Vec::new();
    for v in ulps_around(oob_offset as f32, 40) {
        host_offsets.push(v.hypot(0.0));
        probes.push(Box::new(move |r: &mut Rows, e: usize| {
            *r.sig(e, SIG_POS) = v
        }));
        let x = (f64::from(v) / 2f64.sqrt()) as f32;
        host_offsets.push(x.hypot(x));
        probes.push(Box::new(move |r: &mut Rows, e: usize| {
            *r.sig(e, SIG_POS) = x;
            *r.sig(e, SIG_POS + 1) = -x;
        }));
    }
    let got = run_probes(&mut d, 0.0, &probes);
    let (mut in_band, mut in_band_disagree) = (0, 0);
    for (&h, (reason, _)) in host_offsets.iter().zip(got) {
        let host = f64::from(h) > oob_offset;
        if ulp_dist(h, limit) <= 4 {
            in_band += 1;
            in_band_disagree += usize::from((reason == 7) != host);
        } else {
            assert_eq!(reason == 7, host, "offset {h}");
        }
    }
    println!(
        "thresholds: {alt_probes} altitude probes exact; offset band: {in_band_disagree} of {in_band} in-band probes disagreed (informational)"
    );
}

/// Synthetic rows for the reward tests (`Gen` seeded by `seed`).
fn reward_rows(seed: u64, alt0: f32) -> Rows {
    let mut g = Gen(seed);
    let mut r = Rows::zero();
    for e in 0..N {
        *r.sig(e, SIG_POS) = g.range(-50.0, 50.0);
        *r.sig(e, SIG_POS + 1) = g.range(-50.0, 50.0);
        *r.sig(e, SIG_POS + 2) = g.range(0.0, 100.0);
        *r.sig(e, SIG_VEL) = g.range(-30.0, 30.0);
        *r.sig(e, SIG_VEL + 1) = g.range(-30.0, 30.0);
        *r.sig(e, SIG_VEL + 2) = g.range(-30.0, 5.0);
        *r.sig(e, SIG_TILT) = g.range(0.0, 0.2);
        *r.sig(e, SIG_RATE_T) = g.range(0.0, 0.5);
        *r.sig(e, SIG_ALT) = alt0;
        *r.sig(e, SIG_FOOT_ALT) = g.range(-1.0, 100.0);
        *r.sig(e, SIG_FOOT_OFFSET) = g.range(0.0, 20.0);
        *r.sig(e, SIG_PROP) = g.range(-10.0, 2000.0);
        *r.sig(e, SIG_MDOT) = g.range(0.0, 300.0);
        *r.sig(e, SIG_END_REASON) = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 2.0][e % 8];
        *r.sig(e, SIG_FIRST_CONTACT_T) = if e % 2 == 0 { 1.0 } else { -1.0 };
        *r.sig(e, SIG_TD_VZ) = g.range(-3.0, 0.0);
        *r.sig(e, SIG_TD_VH) = g.range(0.0, 1.0);
        *r.sig(e, SIG_TD_TILT) = g.range(0.0, 0.05);
        *r.sig(e, SIG_TD_RATE_T) = g.range(0.0, 0.05);
        *r.sig(e, SIG_TD_OFFSET) = g.range(0.0, 3.0);
        *r.sig(e, SIG_TD_PROP) = if e % 3 == 0 { 0.0 } else { 100.0 };
        *r.sig(e, SIG_T) = g.range(2.0, 50.0);
        *r.raw(e, OBS_INVALID) = (e % 5) as f32 + g.range(0.0, 3.0).floor();
    }
    r
}

/// The host's termination verdict for the reward rows (no OOB, no timeout).
fn host_outcome(sig: &[f32], max_tilt: f32, max_off: f64) -> (u32, bool) {
    if sig.iter().any(|v| !v.is_finite()) {
        return (8, false);
    }
    let code = sig[u(SIG_END_REASON)];
    let reason = if (2.0..=6.0).contains(&code) {
        code.round() as u32
    } else {
        0
    };
    let landed = reason == 2
        && sig[u(SIG_TILT)] < max_tilt
        && f64::from(sig[u(SIG_FOOT_OFFSET)]) <= max_off
        && sig[u(SIG_TD_PROP)] > 0.0;
    (reason, landed)
}

#[test]
fn reward_terms_closed_form() {
    let base = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 1, 1.0)],
        1.0,
        1,
        0,
    );
    let Some(mut d) = Dev::new(base.clone()) else {
        return;
    };
    let alt0 = 1000.0f32;
    let r0 = reward_rows(11, alt0);
    let mut r1 = reward_rows(23, alt0);
    // A non-finite signal: NonFinite, and a non-finite fuel term pays 0.
    *r1.sig(N - 1, SIG_MDOT) = f32::INFINITY;
    let mut g = Gen(5);
    let act: Vec<f32> = (0..N * PA).map(|_| g.range(-1.2, 1.2)).collect();
    let zero = [0.0f32; PA];
    let mut worst = 0.0f32;
    let mut nonzero = 0;
    for t in all_terms(2.0) {
        let mut s = base.clone();
        s.reward.terms = vec![t];
        let rs = s.reward.clone();
        let (max_tilt, max_off) = (s.term.landed_max_tilt_rad, s.term.landed_max_offset_m);
        d.set(s);
        d.reset(&r0, &[0; N]);
        d.eval(&r1, &act);
        let host = HostReward { spec: &rs };
        let name = format!("{t:?}");
        let name = &name[..name.find(' ').unwrap_or(name.len())];
        for e in 0..N {
            let o0 = &r0.raw[e * OD..(e + 1) * OD];
            let g0 = &r0.sig[e * SD..(e + 1) * SD];
            let o1 = &r1.raw[e * OD..(e + 1) * OD];
            let g1 = &r1.sig[e * SD..(e + 1) * SD];
            let (reason, landed) = host_outcome(g1, max_tilt, max_off);
            assert_eq!(d.reason(e), reason, "{name} env {e}");
            let clipped: Vec<f32> = act[e * PA..(e + 1) * PA]
                .iter()
                .map(|a| a.clamp(-1.0, 1.0))
                .collect();
            let v = host.value(&t, (o0, g0), (o1, g1), (&clipped, &zero), reason, landed);
            let want = finite_or_zero(finite_or_zero(t.weight() * v));
            let got = d.reward(e);
            let err = (got - want).abs() / want.abs().max(1.0);
            assert!(err <= 1e-6, "{name} env {e}: got {got}, want {want}");
            worst = worst.max(err);
            nonzero += usize::from(want != 0.0);
        }
        if let RewardTermSpec::Fuel { .. } = t {
            assert_eq!(d.reward(N - 1), 0.0, "non-finite fuel term");
        }
        let mut sums = vec![0.0f64; N];
        let ids: Vec<u32> = (0..N as u32).collect();
        d.sim.task_episode_sums(&ids, &mut sums).expect("sums");
        for e in 0..N {
            assert_eq!(sums[e], f64::from(d.reward(e)), "{name} sum env {e}");
        }
    }
    assert!(nonzero > 5 * N, "too few non-zero terms: {nonzero}");
    println!("reward_terms_closed_form: worst relative error {worst:.3e}");
}

#[test]
fn term_sums_are_compensated() {
    let mut spec = spec_with(
        vec![slot(ObsSource::Raw { column: OBS_POS }, 1, 1.0)],
        1.0,
        1,
        0,
    );
    spec.reward = RewardSpec {
        gamma: 1.0,
        dt: 1.0,
        mdot_max_kg_s: 1.0,
        thrust_vac_n: 1.0,
        dry_mass_kg: 1.0,
        terms: vec![RewardTermSpec::Fuel { weight: 1.0 }],
    };
    let Some(mut d) = Dev::new(spec) else { return };
    let mut r = Rows::zero();
    d.reset(&r, &[0; N]);
    let vals: Vec<f32> = (0..N).map(|e| 1e-3 * (1.0 + e as f32 / 64.0)).collect();
    for (e, &v) in vals.iter().enumerate() {
        *r.sig(e, SIG_MDOT) = -v;
    }
    let steps = 10_000;
    for _ in 0..steps {
        d.eval(&r, &[0.0; N * PA]);
    }
    let ids: Vec<u32> = (0..N as u32).collect();
    let mut sums = vec![0.0f64; N];
    d.sim.task_episode_sums(&ids, &mut sums).expect("sums");
    let mut worst = 0.0f64;
    for (e, &v) in vals.iter().enumerate() {
        assert_eq!(d.reward(e), v);
        let want = f64::from(steps) * f64::from(v);
        let rel = (sums[e] - want).abs() / want;
        worst = worst.max(rel);
        assert!(rel <= 1e-9, "env {e}: {} vs {want} ({rel:e})", sums[e]);
    }
    // Subsets, in any order, and an empty set.
    let mut two = [0.0f64; 2];
    d.sim.task_episode_sums(&[5, 1], &mut two).expect("subset");
    assert_eq!(two, [sums[5], sums[1]]);
    d.sim.task_episode_sums(&[], &mut []).expect("empty");
    println!("term_sums_are_compensated: worst relative error {worst:.3e} after {steps} steps");
}

#[test]
fn task_rows_are_deterministic() {
    let mut spec = spec_with(
        vec![
            slot(ObsSource::Raw { column: OBS_POS }, 3, 1e-3),
            slot(ObsSource::Raw { column: OBS_VEL }, 3, 1e-2),
            slot(ObsSource::PrevAction, 4, 1.0),
            slot(ObsSource::TimeSinceContact, 1, 0.1),
        ],
        5.0,
        2,
        1,
    );
    spec.reward = reward(all_terms(1.0));
    let Some(mut d) = Dev::new(spec) else { return };
    let r0 = reward_rows(3, 1000.0);
    let r1 = reward_rows(4, 1000.0);
    let mut g = Gen(77);
    let act: Vec<f32> = (0..N * PA).map(|_| g.range(-1.2, 1.2)).collect();
    let lat: Vec<u32> = (0..N as u32).map(|e| e % 2).collect();
    let mut runs = Vec::new();
    for _ in 0..2 {
        d.reset(&r0, &lat);
        let reset_rows = d.rows.clone();
        d.eval(&r1, &act);
        d.eval(&r0, &act);
        runs.push((reset_rows, d.rows.clone()));
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn task_step_and_reset_on_the_physics() {
    // Every raw column, unscaled: the device obs must equal the raw rows.
    let mut spec = spec_with(
        vec![slot(ObsSource::Raw { column: 0 }, OBS_DIM, 1.0)],
        1.0e30,
        1,
        0,
    );
    spec.reward = reward(vec![RewardTermSpec::Fuel { weight: 1.0 }]);
    let Some(mut d) = Dev::new(spec.clone()) else {
        return;
    };
    let cfg = common::booster();
    let ids: Vec<u32> = (0..N as u32).collect();
    let inits: Vec<EnvInit> = ids
        .iter()
        .map(|&i| {
            let (ic, params) = sample_init(&cfg, key_from_seed(41 + u64::from(i)), i, 1);
            EnvInit {
                ic,
                params,
                seed: 41 + u64::from(i),
            }
        })
        .collect();
    let w = u(spec.out_dim());
    let mut rows_k = vec![0u32; N * w];
    d.sim
        .task_reset(&ids, &inits, &[0; N], &mut rows_k)
        .expect("task reset");
    let mut raw = vec![0.0f32; N * OD];
    let mut sig = vec![0.0f32; N * SD];
    d.sim.read_outputs(&mut raw, &mut sig).expect("read");
    for e in 0..N {
        for k in 0..OD {
            assert_eq!(
                rows_k[e * w + k],
                raw[e * OD + k].to_bits(),
                "reset env {e} col {k}"
            );
        }
    }
    let act: Vec<f32> = (0..N).flat_map(|_| [0.6f32, 0.1, -0.1, 1.0]).collect();
    let mut rows = vec![0u32; N * w];
    for step in 0..5 {
        d.sim.task_step(&act, 10, &mut rows).expect("task step");
        d.sim.read_outputs(&mut raw, &mut sig).expect("read");
        for e in 0..N {
            for k in 0..OD {
                assert_eq!(
                    rows[e * w + k],
                    raw[e * OD + k].to_bits(),
                    "step {step} env {e} col {k}"
                );
            }
            let fuel = finite_or_zero(
                -sig[e * SD + u(SIG_MDOT)] / spec.reward.mdot_max_kg_s * spec.reward.dt,
            );
            let got = f32::from_bits(rows[e * w + OD]);
            assert!(
                (got - fuel).abs() <= 1e-6 * fuel.abs().max(1.0),
                "step {step} env {e}"
            );
        }
    }
    // A partial reset: only the listed rows come back, in id order.
    let some = [3u32, 9, 40];
    let some_inits: Vec<EnvInit> = some.iter().map(|&i| inits[u(i)].clone()).collect();
    let mut rows_k = vec![0u32; some.len() * w];
    d.sim
        .task_reset(&some, &some_inits, &[0; 3], &mut rows_k)
        .expect("partial reset");
    d.sim.read_outputs(&mut raw, &mut sig).expect("read");
    for (j, &id) in some.iter().enumerate() {
        for k in 0..OD {
            assert_eq!(rows_k[j * w + k], raw[u(id) * OD + k].to_bits());
        }
        assert_eq!(rows_k[j * w + OD], 0, "reset reward");
    }
}
