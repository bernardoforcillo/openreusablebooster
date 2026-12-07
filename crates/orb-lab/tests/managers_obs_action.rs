use orb_lab::action::{ActionManager, POLICY_ACT_DIM};
use orb_lab::config::{ObsTerm, TaskConfig};
use orb_lab::obs::{ObsInput, ObservationManager};
use orb_lab_gpu::layout;

// The layout constants are u32; the tests index slices with them.
const OBS_DIM: usize = layout::OBS_DIM as usize;
const OBS_POS: usize = layout::OBS_POS as usize;
const SIG_DIM: usize = layout::SIG_DIM as usize;
const SIG_FIRST_CONTACT_T: usize = layout::SIG_FIRST_CONTACT_T as usize;
const SIG_T: usize = layout::SIG_T as usize;

fn task(name: &str) -> TaskConfig {
    TaskConfig::builtin(name).unwrap()
}

fn mgr(name: &str, n: usize) -> ObservationManager {
    ObservationManager::new(&task(name).observations, n).unwrap()
}

/// Raw row whose pos.x carries `v` (Pos has scale 1e-3), other entries zero.
fn raw_with_x(n: usize, v: f32) -> Vec<f32> {
    let mut r = vec![0.0; n * OBS_DIM];
    for e in 0..n {
        r[e * OBS_DIM + OBS_POS] = v;
    }
    r
}

fn sig_default(n: usize) -> Vec<f32> {
    let mut s = vec![0.0; n * SIG_DIM];
    for e in 0..n {
        s[e * SIG_DIM + SIG_FIRST_CONTACT_T] = -1.0;
    }
    s
}

fn push(m: &mut ObservationManager, raw: &[f32], sig: &[f32], fill: &[u8], out: &mut [f32]) {
    let n = fill.len();
    let prev = vec![0.0; n * 4];
    m.update(
        ObsInput {
            raw,
            sig,
            prev_action: &prev,
            fill,
        },
        out,
    )
    .unwrap();
}

#[test]
fn layout_of_landing_v0() {
    let m = mgr("Landing-v0", 1);
    let l = m.layout();
    assert_eq!(l.frame_dim, 32);
    assert_eq!(l.obs_dim(), 32);
    let p = l.slot(ObsTerm::Pos).unwrap();
    assert_eq!((p.offset, p.len, p.scale), (0, 3, 1e-3));
    assert_eq!(l.slot(ObsTerm::PrevAction).unwrap().offset, 28);
    assert!(l.slot(ObsTerm::Alt).is_none());
    assert_eq!(mgr("Landing-Hard-v0", 1).layout().obs_dim(), 96);
}

#[test]
fn terms_are_scaled_and_clipped() {
    let mut m = mgr("Landing-v0", 1);
    let mut raw = vec![0.0; OBS_DIM];
    raw[OBS_POS] = 2000.0;
    raw[OBS_POS + 2] = 50000.0;
    let mut sig = sig_default(1);
    sig[SIG_T] = 12.0;
    sig[SIG_FIRST_CONTACT_T] = 2.0;
    let mut out = vec![0.0; 32];
    push(&mut m, &raw, &sig, &[1], &mut out);
    assert_eq!(&out[0..3], &[2.0, 0.0, 10.0]);
    let tsc = m.layout().slot(ObsTerm::TimeSinceContact).unwrap().offset;
    assert!((out[tsc] - 10.0 * 0.0667).abs() < 1e-5);
    sig[SIG_FIRST_CONTACT_T] = -1.0;
    push(&mut m, &raw, &sig, &[0], &mut out);
    assert_eq!(out[tsc], 0.0);
}

#[test]
fn history_is_newest_first_and_filled_on_reset() {
    let mut m = mgr("Landing-Hard-v0", 1);
    let sig = sig_default(1);
    let mut out = vec![0.0; 96];
    for (v, fill) in [(1000.0, 1u8), (2000.0, 0), (3000.0, 0)] {
        push(&mut m, &raw_with_x(1, v), &sig, &[fill], &mut out);
    }
    close(&[out[0], out[32], out[64]], &[3.0, 2.0, 1.0]);
    push(&mut m, &raw_with_x(1, 9000.0), &sig, &[1], &mut out);
    close(&[out[0], out[32], out[64]], &[9.0, 9.0, 9.0]);
}

#[test]
fn latency_delays_the_delivered_frame() {
    let mut m = mgr("Landing-Hard-v0", 1);
    m.set_latency(0, 2);
    let sig = sig_default(1);
    let mut out = vec![0.0; 96];
    for v in 1..=5 {
        push(
            &mut m,
            &raw_with_x(1, v as f32 * 1000.0),
            &sig,
            &[(v == 1) as u8],
            &mut out,
        );
    }
    close(&out[0..1], &[3.0]);
    close(&out[32..33], &[2.0]);
    m.set_latency(0, 99);
    push(&mut m, &raw_with_x(1, 6000.0), &sig, &[0], &mut out);
    close(&out[0..1], &[4.0]); // clamped to latency_max_steps = 2
}

#[test]
fn nonfinite_raw_obs_become_zero() {
    let mut m = mgr("Landing-v0", 1);
    let mut raw = vec![0.0; OBS_DIM];
    raw[OBS_POS] = f32::NAN;
    raw[OBS_POS + 1] = f32::INFINITY;
    raw[OBS_POS + 2] = 1000.0;
    let mut out = vec![9.0; 32];
    push(&mut m, &raw, &sig_default(1), &[1], &mut out);
    assert_eq!(&out[0..3], &[0.0, 0.0, 1.0]);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn update_rows_touches_only_listed_rows() {
    let n = 3;
    let mut m = mgr("Landing-v0", n);
    let mut out = vec![-7.0; n * 32];
    let raw = raw_with_x(1, 4000.0);
    let sig = sig_default(1);
    let prev = vec![0.0; 4];
    m.update_rows(
        &[1],
        ObsInput {
            raw: &raw,
            sig: &sig,
            prev_action: &prev,
            fill: &[],
        },
        &mut out,
    )
    .unwrap();
    assert!(out[0..32].iter().all(|&v| v == -7.0));
    assert!(out[64..96].iter().all(|&v| v == -7.0));
    assert_eq!(out[32], 4.0);
}

fn actions(n: usize) -> ActionManager {
    let cfg = task("Landing-v0").actions;
    ActionManager::new(&cfg, n, 5f32.to_radians()).unwrap()
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-6, "{a:?} vs {b:?}");
    }
}

#[test]
fn actions_map_onto_sim_slots() {
    let mut a = actions(1);
    assert_eq!(a.act_dim(), POLICY_ACT_DIM);
    let mut sim = [0.0f32; 5];
    a.process(&[1.0, 1.0, -1.0, 0.3], &mut sim).unwrap();
    close(&sim, &[1.0, 1.0, 0.0872665, -0.0872665, 1.0]);
    a.process(&[-1.0, 2.0, 0.0, -0.1], &mut sim).unwrap();
    close(&sim, &[0.0, 0.0, 0.0872665, 0.0, 0.0]);
    a.process(&[-0.95, 0.0, 0.0, 0.0], &mut sim).unwrap();
    assert!((sim[1] - 0.025).abs() < 1e-6);
    assert_eq!(sim[0], 0.0);
    assert!(a.process(&[0.0; 3], &mut sim).is_err());
}

#[test]
fn nonfinite_policy_values_reach_the_sanitizer() {
    let mut a = actions(1);
    let mut sim = [0.0f32; 5];
    a.process(&[f32::NAN, f32::INFINITY, 0.0, f32::NAN], &mut sim)
        .unwrap();
    assert!(sim[0].is_nan() && sim[1].is_nan() && sim[4].is_nan());
    assert!((sim[2] - 0.0872665).abs() < 1e-6);
    assert!(a.current()[0].is_nan());
}

#[test]
fn prev_and_current_track_steps_and_reset() {
    let mut a = actions(2);
    let mut sim = [0.0f32; 10];
    let p1 = [0.5, 0.1, 0.2, 0.3, -0.5, -0.1, -0.2, -0.3];
    let p2 = [0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4];
    a.process(&p1, &mut sim).unwrap();
    a.process(&p2, &mut sim).unwrap();
    assert_eq!(a.prev(), &p1);
    assert_eq!(a.current(), &p2);
    let mut m = mgr("Landing-v0", 2);
    let raw = vec![0.0; 2 * OBS_DIM];
    let sig = sig_default(2);
    let mut out = vec![0.0; 64];
    m.update(
        ObsInput {
            raw: &raw,
            sig: &sig,
            prev_action: a.current(),
            fill: &[1, 1],
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(&out[28..32], &p2[0..4]);
    a.reset_rows(&[0]);
    assert_eq!(&a.current()[0..4], &[0.0; 4]);
    assert_eq!(&a.prev()[0..4], &[0.0; 4]);
    assert_eq!(&a.current()[4..8], &p2[4..8]);
}
