//! Device task spec (Piano 5b-perf Task 4), CPU only: validation names the
//! bad field, the f64 → f32 threshold rounding is exact, and the CPU
//! backend refuses a device task.

use orb_lab_gpu::layout::{OBS_POS, OBS_Q, OBS_VEL};
use orb_lab_gpu::task::{
    ActionSpec, DeviceTaskSpec, ObsSlotSpec, ObsSource, ObsSpec, RewardSpec, RewardTermSpec,
    TermSpec, f32_round_down,
};
use orb_lab_gpu::{Backend, BatchConfig, BatchError, BatchSim};

fn slot(source: ObsSource, len: u32, scale: f32) -> ObsSlotSpec {
    ObsSlotSpec { source, len, scale }
}

/// A valid spec: three raw slots, the previous action and the time since
/// contact; progress and fuel terms.
fn spec() -> DeviceTaskSpec {
    DeviceTaskSpec {
        obs: ObsSpec {
            slots: vec![
                slot(ObsSource::Raw { column: OBS_POS }, 3, 1e-3),
                slot(ObsSource::Raw { column: OBS_VEL }, 3, 1e-2),
                slot(ObsSource::Raw { column: OBS_Q }, 4, 1.0),
                slot(ObsSource::PrevAction, 4, 1.0),
                slot(ObsSource::TimeSinceContact, 1, 0.1),
            ],
            clip: 10.0,
            history: 2,
            latency_max: 1,
        },
        action: ActionSpec {
            engine_cutoff: 0.05,
            gimbal_rad: 0.1,
        },
        reward: RewardSpec {
            gamma: 0.99,
            dt: 0.02,
            mdot_max_kg_s: 300.0,
            thrust_vac_n: 9.0e5,
            dry_mass_kg: 25_000.0,
            terms: vec![
                RewardTermSpec::Progress {
                    weight: 1.0,
                    offset_scale_m: 100.0,
                    vel_scale_mps: 50.0,
                    a_ref_frac: 0.7,
                    v_td_mps: 2.0,
                    v_max_mps: 80.0,
                },
                RewardTermSpec::Fuel { weight: 0.1 },
            ],
        },
        term: TermSpec {
            max_steps: 6000,
            oob_offset_m: 3000.0,
            oob_alt_margin_m: 1000.0,
            oob_climb_mps: 50.0,
            landed_max_tilt_rad: 5f64.to_radians() as f32,
            landed_max_offset_m: 10.0,
        },
    }
}

fn assert_names(s: &DeviceTaskSpec, field: &str) {
    match s.validate() {
        Err(BatchError::InvalidConfig(m)) => assert!(m.contains(field), "{field}: {m}"),
        other => panic!("{field}: expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn validate_names_the_bad_field() {
    let ok = spec();
    ok.validate().expect("valid spec");
    assert_eq!(ok.obs_dim(), 15 * 2);
    assert_eq!(ok.out_dim(), 32);
    assert_eq!(ok.n_terms(), 2);

    let mut s = spec();
    s.obs.clip = 0.0;
    assert_names(&s, "obs.clip");
    s.obs.clip = f32::NAN;
    assert_names(&s, "obs.clip");
    s.obs.clip = f32::INFINITY;
    assert_names(&s, "obs.clip");

    let mut s = spec();
    s.obs.history = 0;
    assert_names(&s, "obs.history");

    let mut s = spec();
    s.obs.slots[2].scale = f32::NAN;
    assert_names(&s, "obs.slots[2].scale");

    let mut s = spec();
    s.obs.slots[0] = slot(ObsSource::Raw { column: 30 }, 3, 1.0);
    assert_names(&s, "obs.slots[0].column");

    let mut s = spec();
    s.obs.slots[3].len = 3;
    assert_names(&s, "obs.slots[3].len");

    let mut s = spec();
    s.obs.slots.clear();
    assert_names(&s, "obs.slots");

    let mut s = spec();
    s.reward.terms = vec![RewardTermSpec::Fuel { weight: 1.0 }; 17];
    assert_names(&s, "reward.terms");

    let mut s = spec();
    s.reward.terms[1] = RewardTermSpec::Fuel {
        weight: f32::INFINITY,
    };
    assert_names(&s, "reward.terms[1].weight");

    // 15-float frames: (history + latency_max)·15 = 1035 > 1024.
    let mut s = spec();
    s.obs.history = 60;
    s.obs.latency_max = 9;
    assert_names(&s, "obs.ring");
    s.obs.latency_max = 8;
    s.validate().expect("1020 ring words are allowed");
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

#[test]
fn f32_round_down_matches_f64_comparison() {
    for t in [3000.0f64, 2999.9, 1000.1, 10.0, 0.1] {
        let r = f32_round_down(t);
        assert!(f64::from(r) <= t, "{t}: {r} above");
        assert!(f64::from(r.next_up()) > t, "{t}: {r} not the largest");
        for x in ulps_around(t as f32, 4) {
            assert_eq!(f64::from(x) > t, x > r, "{t}: x = {x} (>)");
            assert_eq!(f64::from(x) <= t, x <= r, "{t}: x = {x} (<=)");
        }
    }
    assert!(f32_round_down(f64::NAN).is_nan());
    assert_eq!(f32_round_down(1e300), f32::MAX);
}

#[test]
fn device_task_on_cpu_is_unsupported() {
    let cfg = BatchConfig::booster_default().expect("booster");
    let mut sim = BatchSim::new(&cfg, 4, Backend::Cpu).expect("cpu sim");
    match sim.enable_device_task(&spec()) {
        Err(BatchError::Unsupported(m)) => {
            assert!(m.contains("device task needs the gpu backend"), "{m}")
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    assert!(!sim.has_device_task());
    let not_enabled = Err(BatchError::InvalidConfig("device task not enabled".into()));
    let mut rows = vec![0u32; 4 * 32];
    assert_eq!(sim.task_step(&[0.0; 16], 1, &mut rows), not_enabled);
    assert_eq!(sim.task_episode_sums(&[0], &mut [0.0; 2]), not_enabled);
    assert_eq!(sim.task_reset(&[], &[], &[], &mut []), not_enabled);
}
