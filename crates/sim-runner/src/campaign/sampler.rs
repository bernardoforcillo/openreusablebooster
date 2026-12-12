//! Per-run sampling of the campaign envelope (Decision 7) and of the
//! injected fault (Decision 9).

use crate::campaign::ballistic::{Ballistic, BallisticResult};
use crate::campaign::config::{CampaignConfig, DISPERSION_SEED_ID, run_seed};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sim_core::scenario::Scenario;
use sim_models::faults::{FaultSpec, SensorId};
use std::f64::consts::TAU;

/// Maximum secant iterations of the impact-point aiming.
const AIM_MAX_ITER: usize = 8;
/// Aiming tolerance on the impact point, m.
const AIM_TOL_M: f64 = 1.0;
/// Redraws of an infeasible extraction before keeping the last one.
const MAX_REDRAWS: u32 = 100;

/// One sampled run of a campaign.
#[derive(Clone, Debug)]
pub struct RunSpec {
    pub index: u64,
    /// `run_seed(campaign_seed, index)`, also the scenario seed.
    pub seed: u64,
    pub scenario: Scenario,
    /// The injected fault (also in `scenario.faults`), if any.
    pub fault: Option<FaultSpec>,
    /// Extractions discarded because the ignition logic of the flight
    /// software would not find an instant with enough propellant.
    pub rejected_draws: u32,
}

fn uniform(rng: &mut ChaCha8Rng, r: [f64; 2]) -> f64 {
    r[0] + (r[1] - r[0]) * rng.random::<f64>()
}

/// Point uniform in the disk of radius `radius` centred at the origin.
fn in_disk(rng: &mut ChaCha8Rng, radius: f64) -> [f64; 2] {
    let r = radius * rng.random::<f64>().sqrt();
    let th = TAU * rng.random::<f64>();
    [r * th.cos(), r * th.sin()]
}

/// Horizontal speed along `dir` (unit, E/N) such that the fall from `alt`
/// lands `dist` metres away along `dir`: secant method, at most
/// `AIM_MAX_ITER` iterations, tolerance `AIM_TOL_M`.
fn aim_speed(b: &Ballistic, alt: f64, descent: f64, prop: f64, dir: [f64; 2], dist: f64) -> f64 {
    if dist <= 0.0 {
        return 0.0;
    }
    let residual = |s: f64| -> (f64, BallisticResult) {
        let r = b.fall(alt, [s * dir[0], s * dir[1], -descent], prop, false);
        (r.impact_en[0] * dir[0] + r.impact_en[1] * dir[1] - dist, r)
    };
    let (mut s0, (mut f0, r0)) = (0.0, residual(0.0));
    // First guess: no horizontal drag.
    let mut s1 = dist / r0.t_fall;
    let mut f1 = residual(s1).0;
    for _ in 0..AIM_MAX_ITER {
        if f1.abs() < AIM_TOL_M || f1 == f0 || !f1.is_finite() {
            break;
        }
        let s2 = s1 - f1 * (s1 - s0) / (f1 - f0);
        (s0, f0) = (s1, f1);
        s1 = s2;
        f1 = residual(s1).0;
    }
    s1
}

/// Fault of a run: type uniform among the 7 kinds, onset uniform in
/// `[onset_min_s, t_ign_pred + onset_after_ignition_s]` (radar: not before
/// `t_below_radar`), factor uniform in the configured range.
fn draw_fault(
    rng: &mut ChaCha8Rng,
    cfg: &CampaignConfig,
    duration_s: f64,
    fall: &BallisticResult,
) -> FaultSpec {
    let f = &cfg.faults;
    let kind = rng.random_range(0..7u32);
    let sensor = match kind % 3 {
        0 => SensorId::Imu,
        1 => SensorId::Gnss,
        _ => SensorId::Radar,
    };
    let mut lo = f.onset_min_s;
    if kind < 6 && sensor == SensorId::Radar {
        lo = lo.max(fall.t_below_radar);
    }
    // Without a predicted ignition (infeasible draw kept after the last
    // redraw) the window ends at the impact.
    let t_ign = if fall.t_ign_pred.is_finite() {
        fall.t_ign_pred
    } else {
        fall.t_fall
    };
    let hi = (t_ign + f.onset_after_ignition_s).max(lo);
    let onset_s = uniform(rng, [lo, hi]).min(duration_s);
    match kind {
        0..=2 => FaultSpec::SensorStuck { sensor, onset_s },
        3..=5 => {
            let range = match sensor {
                SensorId::Imu => f.imu_noise_factor,
                SensorId::Gnss => f.gnss_noise_factor,
                SensorId::Radar => f.radar_noise_factor,
            };
            FaultSpec::SensorNoise {
                sensor,
                onset_s,
                factor: uniform(rng, range),
            }
        }
        _ => FaultSpec::ThrustLoss {
            onset_s,
            factor: uniform(rng, f.thrust_factor),
        },
    }
}

/// One complete extraction; the flag is `ign_feasible`.
fn draw(
    rng: &mut ChaCha8Rng,
    cfg: &CampaignConfig,
    base: &Scenario,
    b: &Ballistic,
) -> (Scenario, Option<FaultSpec>, bool) {
    let e = &cfg.envelope;
    // 1. Altitude, descent speed, propellant.
    let alt = uniform(rng, e.alt_m);
    let descent = uniform(rng, e.descent_mps);
    let prop = e.prop_base_kg + uniform(rng, e.prop_margin_frac) * b.params().dry_mass;
    // 2. Initial offset and aim point, both uniform in their disk.
    let offset = in_disk(rng, e.offset_radius_m);
    let iip = in_disk(rng, e.iip_error_radius_m);
    // 3. Horizontal velocity towards the aim point.
    let to_iip = [iip[0] - offset[0], iip[1] - offset[1]];
    let dist = to_iip[0].hypot(to_iip[1]);
    let dir = if dist > 0.0 {
        [to_iip[0] / dist, to_iip[1] / dist]
    } else {
        [0.0, 0.0]
    };
    let s = aim_speed(b, alt, descent, prop, dir, dist);
    let vel = [s * dir[0], s * dir[1], -descent];
    let fall = b.fall(alt, vel, prop, true);
    // 4. Tilt: nose along -v plus a jitter uniform in a disk, total limited
    //    to tilt_max_deg. Components (E, N) in degrees.
    let jitter = in_disk(rng, e.tilt_jitter_deg);
    let vh = vel[0].hypot(vel[1]);
    let theta_v = vh.atan2(descent).to_degrees();
    let away = if vh > 0.0 {
        [-vel[0] / vh, -vel[1] / vh]
    } else {
        [0.0, 0.0]
    };
    let tilt_en = [theta_v * away[0] + jitter[0], theta_v * away[1] + jitter[1]];
    let tilt_deg = tilt_en[0].hypot(tilt_en[1]).min(e.tilt_max_deg);
    // Azimuth from north towards east, where the nose points.
    let tilt_azimuth_deg = tilt_en[0].atan2(tilt_en[1]).to_degrees();
    // 5. Transverse angular rate.
    let w = [-e.omega_max_deg_s, e.omega_max_deg_s];
    let omega_y = uniform(rng, w).to_radians();
    let omega_z = uniform(rng, w).to_radians();
    // 6. Fault.
    let fault = (rng.random::<f64>() < cfg.fault_fraction)
        .then(|| draw_fault(rng, cfg, base.duration_s, &fall));

    let mut sc = base.clone();
    sc.initial.alt_m = alt;
    sc.initial.vel_enu_mps = vel;
    sc.initial.tilt_deg = tilt_deg;
    sc.initial.tilt_azimuth_deg = tilt_azimuth_deg;
    sc.initial.prop_mass_kg = prop;
    sc.initial.omega_b = [0.0, omega_y, omega_z];
    sc.initial.offset_en_m = offset;
    sc.faults = fault.iter().cloned().collect();
    (sc, fault, fall.ign_feasible)
}

/// Samples run `i` of the campaign from
/// `ChaCha8Rng::seed_from_u64(run_seed ^ DISPERSION_SEED_ID)`. An infeasible
/// extraction (`!ign_feasible`) is redrawn from the same generator, at most
/// `MAX_REDRAWS` times; then the last one is kept.
pub fn sample_run(cfg: &CampaignConfig, base: &Scenario, ballistic: &Ballistic, i: u64) -> RunSpec {
    let seed = run_seed(cfg.seed, i);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ DISPERSION_SEED_ID);
    let mut rejected_draws = 0;
    loop {
        let (mut scenario, fault, feasible) = draw(&mut rng, cfg, base, ballistic);
        if feasible || rejected_draws == MAX_REDRAWS {
            scenario.name = format!("{}-{i:04}", cfg.name);
            scenario.seed = seed;
            return RunSpec {
                index: i,
                seed,
                scenario,
                fault,
                rejected_draws,
            };
        }
        rejected_draws += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::config::load;
    use sim_models::vehicle::VehicleConfig;
    use std::path::Path;
    use std::sync::OnceLock;

    fn repo(rel: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    struct Fixture {
        cfg: CampaignConfig,
        base: Scenario,
        ballistic: Ballistic,
        runs: Vec<RunSpec>,
    }

    const N: u64 = 500;

    /// The 500 sampled runs, shared by the tests (sampling is the slow part).
    fn fixture() -> &'static Fixture {
        static F: OnceLock<Fixture> = OnceLock::new();
        F.get_or_init(|| {
            let (cfg, base) = load(&repo("scenarios/m1_campaign.toml")).unwrap();
            let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
            let ballistic = Ballistic::new(&v, cfg.faults.radar_onset_below_m).unwrap();
            let runs = (0..N)
                .map(|i| sample_run(&cfg, &base, &ballistic, i))
                .collect();
            Fixture {
                cfg,
                base,
                ballistic,
                runs,
            }
        })
    }

    #[test]
    fn sampler_respects_envelope() {
        let f = fixture();
        for r in &f.runs {
            let s = &r.scenario;
            let i = &s.initial;
            assert!((3000.0..=6000.0).contains(&i.alt_m), "{i:?}");
            assert!((200.0..=350.0).contains(&-i.vel_enu_mps[2]), "{i:?}");
            assert!(i.offset_en_m[0].hypot(i.offset_en_m[1]) <= 500.0, "{i:?}");
            assert!(i.tilt_deg >= 0.0 && i.tilt_deg <= 10.0 + 1e-9, "{i:?}");
            assert!((3610.0..=5830.0).contains(&i.prop_mass_kg), "{i:?}");
            assert_eq!(i.omega_b[0], 0.0);
            for w in &i.omega_b[1..] {
                assert!(w.to_degrees().abs() <= 0.5 + 1e-12, "{i:?}");
            }
            assert!(s.validate().is_ok());
            assert_eq!(s.seed, run_seed(f.cfg.seed, r.index));
            assert_eq!(s.faults, r.fault.iter().cloned().collect::<Vec<_>>());
            if let Some(fault) = &r.fault {
                let onset = fault.onset_s();
                assert!(onset >= 2.0, "{fault:?}");
                if let FaultSpec::SensorStuck {
                    sensor: SensorId::Radar,
                    ..
                }
                | FaultSpec::SensorNoise {
                    sensor: SensorId::Radar,
                    ..
                } = fault
                {
                    let b = f
                        .ballistic
                        .fall(i.alt_m, i.vel_enu_mps, i.prop_mass_kg, false);
                    assert!(onset >= b.t_below_radar, "{fault:?} {b:?}");
                }
                match fault {
                    FaultSpec::ThrustLoss { factor, .. } => {
                        assert!((0.5..=0.75).contains(factor))
                    }
                    FaultSpec::SensorNoise { sensor, factor, .. } => {
                        let range = match sensor {
                            SensorId::Imu | SensorId::Gnss => 10.0..=20.0,
                            SensorId::Radar => 5.0..=10.0,
                        };
                        assert!(range.contains(factor), "{fault:?}");
                    }
                    FaultSpec::SensorStuck { .. } => {}
                    FaultSpec::EngineOut { .. }
                    | FaultSpec::RcsStuckOff { .. }
                    | FaultSpec::FinStuck { .. } => {
                        panic!("the M1 sampler never draws {fault:?}")
                    }
                }
            }
        }
    }

    #[test]
    fn nose_follows_minus_velocity() {
        // Without jitter and with no clamp the nose points along -v: the
        // azimuth is opposite to the horizontal velocity.
        let f = fixture();
        let mut cfg = f.cfg.clone();
        cfg.envelope.tilt_jitter_deg = 0.0;
        cfg.envelope.tilt_max_deg = 90.0;
        for i in 0..20 {
            let r = sample_run(&cfg, &f.base, &f.ballistic, i);
            let v = r.scenario.initial.vel_enu_mps;
            let vh = v[0].hypot(v[1]);
            let theta = vh.atan2(-v[2]).to_degrees();
            assert!((r.scenario.initial.tilt_deg - theta).abs() < 1e-9);
            let az = r.scenario.initial.tilt_azimuth_deg.to_radians();
            assert!((az.sin() + v[0] / vh).abs() < 1e-9 && (az.cos() + v[1] / vh).abs() < 1e-9);
        }
    }

    #[test]
    fn sampler_is_deterministic() {
        let f = fixture();
        for i in [0, 1, 17, 499] {
            let a = sample_run(&f.cfg, &f.base, &f.ballistic, i);
            let b = sample_run(&f.cfg, &f.base, &f.ballistic, i);
            assert_eq!(
                toml::to_string(&a.scenario).unwrap(),
                toml::to_string(&b.scenario).unwrap()
            );
            assert_eq!(a.scenario, f.runs[i as usize].scenario);
        }
        assert_ne!(f.runs[0].scenario, f.runs[1].scenario);
    }

    #[test]
    fn fault_fraction_is_respected() {
        let f = fixture();
        let faulted: Vec<&FaultSpec> = f.runs.iter().filter_map(|r| r.fault.as_ref()).collect();
        let frac = faulted.len() as f64 / N as f64;
        assert!((0.24..=0.36).contains(&frac), "{frac}");
        let mut kinds = Vec::new();
        for fault in faulted {
            let k = match fault {
                FaultSpec::SensorStuck { sensor, .. } => format!("stuck_{}", sensor.name()),
                FaultSpec::SensorNoise { sensor, .. } => format!("noise_{}", sensor.name()),
                FaultSpec::ThrustLoss { .. } => "thrust_loss".to_string(),
                FaultSpec::EngineOut { .. }
                | FaultSpec::RcsStuckOff { .. }
                | FaultSpec::FinStuck { .. } => panic!("the M1 sampler never draws {fault:?}"),
            };
            if !kinds.contains(&k) {
                kinds.push(k);
            }
        }
        assert_eq!(kinds.len(), 7, "{kinds:?}");
    }

    #[test]
    fn rejected_draws_are_rare() {
        let f = fixture();
        let total: u32 = f.runs.iter().map(|r| r.rejected_draws).sum();
        assert!(total <= 5, "{total}");
    }

    #[test]
    fn infeasible_envelope_counts_rejections() {
        // Without propellant no draw is feasible: 100 redraws, last one kept.
        let f = fixture();
        let mut cfg = f.cfg.clone();
        cfg.envelope.prop_base_kg = 0.0;
        cfg.envelope.prop_margin_frac = [0.0, 0.001];
        let r = sample_run(&cfg, &f.base, &f.ballistic, 0);
        assert_eq!(r.rejected_draws, 100);
        assert!(r.scenario.validate().is_ok());
    }
}
