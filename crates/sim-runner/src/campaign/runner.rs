//! Parallel, deterministic execution of a campaign.

use crate::campaign::ballistic::Ballistic;
use crate::campaign::config::CampaignConfig;
use crate::campaign::sampler::{RunSpec, sample_run};
use crate::fsw_stubs::FswChoice;
use crate::outcome::{Outcome, RunSummary, Tolerances, classify, landed};
use sim_core::scenario::Scenario;
use sim_core::sim::Simulation;
use sim_models::vehicle::VehicleConfig;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// The record of one campaign run.
#[derive(Clone, Debug)]
pub struct RunRecord {
    pub spec: RunSpec,
    /// `None` if the run panicked or could not be built.
    pub summary: Option<RunSummary>,
    pub outcome: Outcome,
    /// A missed fault whose run nevertheless ended as a landing (`landed`).
    pub landed_despite_fault: bool,
    pub error: Option<String>,
}

impl RunRecord {
    pub fn new(spec: RunSpec, summary: RunSummary, tol: &Tolerances) -> RunRecord {
        let outcome = classify(&summary, spec.fault.as_ref(), tol);
        let landed_despite_fault = outcome == Outcome::MissedFault && landed(&summary, tol);
        RunRecord {
            spec,
            summary: Some(summary),
            outcome,
            landed_despite_fault,
            error: None,
        }
    }

    pub fn crashed(spec: RunSpec, error: String) -> RunRecord {
        RunRecord {
            spec,
            summary: None,
            outcome: Outcome::Crash,
            landed_despite_fault: false,
            error: Some(error),
        }
    }
}

/// Runs `f(0..n)` on `threads` threads, each index exactly once. A panic in
/// `f(i)` becomes `on_panic(i, message)`. The result is ordered by index, so
/// it does not depend on the number of threads.
pub fn run_indices<T: Send, F: Fn(u64) -> T + Sync, P: Fn(u64, String) -> T + Sync>(
    n: u64,
    threads: usize,
    f: F,
    on_panic: P,
) -> Vec<T> {
    let next = AtomicU64::new(0);
    let done: Mutex<Vec<(u64, T)>> = Mutex::new(Vec::new());
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let item = match catch_unwind(AssertUnwindSafe(|| f(i))) {
                Ok(v) => v,
                Err(payload) => {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "panic without a message".to_string());
                    on_panic(i, msg)
                }
            };
            done.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((i, item));
        }
    };
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(work);
        }
    });
    let mut items = done.into_inner().unwrap_or_else(PoisonError::into_inner);
    items.sort_by_key(|(i, _)| *i);
    items.into_iter().map(|(_, v)| v).collect()
}

/// Runs the whole campaign. The result is ordered by run index and does not
/// depend on `threads`.
pub fn run_campaign(
    cfg: &CampaignConfig,
    vehicle: &VehicleConfig,
    base: &Scenario,
    threads: usize,
) -> Result<Vec<RunRecord>, String> {
    let ballistic = Ballistic::new(vehicle, cfg.faults.radar_onset_below_m)?;
    let choice = FswChoice::Gnc(cfg.lateral.into());
    let one = |i: u64| -> RunRecord {
        let spec = sample_run(cfg, base, &ballistic, i);
        // Neither the simulation nor the FSW are `Send`: built here.
        let built = Simulation::new(vehicle.clone(), spec.scenario.clone())
            .map_err(|e| e.to_string())
            .and_then(|sim| choice.build(vehicle, &sim).map(|fsw| (sim, fsw)));
        match built {
            Ok((mut sim, mut fsw)) => {
                let result = sim.run(fsw.as_mut());
                RunRecord::new(spec, RunSummary::from_result(&result), &cfg.success)
            }
            Err(e) => RunRecord::crashed(spec, e),
        }
    };
    let on_panic = |i: u64, msg: String| {
        RunRecord::crashed(
            sample_run(cfg, base, &ballistic, i),
            format!("panic: {msg}"),
        )
    };
    Ok(run_indices(cfg.runs, threads, one, on_panic))
}

#[cfg(test)]
mod tests {
    use super::*;
    use msgs::{FswMode, FswStatus};
    use nalgebra::Vector3;
    use sim_core::sim::{EndReason, EndState, TouchdownState};
    use sim_models::faults::{FaultSpec, SensorId};
    use std::path::Path;

    #[test]
    fn panicking_run_is_recorded_as_failure() {
        let r = run_indices(
            4,
            2,
            |i| {
                if i == 1 {
                    panic!("boom")
                }
                Ok::<u64, String>(i)
            },
            |i, m| Err(format!("{i}: {m}")),
        );
        assert_eq!(r.len(), 4);
        assert_eq!(r[0], Ok(0));
        assert_eq!(r[2], Ok(2));
        assert_eq!(r[3], Ok(3));
        assert!(r[1].as_ref().unwrap_err().contains("boom"));
    }

    #[test]
    fn panic_payload_kinds() {
        let r = run_indices(
            3,
            1,
            |i| match i {
                0 => panic!("{}", String::from("owned")),
                1 => std::panic::panic_any(7u32),
                _ => String::new(),
            },
            |_, m| m,
        );
        assert_eq!(r, ["owned", "panic without a message", ""]);
    }

    fn spec(fault: Option<FaultSpec>) -> RunSpec {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/landing_nominal.toml");
        RunSpec {
            index: 0,
            seed: 1,
            scenario: Scenario::load(&path).unwrap(),
            fault,
            rejected_draws: 0,
        }
    }

    fn contact(end: EndReason) -> RunSummary {
        RunSummary {
            end,
            touchdown: Some(TouchdownState {
                t: 30.0,
                vel_enu: Vector3::new(0.1, 0.1, -1.0),
                tilt_deg: 1.0,
                horiz_offset_m: 2.0,
                prop_mass: 50.0,
                alt: 0.0,
                cg_alt: 13.0,
                omega_b: Vector3::zeros(),
            }),
            final_status: FswStatus {
                mode: FswMode::LandingBurn,
                fault_code: 0,
            },
            first_abort_t: None,
            fault_onset_t: Some(5.0),
            end_state: EndState {
                t: 40.0,
                tilt_deg: 1.0,
                foot_offset_m: 2.0,
                ..EndState::default()
            },
            peaks: Default::default(),
            prop_at_contact_kg: Some(50.0),
        }
    }

    #[test]
    fn record_flags_landed_despite_fault() {
        let fault = FaultSpec::SensorStuck {
            sensor: SensorId::Gnss,
            onset_s: 5.0,
        };
        let tol = Tolerances::M1;
        let ok = RunRecord::new(spec(Some(fault.clone())), contact(EndReason::Settled), &tol);
        assert_eq!(ok.outcome, Outcome::MissedFault);
        assert!(ok.landed_despite_fault);
        let hard = RunRecord::new(
            spec(Some(fault.clone())),
            contact(EndReason::TippedOver),
            &tol,
        );
        assert_eq!(hard.outcome, Outcome::MissedFault);
        assert!(!hard.landed_despite_fault);
        let c = RunRecord::crashed(spec(Some(fault)), "x".into());
        assert_eq!(c.outcome, Outcome::Crash);
        assert!(c.summary.is_none() && !c.landed_despite_fault);
        assert_eq!(c.error.as_deref(), Some("x"));
    }
}
