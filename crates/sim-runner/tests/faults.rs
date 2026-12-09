//! Fault detection and Abort in closed loop (Plan 2, Task 10).

use fsw::GncFsw;
use fsw::config::LateralLaw;
use msgs::{FswMode, fault};
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, Simulation};
use sim_models::faults::{FaultSpec, SensorId};
use sim_models::vehicle::VehicleConfig;
use sim_runner::outcome::{Tolerances, first_contact_within};
use sim_runner::wiring::fsw_config;
use std::path::{Path, PathBuf};

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn vehicle() -> VehicleConfig {
    VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap()
}

fn scenario(name: &str) -> Scenario {
    Scenario::load(&repo(&format!("scenarios/{name}.toml"))).unwrap()
}

/// Runs `s` with the complete flight software (cascade lateral law).
fn run(v: &VehicleConfig, s: Scenario) -> RunResult {
    let mut sim = Simulation::new(v.clone(), s).unwrap();
    let mut fsw = GncFsw::new(fsw_config(v, &sim, LateralLaw::Cascade).unwrap());
    sim.run(&mut fsw)
}

/// `f` over `items` on `available_parallelism` threads, indices split in
/// contiguous blocks; results in input order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = items.len().div_ceil(n).max(1);
    std::thread::scope(|sc| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| {
                let f = &f;
                sc.spawn(move || c.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("run thread panicked"))
            .collect()
    })
}

/// Final status, first abort and the last FSW rows, to diagnose a failure.
fn report(name: &str, r: &RunResult) -> String {
    let mut s = format!(
        "{name}: end {:?}, status {:?} (code {:#06x}), first abort {:?}, onset {:?}\n\
         touchdown {:?}\nend state {:?}\n",
        r.end,
        r.final_status.mode,
        r.final_status.fault_code,
        r.first_abort_t,
        r.fault_onset_t,
        r.touchdown,
        r.end_state
    );
    let rows = &r.telemetry.rows;
    let first = rows.iter().position(|row| row.fault_code != 0);
    let from = first.map_or(rows.len().saturating_sub(20), |i| i.saturating_sub(10));
    for row in rows.iter().skip(from).take(30) {
        s += &format!(
            "t {:.2} mode {} code {:#06x} h {:.1} vu {:.1} thr {:.3} on {} ratio {:.3} \
             h_stop {:.1} rejects {} pos_sigma {:.2}\n",
            row.t,
            row.mode,
            row.fault_code,
            row.altitude,
            row.vel_u,
            row.throttle,
            row.engine_on,
            row.dbg_thrust_ratio,
            row.dbg_h_stop,
            row.dbg_nav_rejects,
            row.dbg_pos_sigma
        );
    }
    s
}

/// Expected detection: fault, bits of which at least one must be set, and
/// the maximum latency of the first Abort from the onset (s).
struct Case {
    name: &'static str,
    fault: FaultSpec,
    mask: u32,
    max_latency_s: f64,
}

fn cases() -> Vec<Case> {
    use SensorId::{Gnss, Imu, Radar};
    let stuck = |sensor| FaultSpec::SensorStuck {
        sensor,
        onset_s: 5.0,
    };
    let noise = |sensor, factor| FaultSpec::SensorNoise {
        sensor,
        onset_s: 5.0,
        factor,
    };
    vec![
        Case {
            name: "imu stuck",
            fault: stuck(Imu),
            mask: fault::IMU_ACCEL_STUCK | fault::IMU_GYRO_STUCK,
            max_latency_s: 0.2,
        },
        Case {
            name: "imu noise x10",
            fault: noise(Imu, 10.0),
            mask: fault::IMU_NOISY,
            max_latency_s: 1.0,
        },
        Case {
            name: "gnss stuck",
            fault: stuck(Gnss),
            mask: fault::GNSS_STUCK,
            max_latency_s: 0.5,
        },
        Case {
            name: "gnss noise x10",
            fault: noise(Gnss, 10.0),
            mask: fault::GNSS_NOISY,
            max_latency_s: 5.0,
        },
        Case {
            name: "radar stuck",
            fault: stuck(Radar),
            mask: fault::RADAR_STUCK,
            max_latency_s: 0.5,
        },
        Case {
            name: "radar noise x5",
            fault: noise(Radar, 5.0),
            mask: fault::RADAR_NOISY | fault::RADAR_STUCK,
            max_latency_s: 3.0,
        },
        Case {
            name: "thrust loss x0.7",
            fault: FaultSpec::ThrustLoss {
                onset_s: 3.0,
                factor: 0.7,
            },
            mask: fault::THRUST_DEFICIT,
            // Checked against the ignition below.
            max_latency_s: f64::INFINITY,
        },
    ]
}

/// Every telemetry row in Abort carries the safe command (engine off,
/// throttle 0), the cycle of the transition included.
fn assert_safe_in_abort(name: &str, r: &RunResult) {
    for row in r.telemetry.rows.iter().filter(|row| row.mode == 4) {
        assert!(
            !row.engine_on && row.throttle == 0.0,
            "{name}: t {} in Abort with engine_on {} throttle {}\n{}",
            row.t,
            row.engine_on,
            row.throttle,
            report(name, r)
        );
    }
}

#[test]
fn faults_are_detected_and_aborted() {
    let v = vehicle();
    let cases = cases();
    let results = par_map(&cases, |c| {
        let mut s = scenario("landing_nominal");
        s.faults = vec![c.fault.clone()];
        run(&v, s)
    });
    for (c, r) in cases.iter().zip(&results) {
        let why = report(c.name, r);
        assert_ne!(r.end, EndReason::Timeout, "{why}");
        assert_eq!(r.final_status.mode, FswMode::Abort, "{why}");
        assert_ne!(r.final_status.fault_code & c.mask, 0, "{why}");
        let abort_t = r.first_abort_t.expect("first abort");
        let onset = c.fault.onset_s();
        let code_at_abort = r
            .telemetry
            .rows
            .iter()
            .find(|row| row.mode == FswMode::Abort.code())
            .map_or(0, |row| row.fault_code);
        println!(
            "{:<18} code at abort {code_at_abort:#06x}, final {:#06x}, onset {onset:.2} s, \
             first abort {abort_t:.2} s, latency {:.2} s",
            c.name,
            r.final_status.fault_code,
            abort_t - onset
        );
        assert!(
            abort_t - onset <= c.max_latency_s,
            "{}: latency {:.3} s > {} s\n{why}",
            c.name,
            abort_t - onset,
            c.max_latency_s
        );
        if let FaultSpec::ThrustLoss { .. } = c.fault {
            let t_ign = r
                .telemetry
                .rows
                .iter()
                .find(|row| row.mode == FswMode::Ignition.code())
                .map(|row| row.t)
                .expect("ignition");
            assert!(
                abort_t <= t_ign + 1.0,
                "{}: abort {abort_t:.3} s, ignition {t_ign:.3} s\n{why}",
                c.name
            );
        }
        assert_safe_in_abort(c.name, r);
    }
}

#[test]
fn nominal_seeds_never_abort() {
    let v = vehicle();
    let runs: Vec<(&str, u64)> = (1..=20)
        .map(|s| ("landing_nominal", s))
        .chain((1..=5).map(|s| ("landing_6km", s)))
        .collect();
    let results = par_map(&runs, |&(name, seed)| {
        let mut s = scenario(name);
        s.seed = seed;
        run(&v, s)
    });
    for ((name, seed), r) in runs.iter().zip(&results) {
        let why = report(&format!("{name} seed {seed}"), r);
        assert_eq!(r.first_abort_t, None, "{why}");
        assert_eq!(r.final_status.fault_code, 0, "{why}");
        assert_eq!(r.end, EndReason::Settled, "{why}");
        let e = r.end_state;
        assert!(
            e.tilt_deg < 10.0 && e.failed_legs == 0 && e.foot_offset_m <= 10.0,
            "{why}"
        );
        let td = r.touchdown.as_ref().expect("touchdown");
        assert!(first_contact_within(td, &Tolerances::M1), "{why}");
    }
}

#[test]
fn infeasible_start_aborts_before_ground() {
    let v = vehicle();
    let mut s = scenario("landing_nominal");
    s.initial.alt_m = 3000.0;
    s.initial.vel_enu_mps = [0.0, 0.0, -350.0];
    s.initial.prop_mass_kg = 1500.0;
    let r = run(&v, s);
    let why = report("infeasible start", &r);
    assert_eq!(r.final_status.mode, FswMode::Abort, "{why}");
    assert_ne!(
        r.final_status.fault_code & fault::GUIDANCE_INFEASIBLE,
        0,
        "{why}"
    );
    assert!(r.touchdown.is_some(), "{why}");
    let t_contact = r.touchdown.as_ref().expect("touchdown").t;
    let abort_t = r.first_abort_t.expect("first abort");
    assert!(abort_t < t_contact, "{why}");
    assert_safe_in_abort("infeasible start", &r);
}

/// Mini-campaign of false alarms (Step 4): 200 nominal runs, only the seed
/// changes (noise, handover error). Run with
/// `cargo test --release -p sim-runner --test faults -- --ignored
/// nominal_false_alarm_budget --nocapture`.
#[test]
#[ignore]
fn nominal_false_alarm_budget() {
    let v = vehicle();
    let runs: Vec<(&str, u64)> = (1..=150)
        .map(|s| ("landing_nominal", s))
        .chain((1..=50).map(|s| ("landing_6km", s)))
        .collect();
    let results = par_map(&runs, |&(name, seed)| {
        let mut s = scenario(name);
        s.seed = seed;
        let r = run(&v, s);
        let landed = r.end == EndReason::Settled
            && r.touchdown
                .as_ref()
                .is_some_and(|td| first_contact_within(td, &Tolerances::M1));
        (r.final_status.fault_code, r.first_abort_t, landed)
    });
    let landed = results.iter().filter(|r| r.2).count();
    println!("runs {}, landed {landed}", runs.len());
    println!("{:<22} runs", "bit");
    let mut any = false;
    for (bit, name) in fault::ALL {
        let n = results.iter().filter(|r| r.0 & bit != 0).count();
        println!("{name:<22} {n}");
        any |= n > 0;
    }
    for ((name, seed), r) in runs.iter().zip(&results) {
        if r.0 != 0 || r.1.is_some() {
            println!(
                "{name} seed {seed}: code {:#06x}, first abort {:?}",
                r.0, r.1
            );
        }
    }
    assert!(!any, "false alarms in nominal runs");
}
