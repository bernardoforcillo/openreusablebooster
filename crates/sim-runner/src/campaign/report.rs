//! M1 metrics of a campaign and its output files.

use crate::campaign::config::Targets;
use crate::campaign::runner::RunRecord;
use crate::outcome::{Outcome, Tolerances, first_contact_within};
use msgs::fault;
use sim_models::faults::{FaultSpec, SensorId};
use std::fmt::Write as _;
use std::io;
use std::path::Path;

/// Header of `summary.csv`.
pub const CSV_HEADER: &str = "index,seed,fault_kind,onset,outcome,end,td_t,td_vz,td_vh,td_tilt_deg,td_rate_deg_s,td_offset_m,td_prop_kg,final_mode,fault_code,first_abort_t,rejected_draws,error,end_t,end_tilt_deg,end_offset_m,failed_legs,peak_leg_load_n,first_contact_within";

/// The M1 figures of merit.
///
/// A percentage whose denominator is zero is 100 for landing and detection
/// (vacuously met) and 0 for false aborts.
#[derive(Clone, Debug, PartialEq)]
pub struct M1Metrics {
    pub nominal_runs: u32,
    pub landed: u32,
    pub landing_pct: f64,
    pub fault_runs: u32,
    pub detected: u32,
    pub detection_pct: f64,
    pub false_aborts_nominal: u32,
    pub false_abort_pct: f64,
    pub false_aborts_fault_runs: u32,
    pub missed_landed: u32,
    /// Fault runs aborted after the onset with a fault code that has no bit
    /// of the faulty target (`Outcome::WrongTargetAbort`): not detected.
    pub wrong_target_aborts: u32,
    pub rejected_draws: u32,
    /// Nominal false aborts with the bit `fault::ALL[k]` in the final code.
    pub false_abort_bits: [u32; fault::ALL.len()],
    /// Nominal runs whose first contact met the old thresholds.
    pub first_contact_within: u32,
    pub first_contact_within_pct: f64,
    /// Nominal runs per end reason, index code - 1.
    pub nominal_end_reasons: [u32; 6],
    pub passed: bool,
}

fn pct(n: u32, d: u32, empty: f64) -> f64 {
    if d == 0 {
        empty
    } else {
        100.0 * f64::from(n) / f64::from(d)
    }
}

fn is_nominal(r: &RunRecord) -> bool {
    match &r.summary {
        Some(s) => s.fault_onset_t.is_none(),
        None => r.spec.fault.is_none(),
    }
}

pub fn metrics(records: &[RunRecord], targets: &Targets, tol: &Tolerances) -> M1Metrics {
    let mut m = M1Metrics {
        nominal_runs: 0,
        landed: 0,
        landing_pct: 0.0,
        fault_runs: 0,
        detected: 0,
        detection_pct: 0.0,
        false_aborts_nominal: 0,
        false_abort_pct: 0.0,
        false_aborts_fault_runs: 0,
        missed_landed: 0,
        wrong_target_aborts: 0,
        rejected_draws: 0,
        false_abort_bits: [0; fault::ALL.len()],
        first_contact_within: 0,
        first_contact_within_pct: 0.0,
        nominal_end_reasons: [0; 6],
        passed: false,
    };
    for r in records {
        m.rejected_draws += r.spec.rejected_draws;
        let code = r.summary.map_or(0, |s| s.final_status.fault_code);
        if is_nominal(r) {
            m.nominal_runs += 1;
            if let Some(s) = &r.summary {
                m.nominal_end_reasons[s.end.code() as usize - 1] += 1;
                if s.touchdown
                    .as_ref()
                    .is_some_and(|td| first_contact_within(td, tol))
                {
                    m.first_contact_within += 1;
                }
            }
            match r.outcome {
                Outcome::Landed => m.landed += 1,
                Outcome::FalseAbort => {
                    m.false_aborts_nominal += 1;
                    for (k, (bit, _)) in fault::ALL.iter().enumerate() {
                        if code & bit != 0 {
                            m.false_abort_bits[k] += 1;
                        }
                    }
                }
                _ => {}
            }
        } else {
            m.fault_runs += 1;
            match r.outcome {
                Outcome::CorrectAbort => m.detected += 1,
                Outcome::WrongTargetAbort => m.wrong_target_aborts += 1,
                Outcome::FalseAbort => m.false_aborts_fault_runs += 1,
                _ => {}
            }
        }
        if r.landed_despite_fault {
            m.missed_landed += 1;
        }
    }
    m.landing_pct = pct(m.landed, m.nominal_runs, 100.0);
    m.detection_pct = pct(m.detected, m.fault_runs, 100.0);
    m.first_contact_within_pct = pct(m.first_contact_within, m.nominal_runs, 0.0);
    m.false_abort_pct = pct(m.false_aborts_nominal, m.nominal_runs, 0.0);
    m.passed = m.landing_pct >= targets.min_landing_pct
        && m.detection_pct >= targets.min_detection_pct
        && m.false_abort_pct <= targets.max_false_abort_pct;
    m
}

fn fault_kind(f: &Option<FaultSpec>) -> &'static str {
    match f {
        None => "none",
        Some(FaultSpec::SensorStuck { sensor, .. }) => match sensor {
            SensorId::Imu => "imu_stuck",
            SensorId::Gnss => "gnss_stuck",
            SensorId::Radar => "radar_stuck",
        },
        Some(FaultSpec::SensorNoise { sensor, .. }) => match sensor {
            SensorId::Imu => "imu_noise",
            SensorId::Gnss => "gnss_noise",
            SensorId::Radar => "radar_noise",
        },
        Some(FaultSpec::ThrustLoss { .. }) => "thrust_loss",
        Some(FaultSpec::EngineOut { .. }) => "engine_out",
        Some(FaultSpec::RcsStuckOff { .. }) => "rcs_stuck_off",
        Some(FaultSpec::FinStuck { .. }) => "fin_stuck",
    }
}

fn csv_row(r: &RunRecord, tol: &Tolerances) -> String {
    let mut f: Vec<String> = vec![
        r.spec.index.to_string(),
        r.spec.seed.to_string(),
        fault_kind(&r.spec.fault).to_string(),
        r.spec
            .fault
            .as_ref()
            .map_or(String::new(), |f| f.onset_s().to_string()),
        format!("{:?}", r.outcome),
    ];
    match &r.summary {
        Some(s) => {
            f.push(format!("{:?}", s.end));
            match &s.touchdown {
                Some(td) => {
                    let v = td.vel_enu;
                    f.extend([
                        td.t.to_string(),
                        v.z.abs().to_string(),
                        v.x.hypot(v.y).to_string(),
                        td.tilt_deg.to_string(),
                        td.omega_b.y.hypot(td.omega_b.z).to_degrees().to_string(),
                        td.horiz_offset_m.to_string(),
                        td.prop_mass.to_string(),
                    ]);
                }
                None => f.extend(std::iter::repeat_n(String::new(), 7)),
            }
            f.push(format!("{:?}", s.final_status.mode));
            f.push(format!("0x{:04x}", s.final_status.fault_code));
            f.push(s.first_abort_t.map_or(String::new(), |t| t.to_string()));
        }
        None => f.extend(std::iter::repeat_n(String::new(), 11)),
    }
    f.push(r.spec.rejected_draws.to_string());
    f.push(
        r.error
            .as_deref()
            .unwrap_or("")
            .replace(',', ";")
            .replace(['\r', '\n'], " "),
    );
    match &r.summary {
        Some(s) => {
            let e = &s.end_state;
            f.extend([
                e.t.to_string(),
                e.tilt_deg.to_string(),
                e.foot_offset_m.to_string(),
                e.failed_legs.to_string(),
                e.peak_leg_load_n.to_string(),
                s.touchdown
                    .as_ref()
                    .is_some_and(|td| first_contact_within(td, tol))
                    .to_string(),
            ]);
        }
        None => f.extend(std::iter::repeat_n(String::new(), 6)),
    }
    f.join(",")
}

fn metrics_text(m: &M1Metrics) -> String {
    let mut s = String::new();
    let mut kv = |k: &str, v: &dyn std::fmt::Display| {
        let _ = writeln!(s, "{k} = {v}");
    };
    kv("nominal_runs", &m.nominal_runs);
    kv("landed", &m.landed);
    kv("landing_pct", &m.landing_pct);
    kv("fault_runs", &m.fault_runs);
    kv("detected", &m.detected);
    kv("detection_pct", &m.detection_pct);
    kv("false_aborts_nominal", &m.false_aborts_nominal);
    kv("false_abort_pct", &m.false_abort_pct);
    kv("false_aborts_fault_runs", &m.false_aborts_fault_runs);
    kv("missed_landed", &m.missed_landed);
    kv("wrong_target_aborts", &m.wrong_target_aborts);
    kv("rejected_draws", &m.rejected_draws);
    let bits: Vec<String> = m.false_abort_bits.iter().map(u32::to_string).collect();
    kv("false_abort_bits", &bits.join(","));
    kv("passed", &m.passed);
    kv("first_contact_within", &m.first_contact_within);
    kv("first_contact_within_pct", &m.first_contact_within_pct);
    for (code, name) in telemetry::END_REASONS {
        kv(
            &format!("end_reason.{name}"),
            &m.nominal_end_reasons[code as usize - 1],
        );
    }
    for (k, (_, name)) in fault::ALL.iter().enumerate() {
        kv(&format!("false_abort_bit.{name}"), &m.false_abort_bits[k]);
    }
    s
}

/// Writes `summary.csv`, `metrics.txt` and `failures/run_<i>.toml` in `dir`.
pub fn write_outputs(
    dir: &Path,
    records: &[RunRecord],
    m: &M1Metrics,
    tol: &Tolerances,
) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    // A re-run into the same folder must not keep stale failure scenarios.
    match std::fs::remove_dir_all(dir.join("failures")) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut csv = String::from(CSV_HEADER);
    csv.push('\n');
    for r in records {
        csv += &csv_row(r, tol);
        csv.push('\n');
    }
    std::fs::write(dir.join("summary.csv"), csv)?;
    std::fs::write(dir.join("metrics.txt"), metrics_text(m))?;
    for r in records {
        if matches!(r.outcome, Outcome::Landed | Outcome::CorrectAbort) {
            continue;
        }
        let failures = dir.join("failures");
        std::fs::create_dir_all(&failures)?;
        let text = toml::to_string(&r.spec.scenario).map_err(io::Error::other)?;
        std::fs::write(failures.join(format!("run_{}.toml", r.spec.index)), text)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::sampler::RunSpec;
    use crate::outcome::RunSummary;
    use msgs::{FswMode, FswStatus};
    use nalgebra::Vector3;
    use sim_core::scenario::Scenario;
    use sim_core::sim::{EndReason, EndState, TouchdownState};

    fn spec(index: u64, fault: Option<FaultSpec>) -> RunSpec {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/landing_nominal.toml");
        RunSpec {
            index,
            seed: index,
            scenario: Scenario::load(&path).unwrap(),
            fault,
            rejected_draws: 0,
        }
    }

    fn record(
        index: u64,
        outcome: Outcome,
        fault: Option<FaultSpec>,
        code: u32,
        despite: bool,
    ) -> RunRecord {
        let summary = RunSummary {
            end: EndReason::Settled,
            touchdown: Some(TouchdownState {
                t: 30.0,
                vel_enu: Vector3::new(0.1, 0.2, -1.0),
                tilt_deg: 1.0,
                horiz_offset_m: 2.0,
                prop_mass: 50.0,
                alt: 0.0,
                cg_alt: 13.0,
                omega_b: Vector3::zeros(),
            }),
            final_status: FswStatus {
                mode: FswMode::LandingBurn,
                fault_code: code,
            },
            first_abort_t: None,
            fault_onset_t: fault.as_ref().map(FaultSpec::onset_s),
            end_state: EndState {
                t: 40.0,
                tilt_deg: 1.0,
                foot_offset_m: 2.0,
                ..EndState::default()
            },
            peaks: Default::default(),
            prop_at_contact_kg: Some(50.0),
        };
        RunRecord {
            spec: spec(index, fault),
            summary: Some(summary),
            outcome,
            landed_despite_fault: despite,
            error: None,
        }
    }

    #[test]
    fn metrics_count_outcomes_and_false_abort_bits() {
        let fault = || {
            Some(FaultSpec::SensorNoise {
                sensor: SensorId::Gnss,
                onset_s: 5.0,
                factor: 10.0,
            })
        };
        let mut recs = Vec::new();
        for i in 0..18 {
            recs.push(record(i, Outcome::Landed, None, 0, false));
        }
        recs.push(record(18, Outcome::Crash, None, 0, false));
        recs.push(record(
            19,
            Outcome::FalseAbort,
            None,
            fault::GNSS_NOISY,
            false,
        ));
        for i in 20..29 {
            recs.push(record(
                i,
                Outcome::CorrectAbort,
                fault(),
                fault::GNSS_NOISY,
                false,
            ));
        }
        recs.push(record(29, Outcome::MissedFault, fault(), 0, true));
        recs.push(record(
            30,
            Outcome::WrongTargetAbort,
            fault(),
            fault::RADAR_NOISY,
            false,
        ));
        let targets = Targets {
            min_landing_pct: 95.0,
            min_detection_pct: 95.0,
            max_false_abort_pct: 1.0,
        };
        let m = metrics(&recs, &targets, &Tolerances::M1);
        assert_eq!(
            (m.nominal_runs, m.landed, m.fault_runs, m.detected),
            (20, 18, 11, 9)
        );
        assert_eq!(m.landing_pct, 90.0);
        assert_eq!(m.detection_pct, 100.0 * 9.0 / 11.0);
        assert_eq!(m.false_abort_pct, 5.0);
        assert_eq!((m.missed_landed, m.wrong_target_aborts), (1, 1));
        let k = fault::ALL
            .iter()
            .position(|(b, _)| *b == fault::GNSS_NOISY)
            .unwrap();
        for (i, n) in m.false_abort_bits.iter().enumerate() {
            assert_eq!(*n, u32::from(i == k), "bit {i}");
        }
        assert!(!m.passed);
    }

    #[test]
    fn end_reasons_and_first_contact_are_counted() {
        let targets = Targets {
            min_landing_pct: 0.0,
            min_detection_pct: 0.0,
            max_false_abort_pct: 100.0,
        };
        let empty = metrics(&[], &targets, &Tolerances::M1);
        assert_eq!(empty.first_contact_within_pct, 0.0);
        assert_eq!(empty.nominal_end_reasons, [0; 6]);
        let mut recs = vec![
            record(0, Outcome::Landed, None, 0, false),
            record(1, Outcome::Crash, None, 0, false),
            record(2, Outcome::Crash, None, 0, false),
        ];
        recs[1].summary.as_mut().unwrap().end = EndReason::TippedOver;
        recs[2].summary.as_mut().unwrap().end = EndReason::LegFailure;
        recs[2]
            .summary
            .as_mut()
            .unwrap()
            .touchdown
            .as_mut()
            .unwrap()
            .vel_enu
            .z = -4.0;
        let m = metrics(&recs, &targets, &Tolerances::M1);
        assert_eq!(m.nominal_end_reasons, [0, 1, 1, 1, 0, 0]);
        assert_eq!(m.first_contact_within, 2);
        assert_eq!(m.first_contact_within_pct, 100.0 * 2.0 / 3.0);
        let txt = metrics_text(&m);
        assert!(txt.contains(
            "end_reason.tipped_over = 1
"
        ));
        assert!(txt.contains(
            "first_contact_within = 2
"
        ));
    }

    #[test]
    fn outputs_have_fixed_shape() {
        let recs = vec![
            record(0, Outcome::Landed, None, 0, false),
            RunRecord::crashed(spec(1, None), "a,b\nc".into()),
        ];
        let targets = Targets {
            min_landing_pct: 0.0,
            min_detection_pct: 0.0,
            max_false_abort_pct: 100.0,
        };
        let m = metrics(&recs, &targets, &Tolerances::M1);
        let dir = tempfile::tempdir().unwrap();
        write_outputs(dir.path(), &recs, &m, &Tolerances::M1).unwrap();
        let csv = std::fs::read_to_string(dir.path().join("summary.csv")).unwrap();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], CSV_HEADER);
        assert_eq!(lines.len(), 3);
        let cols = CSV_HEADER.split(',').count();
        for l in &lines[1..] {
            assert_eq!(l.split(',').count(), cols, "{l}");
        }
        assert!(lines[1].starts_with("0,0,none,,Landed,Settled,30,1,"));
        assert!(lines[2].contains(",a;b c,"));
        assert!(lines[1].ends_with(",40,1,2,0,0,true"));
        assert!(dir.path().join("failures/run_1.toml").exists());
        assert!(!dir.path().join("failures/run_0.toml").exists());
        let txt = std::fs::read_to_string(dir.path().join("metrics.txt")).unwrap();
        assert!(txt.contains("false_abort_bit.sensor_timeout = 0\n"));
        assert!(txt.contains("passed = true\n"));
    }

    #[test]
    fn rerun_removes_stale_failures() {
        let targets = Targets {
            min_landing_pct: 0.0,
            min_detection_pct: 0.0,
            max_false_abort_pct: 100.0,
        };
        let dir = tempfile::tempdir().unwrap();
        let bad = vec![RunRecord::crashed(spec(1, None), "x".into())];
        write_outputs(
            dir.path(),
            &bad,
            &metrics(&bad, &targets, &Tolerances::M1),
            &Tolerances::M1,
        )
        .unwrap();
        assert!(dir.path().join("failures/run_1.toml").exists());
        let good = vec![record(1, Outcome::Landed, None, 0, false)];
        write_outputs(
            dir.path(),
            &good,
            &metrics(&good, &targets, &Tolerances::M1),
            &Tolerances::M1,
        )
        .unwrap();
        assert!(!dir.path().join("failures/run_1.toml").exists());
    }
}
