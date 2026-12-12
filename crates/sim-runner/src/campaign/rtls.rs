//! RTLS dispersion campaign (`kind = "rtls"`): a separation-state envelope
//! around a base scenario, one closed RTLS flight per run, and the M2 metrics
//! (landing rate, diverts, aborts, false fault bits, propellant at contact and
//! peak loads).

use crate::campaign::config::run_seed;
use crate::campaign::runner::run_indices;
use crate::fsw_stubs::FswChoice;
use crate::outcome::{RunSummary, Tolerances, landed};
use fsw::config::LateralLaw;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use sim_core::scenario::{InitAttitude, InitFrame, Scenario};
use sim_core::sim::{RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::io;
use std::path::Path;

/// Separation-state envelope. Ranges are `[min, max]`, sampled uniformly.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtlsEnvelope {
    /// Altitude at separation, m.
    pub alt_m: [f64; 2],
    /// Downrange (east) distance from the pad, m.
    pub downrange_m: [f64; 2],
    /// Crossrange (north) distance from the pad, m.
    pub crossrange_m: [f64; 2],
    /// Ground-relative speed, m/s.
    pub speed_mps: [f64; 2],
    /// Flight-path angle above the local horizontal, degrees.
    pub fpa_deg: [f64; 2],
    /// Propellant at separation, kg.
    pub prop_kg: [f64; 2],
    /// Truth aerodynamic force scale (`[dispersions] aero_scale`).
    pub aero_scale: [f64; 2],
    /// Truth thrust scale (`[dispersions] thrust_scale`).
    pub thrust_scale: [f64; 2],
    /// Largest horizontal wind speed, m/s (uniform in `[0, wind_max_mps]`,
    /// direction uniform).
    pub wind_max_mps: f64,
}

/// Targets of the RTLS campaign, percentages.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtlsTargets {
    pub min_landing_pct: f64,
}

/// An RTLS dispersion campaign file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtlsCampaignConfig {
    /// Always `"rtls"`.
    pub kind: String,
    pub name: String,
    /// Base scenario, relative to the folder of the campaign file.
    pub base_scenario: String,
    pub runs: u64,
    pub seed: u64,
    pub envelope: RtlsEnvelope,
    pub success: Tolerances,
    pub targets: RtlsTargets,
}

impl RtlsCampaignConfig {
    /// Checks the kind, finite values and ordered ranges.
    pub fn validate(&self) -> Result<(), String> {
        fn range(name: &str, r: [f64; 2], min: f64, max: f64) -> Result<(), String> {
            if r.iter().all(|v| v.is_finite()) && min <= r[0] && r[0] <= r[1] && r[1] <= max {
                Ok(())
            } else {
                Err(format!(
                    "{name}: expected min <= max within [{min}, {max}], found {r:?}"
                ))
            }
        }
        if self.kind != "rtls" {
            return Err(format!("kind: expected \"rtls\", found {:?}", self.kind));
        }
        if self.runs == 0 {
            return Err("runs: must be > 0".into());
        }
        let e = &self.envelope;
        range("envelope.alt_m", e.alt_m, f64::MIN_POSITIVE, f64::MAX)?;
        range("envelope.downrange_m", e.downrange_m, f64::MIN, f64::MAX)?;
        range("envelope.crossrange_m", e.crossrange_m, f64::MIN, f64::MAX)?;
        range("envelope.speed_mps", e.speed_mps, 0.0, f64::MAX)?;
        range("envelope.fpa_deg", e.fpa_deg, -90.0, 90.0)?;
        range("envelope.prop_kg", e.prop_kg, 0.0, f64::MAX)?;
        // The scenario accepts aero_scale in (0.5, 2] and thrust_scale in (0.8, 1.2].
        range("envelope.aero_scale", e.aero_scale, 0.5, 2.0)?;
        if e.aero_scale[0] <= 0.5 {
            return Err("envelope.aero_scale: must be > 0.5".into());
        }
        range("envelope.thrust_scale", e.thrust_scale, 0.8, 1.2)?;
        if e.thrust_scale[0] <= 0.8 {
            return Err("envelope.thrust_scale: must be > 0.8".into());
        }
        range("envelope.wind_max_mps", [e.wind_max_mps; 2], 0.0, f64::MAX)?;
        // The downrange/crossrange box must not contain the pad: the
        // horizontal direction is the offset's.
        let has_zero = |r: [f64; 2]| r[0] <= 0.0 && 0.0 <= r[1];
        if has_zero(e.downrange_m) && has_zero(e.crossrange_m) {
            return Err("envelope: the offset box contains the pad".into());
        }
        range(
            "targets.min_landing_pct",
            [self.targets.min_landing_pct; 2],
            0.0,
            100.0,
        )
    }
}

/// Reads an RTLS campaign and its base scenario, resolved against the folder
/// of the campaign file.
pub fn load_rtls(path: &Path) -> Result<(RtlsCampaignConfig, Scenario), String> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
    let cfg: RtlsCampaignConfig = toml::from_str(&text).map_err(|e| at(&e))?;
    cfg.validate().map_err(|e| at(&e))?;
    let base_path = path
        .parent()
        .unwrap_or(Path::new(""))
        .join(&cfg.base_scenario);
    let base = Scenario::load(&base_path).map_err(|e| format!("{}: {e}", base_path.display()))?;
    Ok((cfg, base))
}

/// The values drawn for one run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RtlsDraw {
    pub alt_m: f64,
    pub downrange_m: f64,
    pub crossrange_m: f64,
    pub speed_mps: f64,
    pub fpa_deg: f64,
    pub prop_kg: f64,
    pub aero_scale: f64,
    pub thrust_scale: f64,
    /// Direction the wind blows towards, rad from north towards east.
    pub wind_dir_rad: f64,
    pub wind_speed_mps: f64,
}

fn uniform(rng: &mut ChaCha8Rng, r: [f64; 2]) -> f64 {
    r[0] + (r[1] - r[0]) * rng.random::<f64>()
}

/// The draws of run `i` and its scenario.
pub fn draw_rtls(cfg: &RtlsCampaignConfig, base: &Scenario, i: u64) -> (RtlsDraw, Scenario) {
    let seed = run_seed(cfg.seed, i);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let e = &cfg.envelope;
    let d = RtlsDraw {
        alt_m: uniform(&mut rng, e.alt_m),
        downrange_m: uniform(&mut rng, e.downrange_m),
        crossrange_m: uniform(&mut rng, e.crossrange_m),
        speed_mps: uniform(&mut rng, e.speed_mps),
        fpa_deg: uniform(&mut rng, e.fpa_deg),
        prop_kg: uniform(&mut rng, e.prop_kg),
        aero_scale: uniform(&mut rng, e.aero_scale),
        thrust_scale: uniform(&mut rng, e.thrust_scale),
        wind_dir_rad: uniform(&mut rng, [0.0, TAU]),
        wind_speed_mps: uniform(&mut rng, [0.0, e.wind_max_mps]),
    };
    let norm = d.downrange_m.hypot(d.crossrange_m);
    // `validate` keeps the pad out of the offset box, so norm > 0.
    let h_hat = [d.downrange_m / norm, d.crossrange_m / norm];
    let fpa = d.fpa_deg.to_radians();
    let vh = d.speed_mps * fpa.cos();

    let mut sc = base.clone();
    sc.name = format!("{}-{i:04}", cfg.name);
    sc.seed = seed;
    sc.initial.alt_m = d.alt_m;
    sc.initial.offset_en_m = [d.downrange_m, d.crossrange_m];
    sc.initial.vel_enu_mps = [h_hat[0] * vh, h_hat[1] * vh, d.speed_mps * fpa.sin()];
    sc.initial.prop_mass_kg = d.prop_kg;
    sc.initial.frame = InitFrame::Local;
    sc.initial.attitude = InitAttitude::Prograde;
    sc.dispersions.aero_scale = d.aero_scale;
    sc.dispersions.thrust_scale = d.thrust_scale;
    sc.env.wind_enu_mps = [
        d.wind_speed_mps * d.wind_dir_rad.sin(),
        d.wind_speed_mps * d.wind_dir_rad.cos(),
        0.0,
    ];
    (d, sc)
}

/// Scenario of run `i`.
///
/// Draw order (ChaCha8 seeded with `run_seed(seed, i)`): alt, downrange,
/// crossrange, speed, fpa, prop, aero_scale, thrust_scale, wind_dir
/// U[0, 2pi), wind_speed U[0, wind_max]. `offset_en = [d, c]`;
/// `h_hat = normalize([d, c])`; `vel_enu = [h_hat v cos(fpa), v sin(fpa)]`;
/// frame local, attitude prograde. The wind blows towards `wind_dir`
/// (from north towards east), horizontally.
pub fn sample_rtls(cfg: &RtlsCampaignConfig, base: &Scenario, i: u64) -> Scenario {
    draw_rtls(cfg, base, i).1
}

/// The record of one RTLS campaign run.
#[derive(Clone, Debug, PartialEq)]
pub struct RtlsRecord {
    pub index: u64,
    /// `run_seed(campaign_seed, index)`, also the scenario seed.
    pub seed: u64,
    pub draw: RtlsDraw,
    /// `None` if the run panicked or could not be built.
    pub summary: Option<RunSummary>,
    /// The M1 verdict on the pad (`outcome::landed` with `[success]`).
    pub landed: bool,
    /// The FSW committed to the pad at some point of the flight.
    pub committed: bool,
    /// Not aborted, and on the last row with a target the FSW was flying to
    /// the sea point (a fault divert, or a flight that never committed).
    pub diverted: bool,
    pub error: Option<String>,
}

/// Distance under which the final target is the sea point, m.
const SEA_TARGET_TOL_M: f64 = 1.0;

impl RtlsRecord {
    /// The record of a finished run.
    pub fn from_result(
        index: u64,
        draw: RtlsDraw,
        scenario: &Scenario,
        r: &RunResult,
        tol: &Tolerances,
    ) -> RtlsRecord {
        let summary = RunSummary::from_result(r);
        let rows = &r.telemetry.rows;
        let committed = rows.iter().any(|row| row.dbg_committed);
        let sea = scenario.mission.target_sea_en_m;
        let at_sea = rows
            .iter()
            .rev()
            .find(|row| row.dbg_target_e.is_finite() && row.dbg_target_n.is_finite())
            .is_some_and(|row| {
                (row.dbg_target_e - sea[0]).hypot(row.dbg_target_n - sea[1]) <= SEA_TARGET_TOL_M
            });
        RtlsRecord {
            index,
            seed: scenario.seed,
            draw,
            landed: landed(&summary, tol),
            committed,
            diverted: at_sea && summary.first_abort_t.is_none(),
            summary: Some(summary),
            error: None,
        }
    }

    pub fn crashed(index: u64, seed: u64, draw: RtlsDraw, error: String) -> RtlsRecord {
        RtlsRecord {
            index,
            seed,
            draw,
            summary: None,
            landed: false,
            committed: false,
            diverted: false,
            error: Some(error),
        }
    }
}

/// Runs the whole campaign. The result is ordered by run index and does not
/// depend on `threads`. With `failures`, the telemetry of every run that did
/// not land is written there as `run_<i>.parquet` (with `run_<i>.toml`, its
/// scenario) as soon as the run ends; the first write error is returned.
pub fn run_rtls_campaign(
    cfg: &RtlsCampaignConfig,
    vehicle: &VehicleConfig,
    base: &Scenario,
    law: LateralLaw,
    threads: usize,
    failures: Option<&Path>,
) -> Result<Vec<RtlsRecord>, String> {
    let choice = FswChoice::Gnc(law);
    let one = |i: u64| -> (RtlsRecord, Result<(), String>) {
        let (draw, scenario) = draw_rtls(cfg, base, i);
        // Neither the simulation nor the FSW are `Send`: built here.
        let built = Simulation::new(vehicle.clone(), scenario.clone())
            .map_err(|e| e.to_string())
            .and_then(|sim| choice.build(vehicle, &sim).map(|fsw| (sim, fsw)));
        match built {
            Ok((mut sim, mut fsw)) => {
                let result = sim.run(fsw.as_mut());
                let rec = RtlsRecord::from_result(i, draw, &scenario, &result, &cfg.success);
                let written = match failures {
                    Some(dir) if !rec.landed => write_failure(dir, i, &scenario, &result),
                    _ => Ok(()),
                };
                (rec, written)
            }
            Err(e) => (RtlsRecord::crashed(i, scenario.seed, draw, e), Ok(())),
        }
    };
    let on_panic = |i: u64, msg: String| {
        let (draw, scenario) = draw_rtls(cfg, base, i);
        (
            RtlsRecord::crashed(i, scenario.seed, draw, format!("panic: {msg}")),
            Ok(()),
        )
    };
    let done = run_indices(cfg.runs, threads, one, on_panic);
    let mut records = Vec::with_capacity(done.len());
    for (rec, written) in done {
        written?;
        records.push(rec);
    }
    Ok(records)
}

fn write_failure(dir: &Path, i: u64, scenario: &Scenario, r: &RunResult) -> Result<(), String> {
    let at = |p: &Path, e: &dyn std::fmt::Display| format!("{}: {e}", p.display());
    let toml_path = dir.join(format!("run_{i}.toml"));
    let text = toml::to_string(scenario).map_err(|e| at(&toml_path, &e))?;
    std::fs::write(&toml_path, text).map_err(|e| at(&toml_path, &e))?;
    let pq = dir.join(format!("run_{i}.parquet"));
    telemetry::write_parquet(&r.telemetry, &pq).map_err(|e| at(&pq, &e))
}

/// Minimum, nearest-rank percentiles and maximum of a sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pct {
    pub min: f64,
    pub p5: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
}

impl Pct {
    /// Statistics of the finite values of `values` (all NaN if there is none).
    /// Percentile `p` is the nearest-rank value `sorted[ceil(p n / 100) - 1]`.
    pub fn of(values: &[f64]) -> Pct {
        let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return Pct {
                min: f64::NAN,
                p5: f64::NAN,
                p50: f64::NAN,
                p95: f64::NAN,
                max: f64::NAN,
            };
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let rank = |p: usize| v[(p * n).div_ceil(100).clamp(1, n) - 1];
        Pct {
            min: v[0],
            p5: rank(5),
            p50: rank(50),
            p95: rank(95),
            max: v[n - 1],
        }
    }
}

/// The figures of merit of an RTLS campaign. Percentages are of all runs
/// (crashed runs included); the load and propellant statistics are over the
/// runs that have the value.
#[derive(Clone, Debug, PartialEq)]
pub struct RtlsMetrics {
    pub runs: u64,
    pub landed_pct: f64,
    pub diverted: u64,
    pub aborted: u64,
    /// Runs ending with a non-zero fault code (no fault is injected).
    pub false_fault_runs: u64,
    pub prop_at_contact_kg: Pct,
    pub max_q_pa: Pct,
    pub max_heat_w_m2: Pct,
    pub committed_pct: f64,
    /// `landed_pct >= min_landing_pct`.
    pub pass: bool,
}

pub fn rtls_metrics(records: &[RtlsRecord], t: &RtlsTargets) -> RtlsMetrics {
    let runs = records.len() as u64;
    let count = |f: &dyn Fn(&RtlsRecord) -> bool| records.iter().filter(|r| f(r)).count() as u64;
    let pct = |n: u64| {
        if runs == 0 {
            0.0
        } else {
            100.0 * n as f64 / runs as f64
        }
    };
    let summaries: Vec<&RunSummary> = records.iter().filter_map(|r| r.summary.as_ref()).collect();
    let landed_pct = pct(count(&|r| r.landed));
    RtlsMetrics {
        runs,
        landed_pct,
        diverted: count(&|r| r.diverted),
        aborted: count(&|r| r.summary.is_some_and(|s| s.first_abort_t.is_some())),
        false_fault_runs: count(&|r| r.summary.is_some_and(|s| s.final_status.fault_code != 0)),
        prop_at_contact_kg: Pct::of(
            &summaries
                .iter()
                .filter_map(|s| s.prop_at_contact_kg)
                .collect::<Vec<_>>(),
        ),
        max_q_pa: Pct::of(
            &summaries
                .iter()
                .map(|s| s.peaks.max_q_pa)
                .collect::<Vec<_>>(),
        ),
        max_heat_w_m2: Pct::of(
            &summaries
                .iter()
                .map(|s| s.peaks.max_heat_w_m2)
                .collect::<Vec<_>>(),
        ),
        committed_pct: pct(count(&|r| r.committed)),
        pass: landed_pct >= t.min_landing_pct,
    }
}

/// Header of the RTLS `summary.csv`.
pub const RTLS_CSV_HEADER: &str = "campaign_seed,index,run_seed,alt_m,downrange_m,crossrange_m,speed_mps,fpa_deg,prop_kg,aero_scale,thrust_scale,wind_dir_deg,wind_speed_mps,landed,end,end_t,end_offset_m,end_tilt_deg,failed_legs,prop_at_contact_kg,max_q_pa,max_heat_w_m2,max_specific_force_mps2,committed,diverted,first_abort_t,final_mode,fault_code,error";

fn csv_row(campaign_seed: u64, r: &RtlsRecord) -> String {
    let d = &r.draw;
    let mut f: Vec<String> = vec![
        campaign_seed.to_string(),
        r.index.to_string(),
        r.seed.to_string(),
    ];
    f.extend(
        [
            d.alt_m,
            d.downrange_m,
            d.crossrange_m,
            d.speed_mps,
            d.fpa_deg,
            d.prop_kg,
            d.aero_scale,
            d.thrust_scale,
            d.wind_dir_rad.to_degrees(),
            d.wind_speed_mps,
        ]
        .iter()
        .map(f64::to_string),
    );
    f.push(r.landed.to_string());
    match &r.summary {
        Some(s) => {
            let e = &s.end_state;
            f.extend([
                format!("{:?}", s.end),
                e.t.to_string(),
                e.foot_offset_m.to_string(),
                e.tilt_deg.to_string(),
                e.failed_legs.to_string(),
                s.prop_at_contact_kg
                    .map_or(String::new(), |p| p.to_string()),
                s.peaks.max_q_pa.to_string(),
                s.peaks.max_heat_w_m2.to_string(),
                s.peaks.max_specific_force_mps2.to_string(),
                r.committed.to_string(),
                r.diverted.to_string(),
                s.first_abort_t.map_or(String::new(), |t| t.to_string()),
                format!("{:?}", s.final_status.mode),
                format!("0x{:04x}", s.final_status.fault_code),
            ]);
        }
        None => f.extend(std::iter::repeat_n(String::new(), 14)),
    }
    f.push(
        r.error
            .as_deref()
            .unwrap_or("")
            .replace(',', ";")
            .replace(['\r', '\n'], " "),
    );
    f.join(",")
}

/// The `metrics.txt` text: `key = value` lines.
pub fn rtls_metrics_text(records: &[RtlsRecord], m: &RtlsMetrics, t: &RtlsTargets) -> String {
    let mut s = String::new();
    let mut kv = |k: &str, v: &dyn std::fmt::Display| {
        let _ = writeln!(s, "{k} = {v}");
    };
    kv("runs", &m.runs);
    kv("landed", &records.iter().filter(|r| r.landed).count());
    kv("landed_pct", &m.landed_pct);
    kv("diverted", &m.diverted);
    kv("aborted", &m.aborted);
    kv("false_fault_runs", &m.false_fault_runs);
    kv("committed_pct", &m.committed_pct);
    kv(
        "crashed",
        &records.iter().filter(|r| r.summary.is_none()).count(),
    );
    for (name, p) in [
        ("prop_at_contact_kg", &m.prop_at_contact_kg),
        ("max_q_pa", &m.max_q_pa),
        ("max_heat_w_m2", &m.max_heat_w_m2),
    ] {
        for (k, v) in [
            ("min", p.min),
            ("p5", p.p5),
            ("p50", p.p50),
            ("p95", p.p95),
            ("max", p.max),
        ] {
            kv(&format!("{name}.{k}"), &v);
        }
    }
    for (code, name) in telemetry::END_REASONS {
        let n = records
            .iter()
            .filter(|r| r.summary.is_some_and(|s| s.end.code() == code))
            .count();
        kv(&format!("end_reason.{name}"), &n);
    }
    for (bit, name) in msgs::fault::ALL {
        let n = records
            .iter()
            .filter(|r| {
                r.summary
                    .is_some_and(|s| s.final_status.fault_code & bit != 0)
            })
            .count();
        kv(&format!("fault_bit.{name}"), &n);
    }
    kv("min_landing_pct", &t.min_landing_pct);
    kv("pass", &m.pass);
    s
}

/// Prepares `dir` for a campaign: creates it and empties `dir/failures`.
/// Returns the failures folder.
pub fn prepare_output(dir: &Path) -> io::Result<std::path::PathBuf> {
    std::fs::create_dir_all(dir)?;
    let failures = dir.join("failures");
    match std::fs::remove_dir_all(&failures) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    std::fs::create_dir_all(&failures)?;
    Ok(failures)
}

/// Writes `summary.csv` and `metrics.txt` in `dir`.
pub fn write_rtls_outputs(
    dir: &Path,
    campaign_seed: u64,
    records: &[RtlsRecord],
    m: &RtlsMetrics,
    t: &RtlsTargets,
) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut csv = String::from(RTLS_CSV_HEADER);
    csv.push('\n');
    for r in records {
        csv += &csv_row(campaign_seed, r);
        csv.push('\n');
    }
    std::fs::write(dir.join("summary.csv"), csv)?;
    std::fs::write(dir.join("metrics.txt"), rtls_metrics_text(records, m, t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_row_has_every_column() {
        let n = RTLS_CSV_HEADER.split(',').count();
        let crashed = RtlsRecord::crashed(3, 9, RtlsDraw::default(), "a,b\nc".into());
        let row = csv_row(1, &crashed);
        assert_eq!(row.split(',').count(), n, "{row}");
        assert!(row.ends_with(",a;b c"), "{row}");
    }

    #[test]
    fn pct_nearest_rank() {
        let p = Pct::of(&[3.0, 1.0, 2.0, f64::INFINITY]);
        assert_eq!(
            (p.min, p.p5, p.p50, p.p95, p.max),
            (1.0, 1.0, 2.0, 3.0, 3.0)
        );
        let one = Pct::of(&[7.0]);
        assert_eq!((one.min, one.p5, one.p95, one.max), (7.0, 7.0, 7.0, 7.0));
    }
}
