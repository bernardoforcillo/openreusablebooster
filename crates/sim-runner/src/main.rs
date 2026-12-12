//! `sim-runner run --vehicle <toml> --scenario <toml> [--seed <u64>]
//! [--fsw null|const:<throttle>|gnc|gnc:zem_zev] --out <file.parquet>`
//!
//! Runs a scenario, writes the telemetry to Parquet and prints a
//! summary on stdout. Errors go to stderr with exit code 1.

use clap::{Parser, Subcommand};
use msgs::FswMode;
use sim_core::scenario::Scenario;
use sim_core::sim::{EndReason, RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::campaign::config::{LateralCfg, load};
use sim_runner::campaign::report::{M1Metrics, metrics, write_outputs};
use sim_runner::campaign::rtls::{
    Pct, RtlsMetrics, load_rtls, prepare_output, rtls_metrics, run_rtls_campaign,
    write_rtls_outputs,
};
use sim_runner::campaign::runner::run_campaign;
use sim_runner::campaign::{CampaignKind, campaign_kind};
use sim_runner::fsw_stubs::FswChoice;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use telemetry::write_parquet;

#[derive(Debug, Parser)]
#[command(name = "sim-runner", version, about = "6-DOF booster simulator")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Runs a scenario and saves the telemetry to Parquet.
    Run(RunArgs),
    /// Runs a Monte Carlo campaign and writes summary, metrics and failures.
    Campaign(CampaignArgs),
}

#[derive(Debug, clap::Args)]
struct RunArgs {
    /// Vehicle TOML file.
    #[arg(long)]
    vehicle: PathBuf,
    /// Scenario TOML file.
    #[arg(long)]
    scenario: PathBuf,
    /// Seed overriding the scenario one.
    #[arg(long)]
    seed: Option<u64>,
    /// Flight software: `null`, `const:<throttle>` with throttle in [0, 1],
    /// `gnc` (cascade lateral law) or `gnc:zem_zev`.
    #[arg(long, default_value = "null")]
    fsw: FswChoice,
    /// Output Parquet file (missing directories are created).
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, clap::Args)]
struct CampaignArgs {
    /// Vehicle TOML file.
    #[arg(long)]
    vehicle: PathBuf,
    /// Campaign TOML file.
    #[arg(long)]
    campaign: PathBuf,
    /// Number of runs (replaces the campaign file).
    #[arg(long)]
    runs: Option<u64>,
    /// Campaign seed (replaces the campaign file).
    #[arg(long)]
    seed: Option<u64>,
    /// Worker threads (default: available parallelism).
    #[arg(long)]
    threads: Option<usize>,
    /// Lateral guidance law (replaces the campaign file).
    #[arg(long, value_parser = parse_lateral)]
    lateral: Option<LateralCfg>,
    /// Exit with code 3 if the targets of the campaign are not met.
    #[arg(long)]
    require_pass: bool,
    /// Output folder (summary.csv, metrics.txt, failures/).
    #[arg(long)]
    out: PathBuf,
}

fn parse_lateral(s: &str) -> Result<LateralCfg, String> {
    match s {
        "cascade" => Ok(LateralCfg::Cascade),
        "zem_zev" => Ok(LateralCfg::ZemZev),
        _ => Err(format!("expected 'cascade' or 'zem_zev', found '{s}'")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(args) => run(&args),
        Command::Campaign(args) => return campaign(&args),
    };
    match result {
        Ok(summary) => {
            print!("{summary}");
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

fn with_path(path: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", path.display())
}

fn run(args: &RunArgs) -> Result<String, String> {
    let vehicle = VehicleConfig::load(&args.vehicle).map_err(|e| with_path(&args.vehicle, e))?;
    let mut scenario = Scenario::load(&args.scenario).map_err(|e| with_path(&args.scenario, e))?;
    if let Some(seed) = args.seed {
        scenario.seed = seed;
    }
    let seed = scenario.seed;
    let name = scenario.name.clone();
    let mut sim = Simulation::new(vehicle.clone(), scenario).map_err(|e| {
        format!(
            "{} + {}: {e}",
            args.vehicle.display(),
            args.scenario.display()
        )
    })?;
    let mut fsw = args.fsw.build(&vehicle, &sim)?;
    let result = sim.run(fsw.as_mut());
    if let Some(dir) = args.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| with_path(&args.out, e))?;
    }
    write_parquet(&result.telemetry, &args.out).map_err(|e| with_path(&args.out, e))?;
    Ok(summary(&name, seed, args.fsw, &result, &args.out))
}

/// End reason for the summary. After an abort the run still ends on a
/// physical reason (a safed vehicle can come to rest on its legs): the note
/// keeps it from reading as a nominal landing.
fn end_reason_text(end: EndReason, mode: FswMode) -> String {
    if mode == FswMode::Abort {
        format!("{end:?} (after abort)")
    } else {
        format!("{end:?}")
    }
}

fn summary(name: &str, seed: u64, fsw: FswChoice, r: &RunResult, out: &Path) -> String {
    let mut s = format!(
        "scenario: {name}\nseed: {seed}\nfsw: {fsw}\nend reason: {}\n",
        end_reason_text(r.end, r.final_status.mode)
    );
    s += &format!(
        "final mode: {:?}
fault code: 0x{:04x}
first abort: {}
",
        r.final_status.mode,
        r.final_status.fault_code,
        r.first_abort_t
            .map_or_else(|| "-".to_string(), |t| format!("{t:.2} s"))
    );
    match (&r.touchdown, r.telemetry.rows.last()) {
        (Some(td), _) => {
            s += &format!(
                "time: {:.3} s\ntouchdown speed: {:.3} m/s (vertical {:.3} m/s)\n\
                 tilt: {:.3} deg\nhorizontal offset: {:.3} m\n\
                 propellant left: {:.3} kg\n\
                 CG altitude at contact (base on the ground): {:.3} m\n",
                td.t,
                td.vel_enu.norm(),
                td.vel_enu.z,
                td.tilt_deg,
                td.horiz_offset_m,
                td.prop_mass,
                td.cg_alt
            );
        }
        (None, Some(last)) => {
            s += &format!(
                "time: {:.3} s\nfinal altitude: {:.3} m\ntouchdown speed: n/a\n\
                 tilt: n/a\nhorizontal offset: {:.3} m\n\
                 propellant left: {:.3} kg\n",
                last.t,
                last.altitude,
                last.pos_e.hypot(last.pos_n),
                last.prop_mass
            );
        }
        (None, None) => s += "empty telemetry\n",
    }
    if r.touchdown.is_some() {
        let e = &r.end_state;
        s += &format!(
            "end state: tilt {:.2} deg, foot offset {:.2} m, failed legs {:#06b}, peak leg load {:.0} N
",
            e.tilt_deg, e.foot_offset_m, e.failed_legs, e.peak_leg_load_n
        );
    }
    s += &format!(
        "telemetry rows: {}\nfile: {}\n",
        r.telemetry.rows.len(),
        out.display()
    );
    s
}

fn campaign(args: &CampaignArgs) -> ExitCode {
    let result = campaign_kind(&args.campaign).and_then(|kind| match kind {
        CampaignKind::M1 => run_campaign_cli(args),
        CampaignKind::Rtls => run_rtls_cli(args),
    });
    match result {
        Ok((text, passed)) => {
            print!("{text}");
            if args.require_pass && !passed {
                ExitCode::from(3)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

fn run_campaign_cli(args: &CampaignArgs) -> Result<(String, bool), String> {
    let vehicle = VehicleConfig::load(&args.vehicle).map_err(|e| with_path(&args.vehicle, e))?;
    let (mut cfg, base) = load(&args.campaign)?;
    if let Some(runs) = args.runs {
        cfg.runs = runs;
    }
    if let Some(seed) = args.seed {
        cfg.seed = seed;
    }
    if let Some(lateral) = args.lateral {
        cfg.lateral = lateral;
    }
    cfg.validate().map_err(|e| format!("campaign: {e}"))?;
    let threads = args
        .threads
        .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
        .unwrap_or(1)
        .max(1);
    let records = run_campaign(&cfg, &vehicle, &base, threads)?;
    let m = metrics(&records, &cfg.targets, &cfg.success);
    write_outputs(&args.out, &records, &m, &cfg.success).map_err(|e| with_path(&args.out, e))?;
    let mut text = format!(
        "campaign: {}\nruns: {}\nseed: {}\nthreads: {threads}\nlateral law: {:?}\n",
        cfg.name, cfg.runs, cfg.seed, cfg.lateral
    );
    text += &metrics_report(&m);
    text += &format!("output: {}\n", args.out.display());
    Ok((text, m.passed))
}

fn run_rtls_cli(args: &CampaignArgs) -> Result<(String, bool), String> {
    let vehicle = VehicleConfig::load(&args.vehicle).map_err(|e| with_path(&args.vehicle, e))?;
    let (mut cfg, base) = load_rtls(&args.campaign)?;
    if let Some(runs) = args.runs {
        cfg.runs = runs;
    }
    if let Some(seed) = args.seed {
        cfg.seed = seed;
    }
    cfg.validate().map_err(|e| format!("campaign: {e}"))?;
    let lateral = args.lateral.unwrap_or(LateralCfg::Cascade);
    let threads = args
        .threads
        .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
        .unwrap_or(1)
        .max(1);
    let failures = prepare_output(&args.out).map_err(|e| with_path(&args.out, e))?;
    let records = run_rtls_campaign(
        &cfg,
        &vehicle,
        &base,
        lateral.into(),
        threads,
        Some(&failures),
    )?;
    let m = rtls_metrics(&records, &cfg.targets);
    write_rtls_outputs(&args.out, cfg.seed, &records, &m, &cfg.targets)
        .map_err(|e| with_path(&args.out, e))?;
    let mut text = format!(
        "campaign: {} (rtls)\nruns: {}\nseed: {}\nthreads: {threads}\nlateral law: {lateral:?}\n",
        cfg.name, cfg.runs, cfg.seed
    );
    text += &rtls_report(&m, cfg.targets.min_landing_pct);
    text += &format!("output: {}\n", args.out.display());
    Ok((text, m.pass))
}

fn rtls_report(m: &RtlsMetrics, min_landing_pct: f64) -> String {
    let p = |name: &str, unit: &str, s: &Pct| {
        format!(
            "{name} ({unit}): min {:.1}, p5 {:.1}, p50 {:.1}, p95 {:.1}, max {:.1}\n",
            s.min, s.p5, s.p50, s.p95, s.max
        )
    };
    format!(
        "landed: {:.2} % (target {min_landing_pct:.2} %)\ndiverted: {}\naborted: {}\n\
         runs with a fault bit: {}\ncommitted: {:.2} %\n{}{}{}RTLS: {}\n",
        m.landed_pct,
        m.diverted,
        m.aborted,
        m.false_fault_runs,
        m.committed_pct,
        p("propellant at contact", "kg", &m.prop_at_contact_kg),
        p("max q", "Pa", &m.max_q_pa),
        p("max heating", "W/m^2", &m.max_heat_w_m2),
        if m.pass { "PASSED" } else { "NOT PASSED" }
    )
}

fn metrics_report(m: &M1Metrics) -> String {
    format!(
        "nominal runs: {}\n  landed: {} ({:.2} %)\n  false aborts: {} ({:.2} %)\n\
         runs with a fault: {}\n  detected: {} ({:.2} %)\n  false aborts before the fault: {}\n  \
         missed but landed: {}\n  aborts blaming another target: {}\nrejected draws: {}\n\
           first contact within old thresholds: {} ({:.2} %)\n{}M1: {}\n",
        m.nominal_runs,
        m.landed,
        m.landing_pct,
        m.false_aborts_nominal,
        m.false_abort_pct,
        m.fault_runs,
        m.detected,
        m.detection_pct,
        m.false_aborts_fault_runs,
        m.missed_landed,
        m.wrong_target_aborts,
        m.rejected_draws,
        m.first_contact_within,
        m.first_contact_within_pct,
        telemetry::END_REASONS
            .iter()
            .map(|(code, name)| format!(
                "  end reason {name}: {}
",
                m.nominal_end_reasons[*code as usize - 1]
            ))
            .collect::<String>(),
        if m.passed { "PASSED" } else { "NOT PASSED" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_reason_notes_an_abort() {
        assert_eq!(
            end_reason_text(EndReason::Settled, FswMode::Abort),
            "Settled (after abort)"
        );
        assert_eq!(
            end_reason_text(EndReason::TippedOver, FswMode::Abort),
            "TippedOver (after abort)"
        );
        assert_eq!(
            end_reason_text(EndReason::Settled, FswMode::Touchdown),
            "Settled"
        );
        assert_eq!(
            end_reason_text(EndReason::Timeout, FswMode::Coast),
            "Timeout"
        );
    }
}
