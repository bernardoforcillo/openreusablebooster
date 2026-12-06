//! `sim-runner run --vehicle <toml> --scenario <toml> [--seed <u64>]
//! [--fsw null|const:<throttle>|gnc|gnc:zem_zev] --out <file.parquet>`
//!
//! Esegue uno scenario, scrive la telemetria in Parquet e stampa un
//! riepilogo su stdout. Errori su stderr con exit code 1.

use clap::{Parser, Subcommand};
use sim_core::scenario::Scenario;
use sim_core::sim::{RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::campaign::config::{LateralCfg, load};
use sim_runner::campaign::report::{M1Metrics, metrics, write_outputs};
use sim_runner::campaign::runner::run_campaign;
use sim_runner::fsw_stubs::FswChoice;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use telemetry::write_parquet;

#[derive(Debug, Parser)]
#[command(name = "sim-runner", version, about = "Simulatore 6DOF di un booster")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Esegue uno scenario e salva la telemetria in Parquet.
    Run(RunArgs),
    /// Runs a Monte Carlo campaign and writes summary, metrics and failures.
    Campaign(CampaignArgs),
}

#[derive(Debug, clap::Args)]
struct RunArgs {
    /// File TOML del veicolo.
    #[arg(long)]
    vehicle: PathBuf,
    /// File TOML dello scenario.
    #[arg(long)]
    scenario: PathBuf,
    /// Seme che sostituisce quello dello scenario.
    #[arg(long)]
    seed: Option<u64>,
    /// Flight software: `null`, `const:<throttle>` with throttle in [0, 1],
    /// `gnc` (cascade lateral law) or `gnc:zem_zev`.
    #[arg(long, default_value = "null")]
    fsw: FswChoice,
    /// File Parquet di uscita (le cartelle mancanti vengono create).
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
    /// Exit with code 3 if the M1 targets are not met.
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
            eprintln!("errore: {msg}");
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

fn summary(name: &str, seed: u64, fsw: FswChoice, r: &RunResult, out: &Path) -> String {
    let mut s = format!(
        "scenario: {name}\nseme: {seed}\nfsw: {fsw}\nmotivo di fine: {:?}\n",
        r.end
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
                "tempo: {:.3} s\nvelocita' al contatto: {:.3} m/s (verticale {:.3} m/s)\n\
                 inclinazione: {:.3} deg\nscarto orizzontale: {:.3} m\n\
                 propellente rimasto: {:.3} kg\n\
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
                "tempo: {:.3} s\nquota finale: {:.3} m\nvelocita' al contatto: n/d\n\
                 inclinazione: n/d\nscarto orizzontale: {:.3} m\n\
                 propellente rimasto: {:.3} kg\n",
                last.t,
                last.altitude,
                last.pos_e.hypot(last.pos_n),
                last.prop_mass
            );
        }
        (None, None) => s += "telemetria vuota\n",
    }
    s += &format!(
        "righe di telemetria: {}\nfile: {}\n",
        r.telemetry.rows.len(),
        out.display()
    );
    s
}

fn campaign(args: &CampaignArgs) -> ExitCode {
    match run_campaign_cli(args) {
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
    let m = metrics(&records, &cfg.targets);
    write_outputs(&args.out, &records, &m).map_err(|e| with_path(&args.out, e))?;
    let mut text = format!(
        "campaign: {}\nruns: {}\nseed: {}\nthreads: {threads}\nlateral law: {:?}\n",
        cfg.name, cfg.runs, cfg.seed, cfg.lateral
    );
    text += &metrics_report(&m);
    text += &format!("output: {}\n", args.out.display());
    Ok((text, m.passed))
}

fn metrics_report(m: &M1Metrics) -> String {
    format!(
        "nominal runs: {}\n  landed: {} ({:.2} %)\n  false aborts: {} ({:.2} %)\n\
         runs with a fault: {}\n  detected: {} ({:.2} %)\n  false aborts before the fault: {}\n  \
         missed but landed: {}\n  aborts blaming another target: {}\nrejected draws: {}\nM1: {}\n",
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
        if m.passed { "PASSED" } else { "NOT PASSED" }
    )
}
