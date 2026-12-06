//! `sim-runner run --vehicle <toml> --scenario <toml> [--seed <u64>]
//! [--fsw null|const:<throttle>|gnc|gnc:zem_zev] --out <file.parquet>`
//!
//! Esegue uno scenario, scrive la telemetria in Parquet e stampa un
//! riepilogo su stdout. Errori su stderr con exit code 1.

use clap::{Parser, Subcommand};
use sim_core::scenario::Scenario;
use sim_core::sim::{RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(args) => run(&args),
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
                 propellente rimasto: {:.3} kg\n",
                td.t,
                td.vel_enu.norm(),
                td.vel_enu.z,
                td.tilt_deg,
                td.horiz_offset_m,
                td.prop_mass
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
