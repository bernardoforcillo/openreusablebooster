use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;

/// Visualizzatore 3D dei voli registrati.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// File di telemetria Parquet.
    file: PathBuf,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match viewer::flight::load_flight(&args.file) {
        Ok(flight) => {
            let (a, b) = flight.t_range();
            let schema = match flight.schema_version {
                Some(v) => format!("v{v}"),
                None => "assente".to_string(),
            };
            println!(
                "righe: {}, t: {a:.2}–{b:.2} s, schema: {schema}",
                flight.len()
            );
            for w in &flight.warnings {
                eprintln!("avviso: {w}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("errore: {e}");
            ExitCode::from(1)
        }
    }
}
