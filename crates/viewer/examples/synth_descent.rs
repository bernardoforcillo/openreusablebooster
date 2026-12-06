//! Writes a synthetic descent: `synth_descent <OUT.parquet> [ROWS]`.

use std::path::PathBuf;
use viewer::synth::SynthFlight;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next().map(PathBuf::from) else {
        eprintln!("usage: synth_descent <OUT.parquet> [ROWS]");
        std::process::exit(2);
    };
    let rows = match args.next() {
        None => 101,
        Some(s) => s.parse().unwrap_or_else(|_| {
            eprintln!("invalid ROWS: {s}");
            std::process::exit(2);
        }),
    };
    if let Err(e) = SynthFlight::descent(rows).write_parquet(&out) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
