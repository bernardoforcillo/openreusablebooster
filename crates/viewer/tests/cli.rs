use std::process::Command;
use viewer::synth::SynthFlight;

fn viewer() -> Command {
    Command::new(env!("CARGO_BIN_EXE_viewer"))
}

#[test]
fn cli_reports_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    let out = viewer()
        .arg(dir.path().join("inesistente.parquet"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("inesistente.parquet"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
}

#[test]
fn cli_prints_summary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.parquet");
    SynthFlight::descent(101).write_parquet(&path).unwrap();
    let out = viewer().arg(&path).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("righe: 101"), "{s}");
    assert!(s.contains("schema: v2"), "{s}");
}
