mod common;

use common::{UP, is_booster, still};
use std::fs::File;
use std::io::BufReader;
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

#[test]
fn cli_writes_screenshot() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("still.parquet");
    still([0.0, 0.0, 1000.0], UP).write_parquet(&path).unwrap();
    let png_path = dir.path().join("out.png");
    let out = viewer()
        .arg(&path)
        .args(["--screenshot"])
        .arg(&png_path)
        .args(["--t", "0.05", "--size", "320x240"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(3) {
        if std::env::var("VIEWER_REQUIRE_GPU").is_ok_and(|v| v == "1") {
            panic!("VIEWER_REQUIRE_GPU=1 but no GPU adapter: {err}");
        }
        println!("SKIP: no GPU adapter ({})", err.trim());
        return;
    }
    assert_eq!(out.status.code(), Some(0), "{err}");
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("screenshot: "), "{s}");
    assert!(s.contains("(320x240, t = 0.05 s)"), "{s}");

    let decoder = png::Decoder::new(BufReader::new(File::open(&png_path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!((info.width, info.height), (320, 240));
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let i = ((120 * 320 + 160) * 4) as usize;
    let p = [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]];
    assert!(is_booster(p), "centre pixel {p:?}");
}

#[test]
fn cli_camera_option() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("still.parquet");
    still([0.0, 0.0, 1000.0], UP).write_parquet(&path).unwrap();
    let png_path = dir.path().join("orbit.png");
    let bad = viewer()
        .arg(&path)
        .args(["--camera", "sideways"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));

    let out = viewer()
        .arg(&path)
        .args(["--screenshot"])
        .arg(&png_path)
        .args(["--size", "320x240", "--camera", "orbit"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(3) {
        if std::env::var("VIEWER_REQUIRE_GPU").is_ok_and(|v| v == "1") {
            panic!("VIEWER_REQUIRE_GPU=1 but no GPU adapter: {err}");
        }
        println!("SKIP: no GPU adapter ({})", err.trim());
        return;
    }
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert!(png_path.exists());
}
