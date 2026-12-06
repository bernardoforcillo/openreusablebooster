mod common;

use common::{UP, is_booster, still};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;
use viewer::synth::SynthFlight;

/// Decodes an RGBA PNG into `(width, height, bytes)`.
fn read_png(path: &Path) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(BufReader::new(File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

/// `true` (after printing `SKIP`) when the viewer exited with code 3 (no
/// GPU adapter) and `VIEWER_REQUIRE_GPU` is not set.
fn skipped_for_gpu(out: &std::process::Output) -> bool {
    if out.status.code() != Some(3) {
        return false;
    }
    let err = String::from_utf8_lossy(&out.stderr);
    if std::env::var("VIEWER_REQUIRE_GPU").is_ok_and(|v| v == "1") {
        panic!("VIEWER_REQUIRE_GPU=1 but no GPU adapter: {err}");
    }
    println!("SKIP: no GPU adapter ({})", err.trim());
    true
}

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
    // Without `--info` (or `--screenshot`) the viewer opens a window.
    let out = viewer().arg(&path).arg("--info").output().unwrap();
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
        .args(["--t", "0.05", "--size", "320x240", "--no-ui"])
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

#[test]
fn cli_camera_flag_changes_image() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("descent.parquet");
    let mut synth = SynthFlight::descent(101);
    // No thrust arrow and no estimate cross over the centre of the image.
    synth.engine(false, 0.0, 0.0);
    for k in ["est_valid", "est_pos_e", "est_pos_n", "est_pos_u"] {
        synth.remove(k);
    }
    synth.write_parquet(&path).unwrap();
    let mut shots = Vec::new();
    for camera in ["follow", "orbit"] {
        let png_path = dir.path().join(format!("{camera}.png"));
        let out = viewer()
            .arg(&path)
            .arg("--screenshot")
            .arg(&png_path)
            .args([
                "--t", "5", "--size", "320x240", "--no-ui", "--camera", camera,
            ])
            .output()
            .unwrap();
        if skipped_for_gpu(&out) {
            return;
        }
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{camera}: {err}");
        shots.push(read_png(&png_path));
    }
    let (w, h, follow) = &shots[0];
    assert_eq!((*w, *h), (320, 240));
    assert!(
        follow != &shots[1].2,
        "follow and orbit images are identical"
    );
    let i = ((120 * 320 + 160) * 4) as usize;
    let p = [follow[i], follow[i + 1], follow[i + 2], follow[i + 3]];
    assert!(is_booster(p), "follow centre pixel {p:?}");
}

#[test]
fn tiny_size_with_ui_does_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("still.parquet");
    still([0.0, 0.0, 1000.0], UP).write_parquet(&path).unwrap();
    let png_path = dir.path().join("out.png");
    let out = viewer()
        .arg(&path)
        .arg("--screenshot")
        .arg(&png_path)
        .args(["--size", "16x16"])
        .output()
        .unwrap();
    if skipped_for_gpu(&out) {
        return;
    }
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    let (w, h, _) = read_png(&png_path);
    assert_eq!((w, h), (16, 16));
}
