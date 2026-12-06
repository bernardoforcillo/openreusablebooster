//! Interactive window smoke test. Ignored by default because it opens a
//! real window and so needs a desktop:
//! `VIEWER_REQUIRE_GPU=1 cargo test -p viewer --test window -- --ignored`.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use viewer::synth::SynthFlight;

/// Longest the viewer may take to open, draw and close.
const TIMEOUT: Duration = Duration::from_secs(120);

#[test]
#[ignore = "opens a window: needs a desktop"]
fn window_smoke_runs_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("descent.parquet");
    SynthFlight::descent(101).write_parquet(&path).unwrap();

    // Playback starts paused: reaching 30 frames relies on the redraw
    // policy, not on the timeline moving.
    let mut child = Command::new(env!("CARGO_BIN_EXE_viewer"))
        .arg(&path)
        .args(["--exit-after-frames", "30", "--size", "640x400"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > TIMEOUT {
            let _ = child.kill();
            let out = child.wait_with_output().unwrap();
            panic!(
                "viewer still running after {TIMEOUT:?}; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    println!("{}", String::from_utf8_lossy(&out.stdout));
    if status.code() == Some(3) {
        if std::env::var("VIEWER_REQUIRE_GPU").is_ok_and(|v| v == "1") {
            panic!("VIEWER_REQUIRE_GPU=1 but no GPU adapter: {err}");
        }
        println!("SKIP: no GPU adapter ({})", err.trim());
        return;
    }
    assert_eq!(status.code(), Some(0), "{err}");
    assert!(!err.contains("panicked"), "{err}");
}
