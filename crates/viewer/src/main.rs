use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use viewer::app::{AppError, WindowOptions};
use viewer::camera::CameraMode;
use viewer::flight::Flight;
use viewer::frame::FrameRenderer;
use viewer::gpu::{COLOR_FORMAT, Gpu};
use viewer::offscreen::render_frame_image;
use viewer::state::ViewerState;

/// Visualizzatore 3D dei voli registrati.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// File di telemetria Parquet.
    file: PathBuf,
    /// Render one frame without a window and save it as a PNG.
    #[arg(long, value_name = "PNG")]
    screenshot: Option<PathBuf>,
    /// Print a summary of the file (rows, time range, schema) and exit.
    #[arg(long, conflicts_with = "screenshot")]
    info: bool,
    /// Start time in seconds (default: start of the flight).
    #[arg(long = "t", value_name = "S", allow_negative_numbers = true)]
    t: Option<f64>,
    /// Size in pixels of the screenshot, or initial size of the window.
    #[arg(long, value_name = "WxH", default_value = "1280x720", value_parser = parse_size)]
    size: (u32, u32),
    /// Initial camera.
    #[arg(long, value_enum, default_value = "follow")]
    camera: CameraMode,
    /// Scene only, without the panels (`h` toggles them in the window).
    #[arg(long)]
    no_ui: bool,
    /// Close the window after this many frames (smoke tests).
    #[arg(long, value_name = "N", hide = true)]
    exit_after_frames: Option<u32>,
}

/// Allowed side lengths for `--size`.
const SIZE_RANGE: std::ops::RangeInclusive<u32> = 16..=8192;

/// `"WxH"` → `(W, H)`, each side in `16..=8192`.
pub fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once('x')
        .ok_or_else(|| format!("invalid size: {s:?} (expected WxH, for example 1280x720)"))?;
    let side = |v: &str| -> Result<u32, String> {
        let n: u32 = v
            .parse()
            .map_err(|_| format!("invalid side: {v:?} in {s:?}"))?;
        if SIZE_RANGE.contains(&n) {
            Ok(n)
        } else {
            Err(format!(
                "side {n} outside {}..={} in {s:?}",
                SIZE_RANGE.start(),
                SIZE_RANGE.end()
            ))
        }
    };
    Ok((side(w)?, side(h)?))
}

/// Start time from `--t`: `None` is the start of the flight; values outside
/// the range are clamped to it and non-finite ones become the start, both
/// with a warning.
pub fn resolve_time(requested: Option<f64>, t_range: (f64, f64)) -> (f64, Option<String>) {
    let (a, b) = t_range;
    let Some(t) = requested else {
        return (a, None);
    };
    if !t.is_finite() {
        return (a, Some(format!("--t {t} is not finite: using {a:.2}")));
    }
    if t < a || t > b {
        let used = t.clamp(a, b);
        return (
            used,
            Some(format!(
                "--t {t} outside the range [{a:.2}, {b:.2}] s: using {used:.2}"
            )),
        );
    }
    (t, None)
}

fn main() -> ExitCode {
    let args = Args::parse();
    let flight = match viewer::flight::load_flight(&args.file) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("errore: {e}");
            return ExitCode::from(1);
        }
    };
    for w in &flight.warnings {
        eprintln!("avviso: {w}");
    }
    if args.info {
        let (a, b) = flight.t_range();
        let schema = match flight.schema_version {
            Some(v) => format!("v{v}"),
            None => "assente".to_string(),
        };
        println!(
            "righe: {}, t: {a:.2}–{b:.2} s, schema: {schema}",
            flight.len()
        );
        return ExitCode::SUCCESS;
    }
    let mut state = ViewerState::new(&flight, &file_label(&args.file));
    // Apply the flags before drawing: the state starts at t_start with the
    // follow camera.
    let (t0, warning) = resolve_time(args.t, flight.t_range());
    if let Some(w) = warning {
        eprintln!("warning: {w}");
    }
    state.playback.seek(t0);
    state.camera.mode = args.camera;
    state.show_ui = !args.no_ui;
    match &args.screenshot {
        Some(png) => screenshot(&flight, &mut state, png, args.size),
        None => {
            let opts = WindowOptions {
                size: args.size,
                exit_after_frames: args.exit_after_frames,
            };
            match viewer::app::run(flight, state, opts) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    // Exit codes as for the screenshot: 3 without a usable GPU.
                    match e {
                        AppError::Gpu(_) => ExitCode::from(3),
                        _ => ExitCode::from(1),
                    }
                }
            }
        }
    }
}

/// File name shown in the status bar (the whole path if it has none).
fn file_label(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// Headless screenshot of the frame described by `state`, panels included
/// unless `state.show_ui` is false (Decision 8).
/// Exit codes: 0 ok, 1 write failed, 3 no GPU adapter.
fn screenshot(
    flight: &Flight,
    state: &mut ViewerState,
    png: &Path,
    (w, h): (u32, u32),
) -> ExitCode {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(3);
        }
    };
    let mut fr = FrameRenderer::new(&gpu, COLOR_FORMAT);
    let (image, _) = render_frame_image(&gpu, &mut fr, state, flight, w, h);
    if let Err(e) = image.write_png(png) {
        eprintln!("error: writing {}: {e}", png.display());
        return ExitCode::from(1);
    }
    println!(
        "screenshot: {} ({w}x{h}, t = {:.2} s)",
        png.display(),
        state.playback.t
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_time_clamps_with_warning() {
        let r = (0.0, 33.94);
        assert_eq!(resolve_time(None, r), (0.0, None));
        assert_eq!(resolve_time(Some(15.0), r), (15.0, None));
        let (t, w) = resolve_time(Some(99.0), r);
        assert_eq!(t, 33.94);
        let w = w.expect("warning");
        assert!(w.contains("99") && w.contains("33.94"), "{w}");
        let (t, w) = resolve_time(Some(-5.0), r);
        assert_eq!(t, 0.0);
        assert!(w.is_some());
        let (t, w) = resolve_time(Some(f64::NAN), r);
        assert_eq!(t, 0.0);
        assert!(w.is_some());
        assert!(resolve_time(Some(f64::INFINITY), r).1.is_some());
    }

    #[test]
    fn parse_size_accepts_and_rejects() {
        assert_eq!(parse_size("320x240"), Ok((320, 240)));
        assert_eq!(parse_size("16x8192"), Ok((16, 8192)));
        for bad in ["0x10", "abc", "10x", "9000x10", "15x100", "x", "100x100x1"] {
            assert!(parse_size(bad).is_err(), "{bad} accepted");
        }
    }
}
