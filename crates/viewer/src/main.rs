use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use viewer::camera::{Camera, CameraMode};
use viewer::flight::Flight;
use viewer::gpu::{COLOR_FORMAT, Gpu};
use viewer::offscreen::render_scene_image;
use viewer::render::SceneRenderer;
use viewer::scene::{SceneOptions, build_scene};

/// Visualizzatore 3D dei voli registrati.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// File di telemetria Parquet.
    file: PathBuf,
    /// Render one frame without a window and save it as a PNG.
    #[arg(long, value_name = "PNG")]
    screenshot: Option<PathBuf>,
    /// Screenshot time in seconds (default: start of the flight).
    #[arg(long = "t", value_name = "S", allow_negative_numbers = true)]
    t: Option<f64>,
    /// Screenshot size in pixels.
    #[arg(long, value_name = "WxH", default_value = "1280x720", value_parser = parse_size)]
    size: (u32, u32),
    /// Screenshot camera.
    #[arg(long, value_enum, default_value = "follow")]
    camera: CameraMode,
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
    match &args.screenshot {
        Some(png) => screenshot(&flight, png, args.t, args.size, args.camera),
        None => {
            let (a, b) = flight.t_range();
            let schema = match flight.schema_version {
                Some(v) => format!("v{v}"),
                None => "assente".to_string(),
            };
            println!(
                "righe: {}, t: {a:.2}–{b:.2} s, schema: {schema}",
                flight.len()
            );
            ExitCode::SUCCESS
        }
    }
}

/// Headless screenshot with the chosen camera in its initial setup.
/// Exit codes (Decision 8): 0 ok, 1 write failed, 3 no GPU adapter.
fn screenshot(
    flight: &Flight,
    png: &Path,
    t: Option<f64>,
    (w, h): (u32, u32),
    mode: CameraMode,
) -> ExitCode {
    let gpu = match Gpu::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(3);
        }
    };
    let t = t.unwrap_or(flight.t_range().0);
    let sample = flight.sample(t);
    let mut camera = Camera::for_flight(flight);
    camera.mode = mode;
    let view = camera.view(&sample, w as f32 / h as f32);
    let frame = build_scene(flight, &sample, view, &SceneOptions::default());
    let mut renderer = SceneRenderer::new(&gpu, COLOR_FORMAT);
    let image = render_scene_image(&gpu, &mut renderer, &frame, w, h);
    if let Err(e) = image.write_png(png) {
        eprintln!("error: writing {}: {e}", png.display());
        return ExitCode::from(1);
    }
    println!(
        "screenshot: {} ({w}x{h}, t = {:.2} s)",
        png.display(),
        sample.t
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_size_accepts_and_rejects() {
        assert_eq!(parse_size("320x240"), Ok((320, 240)));
        assert_eq!(parse_size("16x8192"), Ok((16, 8192)));
        for bad in ["0x10", "abc", "10x", "9000x10", "15x100", "x", "100x100x1"] {
            assert!(parse_size(bad).is_err(), "{bad} accepted");
        }
    }
}
