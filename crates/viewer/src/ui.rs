//! egui panels drawn over the scene: status bar, timeline and charts.

use crate::camera::CameraMode;
use crate::charts::ChartSeries;
use crate::flight::Flight;
use crate::palette::{EST_TRAJ, THRUST, TRUE_TRAJ, VELOCITY};
use crate::sample::Sample;
use crate::scene::phase_color;
use crate::state::ViewerState;
use crate::timeline::SPEEDS;
use egui::Color32;
use egui::text::{LayoutJob, TextFormat};
use egui_plot::{GridInput, GridMark, Line, LineStyle, Plot, VLine};

/// Legend of the scene colours shown in the top bar: label and linear RGBA.
pub const LEGEND: [(&str, [f32; 4]); 4] = [
    ("true", TRUE_TRAJ),
    ("estimated", EST_TRAJ),
    ("velocity", VELOCITY),
    ("thrust", THRUST),
];

/// Colour square followed by its label, for one `LEGEND` entry.
fn legend_item(ui: &mut egui::Ui, label: &str, rgba: [f32; 4]) {
    let color: Color32 =
        egui::Rgba::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]).into();
    let side = ui.text_style_height(&egui::TextStyle::Body) * 0.8;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
    ui.painter().rect_filled(rect, 2.0, color);
    ui.label(label);
}

/// Vertical inner margin of the top and bottom bars, in points. Larger than
/// egui's default (2) so that the outer rows of pixels are always plain
/// panel fill.
const BAR_MARGIN_Y: i8 = 6;

/// Width of the chart panel, in points, margins included.
pub const CHARTS_WIDTH: f32 = 360.0;
/// The chart panel is shown only on screens at least this wide, in points,
/// so the scene keeps at least half of the width (Decision 13).
pub const CHARTS_MIN_SCREEN_WIDTH: f32 = 2.0 * CHARTS_WIDTH;
/// Limits of the height of one chart, in points.
const CHART_HEIGHT_MIN: f32 = 20.0;
const CHART_HEIGHT_MAX: f32 = 110.0;

/// Latched faults.
const FAULT: Color32 = Color32::from_rgb(255, 90, 90);

/// Chart line colours.
const ALTITUDE_LINE: Color32 = Color32::from_rgb(255, 225, 90);
const SPEED_LINE: Color32 = Color32::from_rgb(90, 230, 255);
const THROTTLE_CMD_LINE: Color32 = Color32::from_gray(220);
const THROTTLE_ACT_LINE: Color32 = Color32::from_rgb(255, 165, 60);
const EST_ERROR_LINE: Color32 = Color32::from_rgb(240, 90, 240);
const SIGMA_LINE: Color32 = Color32::from_gray(150);
const Q_DYN_LINE: Color32 = Color32::from_rgb(130, 200, 255);
const AOA_LINE: Color32 = Color32::from_rgb(200, 160, 255);
const HEAT_LINE: Color32 = Color32::from_rgb(255, 120, 80);
/// Current-time cursor in every chart.
const CURSOR_LINE: Color32 = Color32::from_rgb(255, 255, 255);

/// Injected fault classes in `fault_active` (sim-core fault injection).
const INJECTED: [(u32, &str); 4] = [(1, "imu"), (2, "gnss"), (4, "radar"), (8, "thrust")];

/// Name of an FSW mode code (`msgs::FswMode::code`).
pub fn mode_name(code: u32) -> &'static str {
    match code {
        0 => "Coast",
        1 => "Ignition",
        2 => "LandingBurn",
        3 => "Touchdown",
        4 => "Abort",
        5 => "Separation",
        6 => "Flip",
        7 => "Boostback",
        8 => "BallisticCoast",
        9 => "EntryBurn",
        10 => "AeroDescent",
        _ => "unknown",
    }
}

/// Name of an end reason code (`telemetry::END_REASONS`).
pub fn end_reason_name(code: u32) -> &'static str {
    match code {
        1 => "timeout",
        2 => "settled",
        3 => "tipped_over",
        4 => "leg_failure",
        5 => "structural_impact",
        6 => "settle_timeout",
        _ => "unknown",
    }
}

/// Colour of the mode name: the trail colour of that phase
/// (`scene::phase_color`), so the status bar reads as the trail's legend.
fn mode_color(code: u32) -> Color32 {
    let [r, g, b] = phase_color(code);
    egui::Rgba::from_rgb(r, g, b).into()
}

/// Names of the bits set in `fault_code`, in bit order, from
/// `msgs::fault::ALL` (Decision 10); unknown bits are `bit N`.
pub fn fault_names(bits: u32) -> Vec<String> {
    (0..u32::BITS)
        .filter(|b| bits & (1 << b) != 0)
        .map(|b| {
            msgs::fault::ALL
                .iter()
                .find(|(mask, _)| *mask == 1 << b)
                .map_or_else(|| format!("bit {b}"), |(_, name)| (*name).to_string())
        })
        .collect()
}

/// Names of the injected fault classes in `fault_active`, in bit order;
/// unknown bits are left out.
pub fn injected_names(bits: u32) -> Vec<&'static str> {
    INJECTED
        .iter()
        .filter(|(mask, _)| bits & mask != 0)
        .map(|(_, name)| *name)
        .collect()
}

/// Status of the flight at one instant, split into the parts the top bar
/// colours separately.
struct Status {
    time: String,
    mode: u32,
    /// `None` without latched faults.
    faults: Option<String>,
    /// `None` when `fault_active` is missing or zero.
    injected: Option<String>,
}

impl Status {
    fn of(sample: &Sample) -> Status {
        let faults = fault_names(sample.fault_code);
        let injected = sample.fault_active.filter(|&b| b != 0).map(|b| {
            let names = injected_names(b);
            if names.is_empty() {
                format!("0x{b:x}")
            } else {
                names.join(", ")
            }
        });
        Status {
            time: format!("t = {:.2} s", sample.t),
            mode: sample.mode,
            faults: (!faults.is_empty()).then(|| faults.join(", ")),
            injected,
        }
    }
}

/// One-line status: time, FSW mode, latched faults and, when present and
/// non-zero, the injected faults. For example
/// `t = 12.34 s | mode: Abort | faults: thrust_deficit | injected: thrust`.
pub fn status_text(sample: &Sample) -> String {
    let s = Status::of(sample);
    let mut text = format!(
        "{} | mode: {} | faults: {}",
        s.time,
        mode_name(s.mode),
        s.faults.as_deref().unwrap_or("none")
    );
    if let Some(inj) = &s.injected {
        text.push_str(&format!(" | injected: {inj}"));
    }
    if let Some(code) = sample.end_reason {
        text.push_str(&format!(" | end: {}", end_reason_name(code)));
    }
    text
}

/// Status parts of `status_text`, with the mode and the faults coloured.
fn status_bar(ui: &mut egui::Ui, sample: &Sample) {
    let s = Status::of(sample);
    ui.label(s.time);
    ui.separator();
    ui.label("mode:");
    ui.colored_label(mode_color(s.mode), mode_name(s.mode));
    ui.separator();
    ui.label("faults:");
    match s.faults {
        Some(f) => ui.colored_label(FAULT, f),
        None => ui.label("none"),
    };
    if let Some(inj) = s.injected {
        ui.separator();
        ui.label("injected:");
        ui.colored_label(FAULT, inj);
    }
    if let Some(code) = sample.end_reason {
        ui.separator();
        ui.label("end:");
        ui.label(end_reason_name(code));
    }
}

/// Height of each of the four charts: what is left after the titles and
/// the three gaps between charts, split in four and limited to
/// `[20, 110]` points.
pub fn chart_height(available: f32, titles: f32, item_spacing: f32) -> f32 {
    chart_height_n(available, titles, item_spacing, 4)
}

/// Height of each of `n` charts (at least 1): what is left after the titles
/// and the `n - 1` gaps between charts, split in `n` and limited to
/// `[20, 110]` points.
pub fn chart_height_n(available: f32, titles: f32, item_spacing: f32, n: usize) -> f32 {
    let n = n.max(1) as f32;
    let h = (available - titles - (n - 1.0) * item_spacing) / n;
    if h.is_nan() {
        CHART_HEIGHT_MIN
    } else {
        h.clamp(CHART_HEIGHT_MIN, CHART_HEIGHT_MAX)
    }
}

/// Speed as shown in the UI: `×0.5`, `×1`, `×10`.
fn speed_label(speed: f64) -> String {
    format!("×{speed}")
}

/// Draws the panels into the root `ui` and returns the central rectangle
/// (in points) they leave free for the scene.
///
/// Panel order matters: `top`, then `bottom`, then `right` (charts, only
/// on screens at least `CHARTS_MIN_SCREEN_WIDTH` wide), so the top and
/// bottom bars span the full width. There is no
/// `CentralPanel`: the scene area must not be egui's, or the pointer would
/// always be over egui and the camera would never get the mouse.
pub fn draw_ui(
    ui: &mut egui::Ui,
    state: &mut ViewerState,
    flight: &Flight,
    sample: &Sample,
) -> egui::Rect {
    let bar_frame = egui::Frame::side_top_panel(ui.style())
        .inner_margin(egui::Margin::symmetric(8, BAR_MARGIN_Y));

    egui::Panel::top("status").frame(bar_frame).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            if !state.file_label.is_empty() {
                ui.label(&state.file_label);
                ui.separator();
            }
            status_bar(ui, sample);
            for (label, rgba) in LEGEND {
                ui.separator();
                legend_item(ui, label, rgba);
            }
            for w in &flight.warnings {
                ui.separator();
                ui.colored_label(egui::Color32::YELLOW, w);
            }
        });
    });

    egui::Panel::bottom("timeline")
        .frame(bar_frame)
        .show(ui, |ui| timeline_bar(ui, state));

    if ui.ctx().content_rect().width() >= CHARTS_MIN_SCREEN_WIDTH {
        let range = (state.playback.t_start, state.playback.t_end);
        egui::Panel::right("charts")
            .exact_size(CHARTS_WIDTH)
            .resizable(false)
            .show(ui, |ui| charts_panel(ui, &state.charts, range, sample.t));
    }

    ui.available_rect_before_wrap()
}

/// Smallest value of the 1-2-5 sequence (`{1, 2, 5}·10^n`) not below `x`;
/// `None` for a non-finite or non-positive `x`.
pub fn nice_ceil(x: f64) -> Option<f64> {
    if !(x.is_finite() && x > 0.0) {
        return None;
    }
    let p = 10f64.powf(x.log10().floor());
    // Relative tolerance: 1000 must stay 1000 despite rounding in log10.
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * p)
        .find(|&v| v >= x * (1.0 - 1e-9))
}

/// Next value of the 1-2-5 sequence after `v` (itself in the sequence).
fn nice_next(v: f64) -> f64 {
    nice_ceil(v * 1.5).unwrap_or(v)
}

/// Y grid of the charts on the 1-2-5 sequence: the thinnest step is the
/// first value not below `input.base_step_size` (the minimum grid spacing),
/// the other two the next values of the sequence. egui_plot's default
/// base-10 grid jumps from 1000 to 10000 m, so a 90-point chart of a 5 km
/// flight only got a label at 0.
pub fn nice_marks(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    let Some(s0) = nice_ceil(input.base_step_size) else {
        return Vec::new();
    };
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) || (hi - lo) / s0 > 1000.0 {
        return Vec::new();
    }
    let s1 = nice_next(s0);
    let s2 = nice_next(s1);
    let first = (lo / s0).ceil() as i64;
    let last = (hi / s0).floor() as i64;
    (first..=last)
        .map(|i| {
            let value = i as f64 * s0;
            let on = |s: f64| ((value / s).round() * s - value).abs() < 1e-6 * s0;
            let step_size = [s2, s1].into_iter().find(|&s| on(s)).unwrap_or(s0);
            GridMark { value, step_size }
        })
        .collect()
}

/// Y tick label: as many decimals as the step needs (0.5 -> one, 2000 ->
/// none).
pub fn axis_label(mark: GridMark) -> String {
    let decimals = (-mark.step_size.log10() - 1e-9).ceil().max(0.0);
    let decimals = if decimals.is_finite() {
        decimals as usize
    } else {
        0
    };
    // `+ 0.0` turns -0 into 0.
    format!("{:.*}", decimals, mark.value + 0.0)
}

/// A text with coloured parts, laid out as one label row.
fn title(ui: &egui::Ui, parts: &[(&str, Color32)]) -> LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let mut job = LayoutJob::default();
    for (text, color) in parts {
        job.append(text, 0.0, TextFormat::simple(font.clone(), *color));
    }
    job
}

/// Four charts (altitude, speed, throttle, estimate error) with a cursor at
/// the current time, sized to fit the panel height and inside a vertical
/// scroll area for when they cannot.
fn charts_panel(ui: &mut egui::Ui, charts: &ChartSeries, t_range: (f64, f64), t: f64) {
    let spacing = ui.spacing().item_spacing.y;
    let title_h = ui.text_style_height(&egui::TextStyle::Body);
    let n = charts.chart_count();
    let height = chart_height_n(
        ui.available_height(),
        n as f32 * (title_h + spacing),
        spacing,
        n,
    );
    let text = ui.visuals().text_color();
    let chart = |id: &str, height: f32| {
        Plot::new(id)
            .height(height)
            .allow_zoom(false)
            .allow_drag(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .allow_double_click_reset(false)
            .include_x(t_range.0)
            .include_x(t_range.1)
            .y_grid_spacer(nice_marks)
            .y_axis_formatter(|mark, _| axis_label(mark))
    };
    let line = |name: &str, points: &[[f64; 2]], color: Color32| {
        Line::new(name, points.to_vec()).color(color)
    };
    let cursor = || VLine::new("t", t).color(CURSOR_LINE).width(1.0);

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.label(title(ui, &[("altitude [m]", ALTITUDE_LINE)]));
        chart("chart_altitude", height).show(ui, |p| {
            p.line(line("altitude", &charts.altitude, ALTITUDE_LINE));
            p.vline(cursor());
        });

        ui.label(title(ui, &[("speed [m/s]", SPEED_LINE)]));
        chart("chart_speed", height).include_y(0.0).show(ui, |p| {
            p.line(line("speed", &charts.speed, SPEED_LINE));
            p.vline(cursor());
        });

        let mut parts = vec![("throttle: ", text), ("command", THROTTLE_CMD_LINE)];
        if charts.throttle_act.is_some() {
            parts.extend([(", ", text), ("response", THROTTLE_ACT_LINE)]);
        }
        ui.label(title(ui, &parts));
        chart("chart_throttle", height)
            .include_y(0.0)
            .include_y(1.0)
            .show(ui, |p| {
                p.line(line("command", &charts.throttle, THROTTLE_CMD_LINE));
                if let Some(act) = &charts.throttle_act {
                    p.line(line("response", act, THROTTLE_ACT_LINE));
                }
                p.vline(cursor());
            });

        let mut parts = vec![("estimate error [m]", EST_ERROR_LINE)];
        if charts.pos_sigma3.is_some() {
            parts.extend([(", ", text), ("3σ", SIGMA_LINE)]);
        }
        ui.label(title(ui, &parts));
        let response = chart("chart_estimate", height)
            .include_y(0.0)
            .show(ui, |p| {
                if let Some(err) = &charts.est_error {
                    p.line(line("error", err, EST_ERROR_LINE));
                }
                if let Some(sigma) = &charts.pos_sigma3 {
                    p.line(line("3σ", sigma, SIGMA_LINE).style(LineStyle::dashed_dense()));
                }
                p.vline(cursor());
            });
        if charts.est_error.is_none() {
            ui.painter().text(
                response.response.rect.center(),
                egui::Align2::CENTER_CENTER,
                "no estimate",
                egui::TextStyle::Body.resolve(ui.style()),
                text,
            );
        }

        // v6 return-arc charts, when the columns are present.
        for (id, label, points, color) in [
            (
                "chart_q_dyn",
                "dynamic pressure [kPa]",
                &charts.q_dyn_kpa,
                Q_DYN_LINE,
            ),
            (
                "chart_aoa",
                "angle of attack [deg]",
                &charts.aoa_deg,
                AOA_LINE,
            ),
            (
                "chart_heat",
                "heating proxy [kW/m²]",
                &charts.heat_kw_m2,
                HEAT_LINE,
            ),
        ] {
            let Some(points) = points else { continue };
            ui.label(title(ui, &[(label, color)]));
            chart(id, height).include_y(0.0).show(ui, |p| {
                p.line(line(label, points, color));
                p.vline(cursor());
            });
        }
    });
}

/// Full-width time slider above a row of playback and view controls.
fn timeline_bar(ui: &mut egui::Ui, state: &mut ViewerState) {
    let pb = &mut state.playback;
    let (t_start, t_end) = (pb.t_start, pb.t_end);

    ui.spacing_mut().slider_width = ui.available_width();
    let mut t = pb.t;
    let slider = egui::Slider::new(&mut t, t_start..=t_end).show_value(false);
    // A single-instant flight has nothing to scrub.
    if ui.add_enabled(t_end > t_start, slider).changed() {
        pb.seek(t);
    }

    ui.horizontal_wrapped(|ui| {
        let label = if pb.playing { "Pause" } else { "Play" };
        if ui.button(label).clicked() {
            pb.toggle();
        }
        ui.label(format!("{:.2} / {:.2} s", pb.t, t_end));
        egui::ComboBox::from_id_salt("speed")
            .selected_text(speed_label(pb.speed))
            .show_ui(ui, |ui| {
                for s in SPEEDS {
                    ui.selectable_value(&mut pb.speed, s, speed_label(s));
                }
            });
        ui.separator();
        ui.checkbox(&mut state.scene.trajectory, "trajectory");
        ui.checkbox(&mut state.scene.estimate, "estimate");
        ui.checkbox(&mut state.scene.vectors, "vectors");
        ui.separator();
        ui.radio_value(&mut state.camera.mode, CameraMode::Follow, "follow");
        ui.radio_value(&mut state.camera.mode, CameraMode::Orbit, "orbit");
        ui.checkbox(&mut state.camera.follow_auto, "chase")
            .on_hover_text("follow camera behind the velocity (the mouse turns it off)");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::synth::{Col, SynthFlight};

    #[test]
    fn legend_labels_present() {
        let get = |name: &str| LEGEND.iter().find(|(l, _)| *l == name).map(|(_, c)| *c);
        assert_eq!(get("true"), Some(TRUE_TRAJ));
        assert_eq!(get("estimated"), Some(EST_TRAJ));
        assert_eq!(get("velocity"), Some(VELOCITY));
        assert_eq!(get("thrust"), Some(THRUST));
    }

    #[test]
    fn mode_names() {
        assert_eq!(mode_name(0), "Coast");
        assert_eq!(mode_name(2), "LandingBurn");
        assert_eq!(mode_name(4), "Abort");
        assert_eq!(mode_name(9), "EntryBurn");
        assert_eq!(mode_name(11), "unknown");
    }

    #[test]
    fn mode_names_match_fsw_codes() {
        use msgs::FswMode;
        for m in [
            FswMode::Coast,
            FswMode::Ignition,
            FswMode::LandingBurn,
            FswMode::Touchdown,
            FswMode::Abort,
            FswMode::Separation,
            FswMode::Flip,
            FswMode::Boostback,
            FswMode::BallisticCoast,
            FswMode::EntryBurn,
            FswMode::AeroDescent,
        ] {
            assert_eq!(mode_name(m.code()), format!("{m:?}"));
        }
    }

    #[test]
    fn fault_names_decode_bits() {
        assert!(fault_names(0).is_empty());
        assert_eq!(
            fault_names(0x080 | 0x200),
            ["thrust_deficit", "nav_divergence"]
        );
        assert_eq!(fault_names(0x800), ["engine_out"]);
        assert_eq!(fault_names(0x1_0000), ["bit 16"]);
        assert_eq!(fault_names(0x8000_0001), ["imu_accel_stuck", "bit 31"]);
    }

    #[test]
    fn injected_fault_names() {
        assert_eq!(injected_names(0b1111), ["imu", "gnss", "radar", "thrust"]);
        assert_eq!(injected_names(0b0100), ["radar"]);
        assert!(injected_names(0x10).is_empty());
    }

    #[test]
    fn status_text_contents() {
        let mut s = SynthFlight::descent(3);
        s.set("mode", Col::U32(vec![4; 3]))
            .set("fault_code", Col::U32(vec![0x80; 3]))
            .set("fault_active", Col::U32(vec![8; 3]));
        let text = status_text(&s.flight().sample(0.1));
        assert_eq!(
            text,
            "t = 0.10 s | mode: Abort | faults: thrust_deficit | injected: thrust"
        );

        let mut s = SynthFlight::descent(3);
        s.set("mode", Col::U32(vec![0; 3]));
        let text = status_text(&s.flight().sample(0.0));
        assert!(text.contains("mode: Coast"), "{text}");
        assert!(text.contains("faults: none"), "{text}");
        assert!(!text.contains("injected"), "{text}");

        // fault_active present but zero: nothing injected to show.
        let mut s = SynthFlight::descent(3);
        s.set("fault_active", Col::U32(vec![0; 3]));
        let text = status_text(&s.flight().sample(0.0));
        assert!(!text.contains("injected"), "{text}");
    }

    #[test]
    fn end_reason_names_match_telemetry() {
        for (c, n) in telemetry::END_REASONS {
            assert_eq!(end_reason_name(c), n);
        }
        assert_eq!(end_reason_name(0), "unknown");
    }

    #[test]
    fn status_shows_the_end_reason() {
        let mut s = SynthFlight::descent(3);
        s.set("end_reason", Col::U32(vec![0, 0, 2]));
        let text = status_text(&s.flight().sample(0.1));
        assert!(text.ends_with("| end: settled"), "{text}");
        let text = status_text(&SynthFlight::descent(3).flight().sample(0.1));
        assert!(!text.contains("end:"), "{text}");
    }

    #[test]
    fn chart_height_fits_and_clamps() {
        // 4·h + titles + 3·spacing fills the available height.
        let h = chart_height(400.0, 80.0, 4.0);
        assert!((4.0 * h + 80.0 + 12.0 - 400.0).abs() < 1e-3, "{h}");
        assert_eq!(chart_height(2000.0, 80.0, 4.0), 110.0);
        assert_eq!(chart_height(50.0, 80.0, 4.0), 20.0);
        assert_eq!(chart_height(f32::NAN, 80.0, 4.0), 20.0);
        // Seven charts (the v6 aero series present).
        let h = chart_height_n(700.0, 140.0, 4.0, 7);
        assert!((7.0 * h + 140.0 + 24.0 - 700.0).abs() < 1e-3, "{h}");
        assert_eq!(chart_height_n(400.0, 80.0, 4.0, 0), 110.0);
    }

    #[test]
    fn mode_colour_is_the_trail_colour() {
        for code in [0, 2, 4, 7, 10, 42] {
            let [r, g, b] = phase_color(code);
            let want: Color32 = egui::Rgba::from_rgb(r, g, b).into();
            assert_eq!(mode_color(code), want);
        }
        assert_ne!(mode_color(7), mode_color(8));
    }

    #[test]
    fn nice_ceil_follows_one_two_five() {
        let cases = [
            (1.0, 1.0),
            (1.01, 2.0),
            (2.5, 5.0),
            (6.0, 10.0),
            (490.0, 500.0),
            (1000.0, 1000.0),
            (1100.0, 2000.0),
            (0.03, 0.05),
            (0.1, 0.1),
        ];
        for (x, want) in cases {
            let got = nice_ceil(x).expect("positive");
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{x} -> {got}, want {want}"
            );
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(nice_ceil(bad), None, "{bad}");
        }
        assert!((nice_next(2.0) - 5.0).abs() < 1e-12);
        assert!((nice_next(5.0) - 10.0).abs() < 1e-12);
        assert!((nice_next(1000.0) - 2000.0).abs() < 1e-9);
    }

    #[test]
    fn nice_marks_for_a_5km_chart() {
        // ~60 m per point and 8-point minimum spacing: 500 m thin lines,
        // 1000 and 2000 m stronger ones.
        let marks = nice_marks(GridInput {
            bounds: (-250.0, 5250.0),
            base_step_size: 490.0,
        });
        let values: Vec<f64> = marks.iter().map(|m| m.value).collect();
        assert_eq!(values.len(), 11, "{values:?}");
        assert_eq!(values[0], 0.0);
        assert_eq!(*values.last().unwrap(), 5000.0);
        let step = |v: f64| marks.iter().find(|m| m.value == v).unwrap().step_size;
        assert_eq!(step(500.0), 500.0);
        assert_eq!(step(1000.0), 1000.0);
        assert_eq!(step(2000.0), 2000.0);
        assert_eq!(step(0.0), 2000.0);
        assert!(
            nice_marks(GridInput {
                bounds: (0.0, 1.0),
                base_step_size: 0.0,
            })
            .is_empty()
        );
        assert!(
            nice_marks(GridInput {
                bounds: (f64::NAN, 1.0),
                base_step_size: 0.1,
            })
            .is_empty()
        );
    }

    #[test]
    fn axis_labels_have_the_decimals_of_the_step() {
        let mark = |value, step_size| GridMark { value, step_size };
        assert_eq!(axis_label(mark(4000.0, 2000.0)), "4000");
        assert_eq!(axis_label(mark(0.5, 0.5)), "0.5");
        assert_eq!(axis_label(mark(1.0, 1.0)), "1");
        assert_eq!(axis_label(mark(0.05, 0.05)), "0.05");
        assert_eq!(axis_label(mark(-10.0, 10.0)), "-10");
        assert_eq!(axis_label(mark(-0.0, 1.0)), "0");
    }

    #[test]
    fn speed_labels() {
        assert_eq!(speed_label(0.5), "×0.5");
        assert_eq!(speed_label(1.0), "×1");
        assert_eq!(speed_label(10.0), "×10");
    }
}
