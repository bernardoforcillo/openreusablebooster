//! egui panels drawn over the scene: status bar and timeline.

use crate::camera::CameraMode;
use crate::flight::Flight;
use crate::sample::Sample;
use crate::state::ViewerState;
use crate::timeline::SPEEDS;

/// Vertical inner margin of the top and bottom bars, in points. Larger than
/// egui's default (2) so that the outer rows of pixels are always plain
/// panel fill.
const BAR_MARGIN_Y: i8 = 6;

/// Speed as shown in the UI: `×0.5`, `×1`, `×10`.
fn speed_label(speed: f64) -> String {
    format!("×{speed}")
}

/// Draws the panels into the root `ui` and returns the central rectangle
/// (in points) they leave free for the scene.
///
/// Panel order matters: `top`, then `bottom` (and, from Task 8, `right`),
/// so the top and bottom bars span the full width. There is no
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
            ui.label(format!("t = {:.2} s", sample.t));
            for w in &flight.warnings {
                ui.separator();
                ui.colored_label(egui::Color32::YELLOW, w);
            }
        });
    });

    egui::Panel::bottom("timeline")
        .frame(bar_frame)
        .show(ui, |ui| timeline_bar(ui, state));

    ui.available_rect_before_wrap()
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
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_labels() {
        assert_eq!(speed_label(0.5), "×0.5");
        assert_eq!(speed_label(1.0), "×1");
        assert_eq!(speed_label(10.0), "×10");
    }
}
