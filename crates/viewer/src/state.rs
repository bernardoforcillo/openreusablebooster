//! Viewer state shared by the window and the offscreen render.

use crate::camera::Camera;
use crate::charts::{ChartSeries, chart_series};
use crate::flight::Flight;
use crate::scene::SceneOptions;
use crate::timeline::Playback;

/// Everything the UI can change between frames.
pub struct ViewerState {
    pub playback: Playback,
    pub camera: Camera,
    pub scene: SceneOptions,
    pub show_ui: bool,
    pub file_label: String,
    /// Chart series, computed once when the flight is opened.
    pub charts: ChartSeries,
}

/// Points per chart series: enough for a 360-point-wide panel, cheap to
/// redraw every frame.
pub const CHART_POINTS: usize = 2000;

impl ViewerState {
    /// Paused at the start of the flight, follow camera, default scene
    /// options, panels shown.
    pub fn new(flight: &Flight, file_label: &str) -> ViewerState {
        let (t_start, t_end) = flight.t_range();
        ViewerState {
            playback: Playback::new(t_start, t_end),
            camera: Camera::for_flight(flight),
            scene: SceneOptions::default(),
            show_ui: true,
            file_label: file_label.to_string(),
            charts: chart_series(flight, CHART_POINTS),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::CameraMode;
    use crate::synth::SynthFlight;

    #[test]
    fn viewer_state_starts_at_flight_start() {
        let flight = SynthFlight::descent(101).flight();
        let s = ViewerState::new(&flight, "descent.parquet");
        assert_eq!(s.playback.t, 0.0);
        assert_eq!(s.playback.t_start, 0.0);
        assert!(
            (s.playback.t_end - 10.0).abs() < 1e-9,
            "{}",
            s.playback.t_end
        );
        assert!(!s.playback.playing);
        assert_eq!(s.camera.mode, CameraMode::Follow);
        assert!(s.show_ui);
        assert!(s.scene.trajectory && s.scene.estimate && s.scene.vectors);
        assert_eq!(s.file_label, "descent.parquet");
        assert_eq!(s.charts, chart_series(&flight, CHART_POINTS));
        assert_eq!(s.charts.altitude.len(), 101);
    }
}
