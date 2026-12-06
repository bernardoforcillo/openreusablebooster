//! Keyboard bindings and the state changes they trigger.
//!
//! The window only calls `key_action` when egui does not want the keyboard
//! (`EventResponse.consumed` false and `ctx.egui_wants_keyboard_input()`
//! false): otherwise, after a click on `Play`, Space would also press the
//! focused button (a double toggle) and the arrows would also move the
//! focused slider.

use crate::state::ViewerState;
use winit::keyboard::{Key, NamedKey};

/// What a key does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    TogglePlay,
    /// Seek by this many seconds of flight time.
    Nudge(f64),
    Home,
    End,
    Faster,
    Slower,
    ToggleCamera,
    ToggleTrajectory,
    ToggleEstimate,
    ToggleVectors,
    ToggleUi,
}

/// Seconds per arrow press, without and with Shift.
const NUDGE_S: f64 = 1.0;
const NUDGE_SHIFT_S: f64 = 10.0;

/// Key → action. Characters are compared case-insensitively: with Shift or
/// Caps Lock winit delivers `"C"` or `"T"`.
pub fn key_action(key: &Key, shift: bool) -> Option<Action> {
    let step = if shift { NUDGE_SHIFT_S } else { NUDGE_S };
    match key {
        Key::Named(NamedKey::Space) => Some(Action::TogglePlay),
        Key::Named(NamedKey::ArrowRight) => Some(Action::Nudge(step)),
        Key::Named(NamedKey::ArrowLeft) => Some(Action::Nudge(-step)),
        Key::Named(NamedKey::Home) => Some(Action::Home),
        Key::Named(NamedKey::End) => Some(Action::End),
        Key::Character(s) => match s.to_lowercase().as_str() {
            " " => Some(Action::TogglePlay),
            "+" | "]" => Some(Action::Faster),
            "-" | "[" => Some(Action::Slower),
            "c" => Some(Action::ToggleCamera),
            "t" => Some(Action::ToggleTrajectory),
            "e" => Some(Action::ToggleEstimate),
            "v" => Some(Action::ToggleVectors),
            "h" => Some(Action::ToggleUi),
            _ => None,
        },
        _ => None,
    }
}

impl ViewerState {
    /// Applies a keyboard action.
    pub fn apply(&mut self, a: Action) {
        let p = &mut self.playback;
        match a {
            Action::TogglePlay => p.toggle(),
            Action::Nudge(dt) => p.nudge(dt),
            Action::Home => p.seek(p.t_start),
            Action::End => p.seek(p.t_end),
            Action::Faster => p.faster(),
            Action::Slower => p.slower(),
            Action::ToggleCamera => self.camera.toggle_mode(),
            Action::ToggleTrajectory => self.scene.trajectory = !self.scene.trajectory,
            Action::ToggleEstimate => self.scene.estimate = !self.scene.estimate,
            Action::ToggleVectors => self.scene.vectors = !self.scene.vectors,
            Action::ToggleUi => self.show_ui = !self.show_ui,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::CameraMode;
    use crate::synth::SynthFlight;

    fn ch(s: &str) -> Key {
        Key::Character(s.into())
    }

    #[test]
    fn key_bindings_map_actions() {
        use Action::*;
        let named = |k| Key::Named(k);
        assert_eq!(key_action(&named(NamedKey::Space), false), Some(TogglePlay));
        assert_eq!(
            key_action(&named(NamedKey::ArrowRight), false),
            Some(Nudge(1.0))
        );
        assert_eq!(
            key_action(&named(NamedKey::ArrowRight), true),
            Some(Nudge(10.0))
        );
        assert_eq!(
            key_action(&named(NamedKey::ArrowLeft), false),
            Some(Nudge(-1.0))
        );
        assert_eq!(
            key_action(&named(NamedKey::ArrowLeft), true),
            Some(Nudge(-10.0))
        );
        assert_eq!(key_action(&named(NamedKey::Home), false), Some(Home));
        assert_eq!(key_action(&named(NamedKey::End), false), Some(End));
        assert_eq!(key_action(&ch("c"), false), Some(ToggleCamera));
        assert_eq!(key_action(&ch("C"), true), Some(ToggleCamera));
        assert_eq!(key_action(&ch("T"), false), Some(ToggleTrajectory));
        assert_eq!(key_action(&ch("e"), false), Some(ToggleEstimate));
        assert_eq!(key_action(&ch("v"), false), Some(ToggleVectors));
        assert_eq!(key_action(&ch("H"), true), Some(ToggleUi));
        assert_eq!(key_action(&ch("]"), false), Some(Faster));
        assert_eq!(key_action(&ch("+"), true), Some(Faster));
        assert_eq!(key_action(&ch("["), false), Some(Slower));
        assert_eq!(key_action(&ch("-"), false), Some(Slower));
        assert_eq!(key_action(&ch("x"), false), None);
        assert_eq!(key_action(&named(NamedKey::Escape), false), None);
    }

    #[test]
    fn apply_actions_update_state() {
        let flight = SynthFlight::descent(101).flight();
        let mut s = ViewerState::new(&flight, "descent.parquet");
        s.apply(Action::End);
        assert!((s.playback.t - 10.0).abs() < 1e-9, "{}", s.playback.t);
        s.apply(Action::Nudge(-1.0));
        assert!((s.playback.t - 9.0).abs() < 1e-9, "{}", s.playback.t);
        s.apply(Action::Home);
        assert_eq!(s.playback.t, 0.0);
        s.apply(Action::ToggleCamera);
        assert_eq!(s.camera.mode, CameraMode::Orbit);
        s.apply(Action::ToggleEstimate);
        assert!(!s.scene.estimate);
        s.apply(Action::ToggleTrajectory);
        assert!(!s.scene.trajectory);
        s.apply(Action::ToggleVectors);
        assert!(!s.scene.vectors);
        s.apply(Action::TogglePlay);
        assert!(s.playback.playing);
        s.apply(Action::Faster);
        assert_eq!(s.playback.speed, 2.0);
        s.apply(Action::Slower);
        s.apply(Action::Slower);
        assert_eq!(s.playback.speed, 0.5);
        s.apply(Action::ToggleUi);
        assert!(!s.show_ui);
    }
}
