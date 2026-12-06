//! Descrizione della scena di un frame, costruita sulla CPU.
//!
//! Tutte le matrici modello sono relative all'occhio (origine flottante):
//! la traslazione e' `view.rel(p)`, calcolata in `f64` e ridotta a `f32`.

use crate::camera::CameraView;
use crate::flight::Flight;
use crate::sample::Sample;
use glam::{DVec3, Mat4, Vec3};

/// Lato del quadrato di terreno, centrato sotto l'occhio.
const GROUND_SIZE_M: f32 = 200_000.0;
/// Raggio della piattaforma.
const PAD_RADIUS_M: f32 = 30.0;
/// Quota della piattaforma sopra il terreno (evita lo z-fighting).
const PAD_HEIGHT_M: f64 = 0.05;

/// Mesh disponibili al renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    Booster,
    Ground,
    Pad,
}

/// Un disegno di mesh con la sua matrice modello (relativa all'occhio).
#[derive(Clone, Copy, Debug)]
pub struct MeshDraw {
    pub mesh: MeshKind,
    pub model: Mat4,
    pub unlit: bool,
}

/// Elementi facoltativi della scena.
#[derive(Clone, Copy, Debug)]
pub struct SceneOptions {
    pub trajectory: bool,
    pub estimate: bool,
    pub vectors: bool,
}

impl Default for SceneOptions {
    fn default() -> Self {
        SceneOptions {
            trajectory: true,
            estimate: true,
            vectors: true,
        }
    }
}

/// Tutto cio' che serve per disegnare un frame.
#[derive(Clone, Debug)]
pub struct SceneFrame {
    pub view: CameraView,
    pub draws: Vec<MeshDraw>,
}

/// Costruisce la scena all'istante `sample` vista da `view`.
///
/// `flight` e `opts` servono dal Task 6 (traiettorie, vettori).
pub fn build_scene(
    _flight: &Flight,
    sample: &Sample,
    view: CameraView,
    _opts: &SceneOptions,
) -> SceneFrame {
    let eye = view.eye;
    let mut draws = vec![
        MeshDraw {
            mesh: MeshKind::Ground,
            model: Mat4::from_translation(view.rel(DVec3::new(eye.x, eye.y, 0.0)))
                * Mat4::from_scale(Vec3::new(GROUND_SIZE_M, GROUND_SIZE_M, 1.0)),
            unlit: false,
        },
        MeshDraw {
            mesh: MeshKind::Pad,
            model: Mat4::from_translation(view.rel(DVec3::new(0.0, 0.0, PAD_HEIGHT_M)))
                * Mat4::from_scale(Vec3::new(PAD_RADIUS_M, PAD_RADIUS_M, 1.0)),
            unlit: false,
        },
    ];
    if sample.pos.is_finite() && sample.att.is_finite() {
        draws.push(MeshDraw {
            mesh: MeshKind::Booster,
            model: Mat4::from_translation(view.rel(sample.pos))
                * Mat4::from_quat(sample.att.as_quat()),
            unlit: false,
        });
    }
    SceneFrame { view, draws }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Orbit, booster_focus, camera_view};
    use crate::synth::{Col, SynthFlight};

    fn find(frame: &SceneFrame, kind: MeshKind) -> Option<MeshDraw> {
        frame.draws.iter().copied().find(|d| d.mesh == kind)
    }

    #[test]
    fn scene_places_booster_relative_to_eye() {
        let f = SynthFlight::descent(2).place([1e6, 2e6, 5000.0]).flight();
        let s = f.sample(0.0);
        let focus = booster_focus(&s);
        let view = camera_view(Orbit::FOLLOW_DEFAULT.eye(focus), focus, 1.5);
        let frame = build_scene(&f, &s, view, &SceneOptions::default());
        let booster = find(&frame, MeshKind::Booster).expect("booster");
        assert_eq!(booster.model.w_axis.truncate(), view.rel(s.pos));
        assert!(booster.model.w_axis.truncate().length() < 200.0);
        let ground = find(&frame, MeshKind::Ground).expect("terreno");
        assert_eq!(
            ground.model.w_axis.truncate(),
            Vec3::new(0.0, 0.0, -view.eye.z as f32)
        );
        assert!(find(&frame, MeshKind::Pad).is_some());
    }

    #[test]
    fn booster_not_drawn_when_position_not_finite() {
        let mut synth = SynthFlight::descent(2);
        synth.set("pos_e", Col::F64(vec![f64::NAN, 0.0]));
        let f = synth.flight();
        let s = f.sample(0.0);
        assert!(!s.pos.is_finite());
        let view = camera_view(DVec3::new(0.0, -200.0, 100.0), DVec3::ZERO, 1.5);
        let frame = build_scene(&f, &s, view, &SceneOptions::default());
        assert!(find(&frame, MeshKind::Booster).is_none());
        assert!(find(&frame, MeshKind::Ground).is_some());
        assert!(find(&frame, MeshKind::Pad).is_some());
        assert!(frame.draws.iter().all(|d| d.model.is_finite()));
    }
}
