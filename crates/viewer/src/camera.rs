//! Camera con origine flottante.
//!
//! Il mondo e' in `f64` (ENU del pad); la matrice di vista si costruisce in
//! `f64` con l'occhio nell'origine e sulla GPU arrivano solo posizioni
//! relative all'occhio in `f32` (`rel`). Cosi' a 2000 km dal pad un
//! centimetro resta un centimetro.
//!
//! Profondita' reverse-Z con proiezione infinita: il piano vicino va a 1,
//! l'infinito a 0 (`Depth32Float`, clear a 0, confronto `Greater`).

use crate::mesh::{BOOSTER_CG_X_M, BOOSTER_LENGTH_M};
use crate::sample::Sample;
use glam::{DVec3, Mat4, Vec3, Vec4};
use std::f64::consts::PI;

/// Campo visivo verticale: 45°.
pub const FOVY_RAD: f32 = std::f32::consts::FRAC_PI_4;

/// Distanza del piano vicino.
pub const NEAR_M: f32 = 0.5;

/// Vista pronta per il disegno: occhio nel mondo e matrice
/// vista-proiezione che agisce su coordinate relative all'occhio.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    pub eye: DVec3,
    pub view_proj: Mat4,
}

/// Vista da `eye` verso `target`, con +Z (Su) in alto.
///
/// Se la direzione e' (quasi) parallela a Z si usa +Y come alto. Se `target`
/// coincide con `eye` o la direzione non e' finita si guarda a Nord: e' un
/// errore del chiamante, ma la matrice resta finita.
///
/// Un `aspect` non finito o `<= 0` e' un errore del chiamante (chi disegna
/// salta la scena prima, Decisione 13): `debug_assert!` e ripiego su 1.0.
pub fn camera_view(eye: DVec3, target: DVec3, aspect: f32) -> CameraView {
    debug_assert!(
        aspect.is_finite() && aspect > 0.0,
        "aspect non valido: {aspect}"
    );
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let dir = (target - eye).normalize_or_zero();
    let dir = if dir.is_finite() && dir != DVec3::ZERO {
        dir
    } else {
        DVec3::Y
    };
    let up = if dir.cross(DVec3::Z).length() < 1e-6 {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let view = glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, dir, up);
    let proj =
        glam::camera::rh::proj::directx::perspective_infinite_reverse(FOVY_RAD, aspect, NEAR_M);
    CameraView {
        eye,
        view_proj: proj * view.as_mat4(),
    }
}

impl CameraView {
    /// Posizione relativa all'occhio, sottratta in `f64` e poi ridotta a `f32`.
    pub fn rel(&self, world: DVec3) -> Vec3 {
        (world - self.eye).as_vec3()
    }

    /// Coordinate NDC (x, y in [-1, 1] nel campo visivo, z reverse-Z);
    /// `None` se il punto e' dietro la camera o non finito.
    pub fn project(&self, world: DVec3) -> Option<Vec3> {
        let clip = self.view_proj * Vec4::from((self.rel(world), 1.0));
        if !clip.is_finite() || clip.w <= 0.0 {
            return None;
        }
        Some(clip.truncate() / clip.w)
    }

    /// Pixel (origine in alto a sinistra) in un'immagine `width × height`.
    pub fn to_pixel(&self, world: DVec3, width: u32, height: u32) -> Option<(f32, f32)> {
        let ndc = self.project(world)?;
        let x = (ndc.x + 1.0) * 0.5 * width as f32;
        let y = (1.0 - ndc.y) * 0.5 * height as f32;
        Some((x, y))
    }
}

/// Camera orbitale attorno a un punto: azimut da Est in senso antiorario,
/// elevazione sopra l'orizzonte, distanza in metri.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    pub yaw_rad: f64,
    pub pitch_rad: f64,
    pub distance_m: f64,
}

impl Orbit {
    /// Inseguimento: la camera sta a sud, 10° sopra, a 120 m, e guarda a nord.
    pub const FOLLOW_DEFAULT: Orbit = Orbit {
        yaw_rad: -PI / 2.0,
        pitch_rad: 10.0 * PI / 180.0,
        distance_m: 120.0,
    };

    /// Posizione dell'occhio per il punto osservato `focus`.
    pub fn eye(&self, focus: DVec3) -> DVec3 {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let (sp, cp) = self.pitch_rad.sin_cos();
        focus + self.distance_m * DVec3::new(cp * cy, cp * sy, sp)
    }
}

/// Centro geometrico del booster: la telemetria da' il baricentro, che sta
/// a `BOOSTER_CG_X_M` dall'ugello lungo l'asse corpo +x.
pub fn booster_focus(sample: &Sample) -> DVec3 {
    sample.pos + sample.att * DVec3::new(BOOSTER_LENGTH_M / 2.0 - BOOSTER_CG_X_M, 0.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_z_near_is_one_far_is_zero() {
        let v = camera_view(DVec3::ZERO, DVec3::new(0.0, 1.0, 0.0), 1.0);
        let near = v.project(DVec3::new(0.0, 0.5, 0.0)).unwrap();
        assert!((near.z - 1.0).abs() < 1e-5, "near z = {}", near.z);
        let far = v.project(DVec3::new(0.0, 1e7, 0.0)).unwrap();
        assert!(far.z > 0.0 && far.z < 1e-6, "far z = {}", far.z);
        assert!(v.project(DVec3::new(0.0, -10.0, 0.0)).is_none());
    }

    #[test]
    fn relative_precision_far_from_origin() {
        let eye = DVec3::new(1e6, 2e6 - 120.0, 5000.0);
        let v = camera_view(eye, DVec3::new(1e6, 2e6, 5000.0), 1.0);
        let d = v.rel(DVec3::new(1e6 + 0.01, 2e6, 5000.0)) - v.rel(DVec3::new(1e6, 2e6, 5000.0));
        assert!(
            (d - Vec3::new(0.01, 0.0, 0.0)).abs().max_element() < 1e-6,
            "d = {d}"
        );
    }

    #[test]
    fn orbit_view_centers_focus() {
        let focus = DVec3::new(1e6, 2e6, 5000.0);
        let eye = Orbit::FOLLOW_DEFAULT.eye(focus);
        assert!(eye.y < focus.y);
        let v = camera_view(eye, focus, 1.5);
        let p = v.project(focus).unwrap();
        assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5, "p = {p}");
        let (px, py) = v.to_pixel(focus, 320, 240).unwrap();
        assert!((px - 160.0).abs() < 1e-2 && (py - 120.0).abs() < 1e-2);
    }

    #[test]
    fn look_straight_down_is_finite() {
        let v = camera_view(DVec3::new(0.0, 0.0, 100.0), DVec3::ZERO, 1.5);
        assert!(v.view_proj.is_finite(), "{:?}", v.view_proj);
        let p = v.project(DVec3::ZERO).unwrap();
        assert!(p.x.abs() < 1e-6 && p.y.abs() < 1e-6);
        // Occhio coincidente col bersaglio: matrice comunque finita.
        let v = camera_view(DVec3::ONE, DVec3::ONE, 1.0);
        assert!(v.view_proj.is_finite());
    }

    #[test]
    fn booster_focus_is_geometric_center() {
        let f = crate::synth::SynthFlight::descent(2).flight();
        let s = f.sample(0.0);
        // Muso in su: il centro sta 5.6 m sopra il baricentro.
        let c = booster_focus(&s);
        assert!(
            (c - (s.pos + DVec3::new(0.0, 0.0, 5.6))).length() < 1e-9,
            "{c}"
        );
    }
}
