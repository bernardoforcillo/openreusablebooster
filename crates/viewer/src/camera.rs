//! Camera with a floating origin.
//!
//! The world is in `f64` (pad ENU); the view matrix is built in
//! `f64` with the eye at the origin, and only eye-relative positions in
//! `f32` (`rel`) reach the GPU. So 2000 km from the pad a
//! centimetre stays a centimetre.
//!
//! Reverse-Z depth with an infinite projection: the near plane maps to 1,
//! infinity to 0 (`Depth32Float`, clear to 0, `Greater` compare).

use crate::flight::Flight;
use crate::mesh::BOOSTER_LENGTH_M;
use crate::sample::Sample;
use glam::{DVec3, Mat4, Vec3, Vec4};
use std::f64::consts::PI;

/// Vertical field of view: 45°.
pub const FOVY_RAD: f32 = std::f32::consts::FRAC_PI_4;

/// Near-plane distance.
pub const NEAR_M: f32 = 0.5;

/// View ready for drawing: eye in the world and the
/// view-projection matrix acting on eye-relative coordinates.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    pub eye: DVec3,
    pub view_proj: Mat4,
}

/// View from `eye` towards `target`, with +Z (Up) as up.
///
/// If the direction is (nearly) parallel to Z, +Y is used as up. If `target`
/// coincides with `eye` or the direction is not finite, it looks North: that is a
/// caller error, but the matrix stays finite.
///
/// A non-finite `aspect` or one `<= 0` is a caller error (the drawing code
/// skips the scene first, Decision 13): `debug_assert!` and fall back to 1.0.
pub fn camera_view(eye: DVec3, target: DVec3, aspect: f32) -> CameraView {
    debug_assert!(
        aspect.is_finite() && aspect > 0.0,
        "invalid aspect: {aspect}"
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
    /// Position relative to the eye, subtracted in `f64` and then reduced to `f32`.
    pub fn rel(&self, world: DVec3) -> Vec3 {
        (world - self.eye).as_vec3()
    }

    /// NDC coordinates (x, y in [-1, 1] inside the field of view, z reverse-Z);
    /// `None` if the point is behind the camera or not finite.
    pub fn project(&self, world: DVec3) -> Option<Vec3> {
        let clip = self.view_proj * Vec4::from((self.rel(world), 1.0));
        if !clip.is_finite() || clip.w <= 0.0 {
            return None;
        }
        Some(clip.truncate() / clip.w)
    }

    /// Pixel (origin at top left) in a `width × height` image.
    pub fn to_pixel(&self, world: DVec3, width: u32, height: u32) -> Option<(f32, f32)> {
        let ndc = self.project(world)?;
        let x = (ndc.x + 1.0) * 0.5 * width as f32;
        let y = (1.0 - ndc.y) * 0.5 * height as f32;
        Some((x, y))
    }
}

/// Orbit camera around a point: azimuth from East counter-clockwise,
/// elevation above the horizon, distance in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    pub yaw_rad: f64,
    pub pitch_rad: f64,
    pub distance_m: f64,
}

impl Orbit {
    /// Chase: the camera sits to the south, 10° up, at 120 m, looking north.
    pub const FOLLOW_DEFAULT: Orbit = Orbit {
        yaw_rad: -PI / 2.0,
        pitch_rad: 10.0 * PI / 180.0,
        distance_m: 120.0,
    };

    /// Eye position for the observed point `focus`.
    pub fn eye(&self, focus: DVec3) -> DVec3 {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let (sp, cp) = self.pitch_rad.sin_cos();
        focus + self.distance_m * DVec3::new(cp * cy, cp * sy, sp)
    }
}

/// Shortest chase distance of the automatic follow camera.
pub const FOLLOW_MIN_DISTANCE_M: f64 = 120.0;
/// Longest chase distance of the automatic follow camera.
pub const FOLLOW_MAX_DISTANCE_M: f64 = 5000.0;
/// Chase distance per m/s of speed.
const FOLLOW_SECONDS: f64 = 3.0;
/// Height of the eye above the line behind the velocity, as a fraction of
/// the chase distance.
const FOLLOW_UP_FRACTION: f64 = 0.3;
/// Below this speed the velocity has no usable direction.
const FOLLOW_MIN_SPEED_MPS: f64 = 1.0;

/// Offset of the eye from the target of the automatic follow camera: chase
/// distance `d = clamp(3 * speed, 120, 5000)` m behind the velocity and
/// `0.3 d` up, so `eye = target - v_hat d + up 0.3 d`. Below 1 m/s (or with
/// a non-finite velocity) the old fixed chase: 120 m from the south, 10° up
/// (`Orbit::FOLLOW_DEFAULT`).
pub fn follow_offset(vel_enu: [f64; 3]) -> [f64; 3] {
    let v = DVec3::from_array(vel_enu);
    let speed = v.length();
    if !(speed.is_finite() && speed >= FOLLOW_MIN_SPEED_MPS) {
        return Orbit::FOLLOW_DEFAULT.eye(DVec3::ZERO).to_array();
    }
    let d = (FOLLOW_SECONDS * speed).clamp(FOLLOW_MIN_DISTANCE_M, FOLLOW_MAX_DISTANCE_M);
    (-v / speed * d + DVec3::Z * FOLLOW_UP_FRACTION * d).to_array()
}

/// Orbit parameters that put the eye at `offset` from the focus. A zero or
/// non-finite offset gives `Orbit::FOLLOW_DEFAULT`.
pub fn orbit_from_offset(offset: DVec3) -> Orbit {
    let d = offset.length();
    if !(d.is_finite() && d > 0.0) {
        return Orbit::FOLLOW_DEFAULT;
    }
    Orbit {
        yaw_rad: offset.y.atan2(offset.x),
        pitch_rad: (offset.z / d)
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD),
        distance_m: d.clamp(MIN_DISTANCE_M, MAX_DISTANCE_M),
    }
}

/// Geometric centre of the booster: the telemetry gives the CG, which is
/// `sample.cg_to_base` from the nozzle along the body +x axis.
pub fn booster_focus(sample: &Sample) -> DVec3 {
    sample.pos + sample.att * DVec3::new(BOOSTER_LENGTH_M / 2.0 - sample.cg_to_base, 0.0, 0.0)
}

/// Closest the camera may get to its focus.
pub const MIN_DISTANCE_M: f64 = 5.0;
/// Farthest the camera may get from its focus.
pub const MAX_DISTANCE_M: f64 = 2.0e6;
/// Elevation limit (89°): at ±90° the view direction would be parallel to
/// the up axis.
pub const MAX_PITCH_RAD: f64 = 89.0 * PI / 180.0;

/// Mouse rotation rate, radians per pixel.
const ROTATE_RAD_PER_PX: f64 = 0.005;
/// Distance factor per wheel line (positive lines zoom in).
const ZOOM_PER_LINE: f64 = 0.9;
/// Margin of the orbit fit around the bounding sphere.
const ORBIT_FIT_MARGIN: f64 = 1.2;
/// Minimum initial distance of the orbit camera.
const ORBIT_MIN_FIT_M: f64 = 50.0;

impl Orbit {
    /// Mouse drag: `yaw -= 0.005·dx`, `pitch += 0.005·dy`, pitch limited to
    /// ±`MAX_PITCH_RAD`. Non-finite input is ignored.
    pub fn rotate(&mut self, dx_px: f64, dy_px: f64) {
        if !(dx_px.is_finite() && dy_px.is_finite()) {
            return;
        }
        self.yaw_rad -= ROTATE_RAD_PER_PX * dx_px;
        self.pitch_rad =
            (self.pitch_rad + ROTATE_RAD_PER_PX * dy_px).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
    }

    /// Mouse wheel: `distance *= 0.9^lines`, limited to
    /// `[MIN_DISTANCE_M, MAX_DISTANCE_M]`. Non-finite input is ignored.
    pub fn zoom(&mut self, wheel_lines: f64) {
        if !wheel_lines.is_finite() {
            return;
        }
        self.distance_m = (self.distance_m * ZOOM_PER_LINE.powf(wheel_lines))
            .clamp(MIN_DISTANCE_M, MAX_DISTANCE_M);
    }
}

/// Which camera is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CameraMode {
    /// Chase camera centred on the booster.
    Follow,
    /// Fixed-target camera framing the whole trajectory and the pad.
    Orbit,
}

/// Both cameras, each keeping its own parameters across mode switches.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub mode: CameraMode,
    /// `Follow` chases the velocity (`follow_offset`) while this is set;
    /// the first mouse rotation or zoom in `Follow` (`active_mut_at`)
    /// clears it and hands over to the manual `follow` orbit.
    pub follow_auto: bool,
    pub follow: Orbit,
    pub orbit: Orbit,
    pub orbit_target: DVec3,
}

impl Camera {
    /// `Follow` mode with `FOLLOW_DEFAULT`. The orbit camera looks at the
    /// centre of the AABB of `bounds() ∪ {pad origin}` from the south, 20°
    /// above the horizon, far enough for the bounding sphere (radius `r`,
    /// half the AABB diagonal) to fit the vertical field of view with a 20%
    /// margin: `clamp(1.2·r / sin(FOVY/2), 50, MAX_DISTANCE_M)`. The fit
    /// assumes aspect >= 1 (the horizontal field is then at least as wide).
    pub fn for_flight(flight: &Flight) -> Camera {
        let (lo, hi) = match flight.bounds() {
            Some((lo, hi)) => (lo.min(DVec3::ZERO), hi.max(DVec3::ZERO)),
            None => (DVec3::ZERO, DVec3::ZERO),
        };
        let orbit_target = (lo + hi) / 2.0;
        let r = (hi - lo).length() / 2.0;
        let half_fovy = f64::from(FOVY_RAD) / 2.0;
        let distance_m =
            (ORBIT_FIT_MARGIN * r / half_fovy.sin()).clamp(ORBIT_MIN_FIT_M, MAX_DISTANCE_M);
        Camera {
            mode: CameraMode::Follow,
            follow_auto: true,
            follow: Orbit::FOLLOW_DEFAULT,
            orbit: Orbit {
                yaw_rad: -PI / 2.0,
                pitch_rad: 20.0 * PI / 180.0,
                distance_m,
            },
            orbit_target,
        }
    }

    /// Parameters of the active camera (the one mouse input changes).
    pub fn active_mut(&mut self) -> &mut Orbit {
        match self.mode {
            CameraMode::Follow => &mut self.follow,
            CameraMode::Orbit => &mut self.orbit,
        }
    }

    /// Like `active_mut`, but in automatic `Follow` it first turns the
    /// current chase offset at `sample` into the manual `follow` orbit and
    /// clears `follow_auto`, so the mouse starts from what is on screen.
    pub fn active_mut_at(&mut self, sample: &Sample) -> &mut Orbit {
        if self.mode == CameraMode::Follow && self.follow_auto {
            self.follow =
                orbit_from_offset(DVec3::from_array(follow_offset(sample.vel.to_array())));
            self.follow_auto = false;
        }
        self.active_mut()
    }

    /// Eye of the active camera for the observed point `focus`.
    fn eye(&self, sample: &Sample, focus: DVec3) -> DVec3 {
        match self.mode {
            CameraMode::Follow if self.follow_auto => {
                focus + DVec3::from_array(follow_offset(sample.vel.to_array()))
            }
            CameraMode::Follow => self.follow.eye(focus),
            CameraMode::Orbit => self.orbit.eye(focus),
        }
    }

    /// Switches between `Follow` and `Orbit`; each keeps its parameters.
    pub fn toggle_mode(&mut self) {
        self.mode = match self.mode {
            CameraMode::Follow => CameraMode::Orbit,
            CameraMode::Orbit => CameraMode::Follow,
        };
    }

    /// Point looked at: the booster centre in `Follow` (or `orbit_target`
    /// when that is not finite, e.g. a diverged run), `orbit_target` in
    /// `Orbit`.
    pub fn focus(&self, sample: &Sample) -> DVec3 {
        match self.mode {
            CameraMode::Follow => {
                let f = booster_focus(sample);
                if f.is_finite() { f } else { self.orbit_target }
            }
            CameraMode::Orbit => self.orbit_target,
        }
    }

    /// View of the active camera at `sample`.
    pub fn view(&self, sample: &Sample, aspect: f32) -> CameraView {
        let focus = self.focus(sample);
        camera_view(self.eye(sample, focus), focus, aspect)
    }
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
        // Eye coincides with the target: the matrix is still finite.
        let v = camera_view(DVec3::ONE, DVec3::ONE, 1.0);
        assert!(v.view_proj.is_finite());
    }

    #[test]
    fn booster_focus_is_geometric_center() {
        let f = crate::synth::SynthFlight::descent(2).flight();
        let s = f.sample(0.0);
        // Nose up: the centre sits 5.6 m above the CG.
        let c = booster_focus(&s);
        assert!(
            (c - (s.pos + DVec3::new(0.0, 0.0, 5.6))).length() < 1e-9,
            "{c}"
        );
    }

    const DEG: f64 = PI / 180.0;

    #[test]
    fn orbit_eye_geometry() {
        let o = Orbit {
            yaw_rad: -90.0 * DEG,
            pitch_rad: 0.0,
            distance_m: 100.0,
        };
        let e = o.eye(DVec3::ZERO);
        assert!((e - DVec3::new(0.0, -100.0, 0.0)).length() < 1e-9, "{e}");
    }

    #[test]
    fn rotate_and_zoom_clamp() {
        let mut o = Orbit::FOLLOW_DEFAULT;
        o.rotate(0.0, 1e6);
        assert_eq!(o.pitch_rad, MAX_PITCH_RAD);
        o.rotate(0.0, -1e7);
        assert_eq!(o.pitch_rad, -MAX_PITCH_RAD);
        let yaw = o.yaw_rad;
        o.rotate(100.0, 0.0);
        assert!((o.yaw_rad - (yaw - 0.5)).abs() < 1e-12);
        o.zoom(-1000.0);
        assert_eq!(o.distance_m, MAX_DISTANCE_M);
        o.zoom(1000.0);
        assert_eq!(o.distance_m, MIN_DISTANCE_M);
        o.distance_m = 100.0;
        o.zoom(1.0);
        assert!((o.distance_m - 90.0).abs() < 1e-9);
        let before = o;
        o.rotate(f64::NAN, 1.0);
        o.zoom(f64::INFINITY);
        assert_eq!(o, before);
    }

    #[test]
    fn orbit_fit_contains_trajectory() {
        // descent(101): pos (0,0,1000)→(0,0,500), est_pos = pos + (3,0,0).
        let f = crate::synth::SynthFlight::descent(101).flight();
        let mut cam = Camera::for_flight(&f);
        assert_eq!(cam.mode, CameraMode::Follow);
        assert_eq!(cam.follow, Orbit::FOLLOW_DEFAULT);
        assert!(
            (cam.orbit_target - DVec3::new(1.5, 0.0, 500.0)).length() < 1e-9,
            "{}",
            cam.orbit_target
        );
        assert!((cam.orbit.yaw_rad + 90.0 * DEG).abs() < 1e-12);
        assert!((cam.orbit.pitch_rad - 20.0 * DEG).abs() < 1e-12);
        cam.toggle_mode();
        let v = cam.view(&f.sample(5.0), 16.0 / 9.0);
        let mut points = vec![
            DVec3::ZERO,
            DVec3::new(30.0, 0.0, 0.05),
            DVec3::new(-30.0, 0.0, 0.05),
            DVec3::new(0.0, 30.0, 0.05),
            DVec3::new(0.0, -30.0, 0.05),
        ];
        for k in 0..8 {
            points.push(DVec3::new(
                if k & 1 == 0 { 0.0 } else { 3.0 },
                0.0,
                if k & 2 == 0 { 0.0 } else { 1000.0 },
            ));
        }
        for p in points {
            let ndc = v.project(p).expect("in front of the camera");
            assert!(ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0, "{p} -> {ndc}");
        }
    }

    #[test]
    fn orbit_fit_without_bounds_targets_pad() {
        let mut f = crate::synth::SynthFlight::descent(3).flight();
        f.pos.fill(DVec3::NAN);
        f.est_pos = None;
        let cam = Camera::for_flight(&f);
        assert_eq!(cam.orbit_target, DVec3::ZERO);
        assert_eq!(cam.orbit.distance_m, 50.0);
    }

    #[test]
    fn follow_tracks_booster() {
        let f = crate::synth::SynthFlight::descent(101).flight();
        let mut cam = Camera::for_flight(&f);
        let (s0, s5) = (f.sample(0.0), f.sample(5.0));
        assert_ne!(cam.focus(&s0), cam.focus(&s5));
        for s in [&s0, &s5] {
            let focus = cam.focus(s);
            assert_eq!(focus, booster_focus(s));
            let p = cam.view(s, 1.5).project(focus).unwrap();
            assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5, "{p}");
        }
        cam.toggle_mode();
        assert_eq!(cam.mode, CameraMode::Orbit);
        assert_eq!(cam.focus(&s0), cam.focus(&s5));
        assert_eq!(cam.focus(&s0), cam.orbit_target);
    }

    #[test]
    fn follow_falls_back_when_position_not_finite() {
        let mut s = crate::synth::SynthFlight::descent(101);
        let mut u = vec![f64::NAN; 101];
        u[0] = 1000.0;
        s.set("pos_u", crate::synth::Col::F64(u));
        let f = s.flight();
        let cam = Camera::for_flight(&f);
        let sample = f.sample(5.0);
        assert!(!sample.pos.is_finite());
        assert_eq!(cam.focus(&sample), cam.orbit_target);
        assert!(cam.orbit_target.is_finite());
        assert!(cam.view(&sample, 1.5).view_proj.is_finite());
    }

    #[test]
    fn follow_offset_scales_with_speed() {
        // Horizontal velocities: the chase distance is the component
        // against the velocity, 0.3 of it up.
        for (speed, d) in [(10.0, 120.0), (1000.0, 3000.0), (5000.0, 5000.0)] {
            for dir in [DVec3::X, DVec3::new(0.6, -0.8, 0.0)] {
                let v = dir * speed;
                let o = DVec3::from_array(follow_offset(v.to_array()));
                assert!((o.dot(dir) + d).abs() < 1e-9, "{speed}: {o}");
                assert!((o.z - 0.3 * d).abs() < 1e-9, "{speed}: {o}");
                assert!(o.dot(v) < 0.0, "offset behind the velocity");
            }
        }
        // A diving booster: the eye is behind (above) it.
        let v = DVec3::new(300.0, 0.0, -400.0);
        let o = DVec3::from_array(follow_offset(v.to_array()));
        assert!(o.dot(v) < 0.0);
        let want = -v / 500.0 * 1500.0 + DVec3::Z * 450.0;
        assert!((o - want).length() < 1e-9, "{o}");
        // Slow or invalid: the old fixed chase from the south.
        let old = Orbit::FOLLOW_DEFAULT.eye(DVec3::ZERO).to_array();
        assert_eq!(follow_offset([0.5, 0.0, 0.0]), old);
        assert_eq!(follow_offset([0.0; 3]), old);
        assert_eq!(follow_offset([f64::NAN, 1.0, 0.0]), old);
        assert!((DVec3::from_array(old).length() - 120.0).abs() < 1e-9);
        assert!(old[1] < 0.0);
    }

    #[test]
    fn auto_follow_chases_velocity_and_hands_over_to_the_mouse() {
        let mut s = crate::synth::SynthFlight::descent(11);
        s.set("vel_e", crate::synth::Col::F64(vec![1000.0; 11]))
            .set("vel_u", crate::synth::Col::F64(vec![0.0; 11]));
        let f = s.flight();
        let sample = f.sample(0.5);
        let mut cam = Camera::for_flight(&f);
        assert!(cam.follow_auto);
        let focus = cam.focus(&sample);
        let v = cam.view(&sample, 1.5);
        assert!((v.eye - (focus + DVec3::new(-3000.0, 0.0, 900.0))).length() < 1e-6);
        let p = v.project(focus).unwrap();
        assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5, "{p}");
        // The first mouse input keeps the eye where it was.
        cam.active_mut_at(&sample).rotate(0.0, 0.0);
        assert!(!cam.follow_auto);
        assert!((cam.view(&sample, 1.5).eye - v.eye).length() < 1e-6);
        // Orbit mode is not touched.
        let mut cam = Camera::for_flight(&f);
        cam.toggle_mode();
        let orbit = cam.orbit;
        assert_eq!(*cam.active_mut_at(&sample), orbit);
        assert!(cam.follow_auto);
    }

    #[test]
    fn toggle_keeps_each_mode_parameters() {
        let f = crate::synth::SynthFlight::descent(101).flight();
        let mut cam = Camera::for_flight(&f);
        let orbit = cam.orbit;
        cam.active_mut().rotate(100.0, 0.0);
        let follow = cam.follow;
        assert_ne!(follow, Orbit::FOLLOW_DEFAULT);
        cam.toggle_mode();
        assert_eq!(cam.orbit, orbit);
        cam.active_mut().zoom(3.0);
        cam.toggle_mode();
        assert_eq!(cam.mode, CameraMode::Follow);
        assert_eq!(cam.follow, follow);
        assert_ne!(cam.orbit, orbit);
    }
}
