//! Description of a frame's scene, built on the CPU.
//!
//! Every model matrix and line vertex is relative to the eye (floating
//! origin): the translation is `view.rel(p)`, computed in `f64` and then
//! reduced to `f32`.

use crate::camera::{CameraView, booster_focus};
use crate::flight::Flight;
use crate::gear::{LEGS, leg_color, leg_segment};
use crate::mesh::BOOSTER_CG_X_M;
use crate::palette::{BOOSTER_MARKER, EST_TRAJ, GRID, THRUST, TRUE_TRAJ, VELOCITY};
use crate::sample::Sample;
use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Mat4, Vec3};

/// Platform radius.
const PAD_RADIUS_M: f32 = 30.0;
/// Platform height above the ground (avoids z-fighting).
const PAD_HEIGHT_M: f64 = 0.05;

/// Velocity arrow length per m/s (Decision 6).
pub const VELOCITY_SCALE_S: f64 = 0.2;
/// Thrust arrow length per newton (Decision 6: 914 kN -> 27 m).
pub const THRUST_SCALE_M_PER_N: f64 = 3.0e-5;
/// Plume length at level 1 (Decision 5).
pub const PLUME_MAX_LENGTH_M: f64 = 25.0;
/// Plume radius at the nozzle.
pub const PLUME_RADIUS_M: f64 = 1.2;
/// Side of the three-axis cross drawn on the current estimate.
pub const EST_MARKER_M: f64 = 4.0;
/// Half diagonal of the booster marker, as a fraction of its distance from
/// the eye: about 7 px (14 px across) at 720 px of height, whatever the
/// distance.
pub const MARKER_FRACTION: f64 = 0.008;
/// The booster marker is drawn only from this far (the booster is then
/// under about 35 px tall at 720 px of height).
pub const MARKER_MIN_DISTANCE_M: f64 = 1000.0;
/// Half side of the ground grid around the pad.
pub const GRID_HALF_M: f64 = 1000.0;
/// Spacing of the ground grid lines.
pub const GRID_STEP_M: f64 = 100.0;

/// Height of the grid above the ground (above the pad too). The grid is
/// drawn without a depth test right after the ground layer, so this only
/// matters for `CameraView::to_pixel` users.
const GRID_HEIGHT_M: f64 = 0.1;
/// Arrow head segments, as a fraction of the arrow length.
const ARROW_HEAD_FRACTION: f64 = 0.15;
/// Angle between an arrow head segment and the shaft.
const ARROW_HEAD_ANGLE_RAD: f64 = 25.0 * std::f64::consts::PI / 180.0;
/// Arrows shorter than this are not drawn.
const ARROW_MIN_LENGTH_M: f64 = 0.01;

/// Meshes available to the renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    Booster,
    Ground,
    Pad,
    Plume,
    Leg,
}

impl MeshKind {
    /// Ground and pad: drawn first, then the grid over them (see
    /// `SceneFrame::grid`), then everything else.
    pub fn is_ground_layer(self) -> bool {
        matches!(self, MeshKind::Ground | MeshKind::Pad)
    }
}

/// A mesh draw with its model matrix (relative to the eye).
#[derive(Clone, Copy, Debug)]
pub struct MeshDraw {
    pub mesh: MeshKind,
    pub model: Mat4,
    pub unlit: bool,
    /// Multiplies the vertex colour: `[1.0; 4]` for every non-leg draw.
    pub tint: [f32; 4],
}

/// Vertex of a line segment, position relative to the eye. Matches the
/// vertex input of `line.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Optional scene elements.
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

/// Everything needed to draw a frame.
#[derive(Clone, Debug)]
pub struct SceneFrame {
    pub view: CameraView,
    pub draws: Vec<MeshDraw>,
    /// Ground grid (line list), drawn right after the ground layer
    /// (`MeshKind::is_ground_layer`) without depth test or depth write, and
    /// before every other mesh, which then hides it where it is in front.
    ///
    /// With a depth test the grid loses to the ground in a far view: a line
    /// fragment takes the depth of the line, the ground fragment the depth
    /// at the pixel centre, and half a pixel of ground at grazing incidence
    /// spans metres of depth, far more than the grid height.
    pub grid: Vec<LineVertex>,
    /// Line list (pairs of vertices) drawn with the depth test:
    /// trajectories.
    pub lines: Vec<LineVertex>,
    /// Line list drawn last, over everything (no depth test): vectors and
    /// estimate marker (Decision 6).
    pub overlay: Vec<LineVertex>,
}

/// Thrust direction in body axes for `gimbal = [pitch, yaw]`:
/// `Rz(yaw)·Ry(pitch)·x`, as in `sim_core::sim::thrust_loads`.
pub fn thrust_dir_body(gimbal: [f64; 2]) -> DVec3 {
    let (sp, cp) = gimbal[0].sin_cos();
    let (sy, cy) = gimbal[1].sin_cos();
    DVec3::new(cy * cp, sy * cp, -sp)
}

/// Nozzle position in the world: `sample.cg_to_base` behind the centre of
/// gravity along the body axis.
pub fn nozzle_world(sample: &Sample) -> DVec3 {
    sample.pos + sample.att * DVec3::new(-sample.cg_to_base, 0.0, 0.0)
}

/// World position of the booster mesh origin (`mesh::booster_mesh` is built
/// with its base `BOOSTER_CG_X_M` behind the origin): shifted along the body
/// axis so that the mesh base sits on the nozzle of `sample`.
pub fn booster_origin_world(sample: &Sample) -> DVec3 {
    sample.pos + sample.att * DVec3::new(BOOSTER_CG_X_M - sample.cg_to_base, 0.0, 0.0)
}

/// Model matrix of the plume cone (`mesh::plume_mesh`), relative to the
/// eye: at the nozzle, pointing opposite to the thrust, `plume` times
/// `PLUME_MAX_LENGTH_M` long. `None` without plume or with non-finite state.
pub fn plume_model(sample: &Sample, view: &CameraView) -> Option<Mat4> {
    if sample.plume.is_nan() || sample.plume <= 0.0 {
        return None;
    }
    let dir = thrust_dir_body(sample.gimbal);
    let nozzle = nozzle_world(sample);
    if !(dir.is_finite() && nozzle.is_finite() && sample.att.is_finite()) {
        return None;
    }
    let rot = sample.att * DQuat::from_rotation_arc(DVec3::X, dir);
    let scale = DVec3::new(
        sample.plume * PLUME_MAX_LENGTH_M,
        PLUME_RADIUS_M,
        PLUME_RADIUS_M,
    );
    let model =
        Mat4::from_scale_rotation_translation(scale.as_vec3(), rot.as_quat(), view.rel(nozzle));
    model.is_finite().then_some(model)
}

/// The four leg draws of `sample`: the unit prism of `mesh::leg_mesh` mapped
/// from the hinge to the foot (gear position and stroke from the sample),
/// relative to the eye and tinted by the load. Empty if the state is not
/// finite.
pub fn leg_draws(sample: &Sample, view: &CameraView) -> Vec<MeshDraw> {
    let nozzle = nozzle_world(sample);
    if !(nozzle.is_finite() && sample.att.is_finite() && sample.gear_pos.is_finite()) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(LEGS);
    for i in 0..LEGS {
        let stroke = if sample.leg_stroke[i].is_finite() {
            sample.leg_stroke[i]
        } else {
            0.0
        };
        let (hinge, foot) = leg_segment(i, sample.gear_pos, stroke);
        let hinge_w = nozzle + sample.att * hinge;
        let axis = sample.att * (foot - hinge);
        let Some(dir) = axis.try_normalize() else {
            continue;
        };
        // Side axis: tangent of the leg's plane (the rod stays in the plane
        // through the body axis and the leg azimuth), so every leg keeps the
        // same orientation of its square section.
        let radial = DVec3::new(0.0, hinge.y, hinge.z).normalize();
        let tangent = sample.att * DVec3::X.cross(radial);
        let Some(side) = (tangent - dir * tangent.dot(dir)).try_normalize() else {
            continue;
        };
        let up = dir.cross(side);
        let model = Mat4::from_cols(
            axis.as_vec3().extend(0.0),
            side.as_vec3().extend(0.0),
            up.as_vec3().extend(0.0),
            view.rel(hinge_w).extend(1.0),
        );
        if !model.is_finite() {
            continue;
        }
        out.push(MeshDraw {
            mesh: MeshKind::Leg,
            model,
            unlit: false,
            tint: leg_color(sample.leg_load[i], sample.leg_failed[i]),
        });
    }
    out
}

/// Accumulates line segments relative to the eye.
struct Lines<'a> {
    view: &'a CameraView,
    out: Vec<LineVertex>,
}

impl Lines<'_> {
    /// Segment `a`-`b`; skipped if either end is not finite.
    fn segment(&mut self, a: DVec3, b: DVec3, color: [f32; 4]) {
        let (a, b) = (self.view.rel(a), self.view.rel(b));
        if a.is_finite() && b.is_finite() {
            self.out.extend([
                LineVertex {
                    pos: a.to_array(),
                    color,
                },
                LineVertex {
                    pos: b.to_array(),
                    color,
                },
            ]);
        }
    }

    /// Polyline through `points`, broken wherever a point is missing or not
    /// finite.
    fn polyline(&mut self, points: impl Iterator<Item = Option<DVec3>>, color: [f32; 4]) {
        let mut prev: Option<DVec3> = None;
        for p in points {
            let p = p.filter(|p| p.is_finite());
            if let (Some(a), Some(b)) = (prev, p) {
                self.segment(a, b, color);
            }
            prev = p;
        }
    }

    /// Arrow from `from` along `v`: shaft plus two head segments at
    /// `ARROW_HEAD_ANGLE_RAD`, `ARROW_HEAD_FRACTION` of the length, in the
    /// plane facing the eye. Skipped if shorter than `ARROW_MIN_LENGTH_M`
    /// or not finite.
    fn arrow(&mut self, from: DVec3, v: DVec3, color: [f32; 4]) {
        let len = v.length();
        if !(from.is_finite() && len.is_finite() && len >= ARROW_MIN_LENGTH_M) {
            return;
        }
        let dir = v / len;
        let tip = from + v;
        // Perpendicular to the shaft and to the line of sight (the eye is
        // the origin of `tip - eye`), so the head opens towards the viewer.
        let perp = dir
            .cross(tip - self.view.eye)
            .try_normalize()
            .unwrap_or_else(|| dir.any_orthonormal_vector());
        let head = ARROW_HEAD_FRACTION * len;
        let (s, c) = ARROW_HEAD_ANGLE_RAD.sin_cos();
        self.segment(from, tip, color);
        for side in [1.0, -1.0] {
            self.segment(tip, tip - head * (c * dir + side * s * perp), color);
        }
    }

    /// Diamond facing the eye with half diagonal `half`, centred on `p`.
    fn diamond(&mut self, p: DVec3, half: f64, color: [f32; 4]) {
        let dir = p - self.view.eye;
        let right = dir.cross(DVec3::Z).try_normalize().unwrap_or(DVec3::X);
        let Some(up) = right.cross(dir).try_normalize() else {
            return;
        };
        let corners = [right, up, -right, -up].map(|a| p + half * a);
        for k in 0..4 {
            self.segment(corners[k], corners[(k + 1) % 4], color);
        }
    }

    /// Three-axis cross of side `side` centred on `p`.
    fn cross(&mut self, p: DVec3, side: f64, color: [f32; 4]) {
        let h = side / 2.0;
        for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
            self.segment(p - h * axis, p + h * axis, color);
        }
    }
}

/// Builds the scene at `sample` seen from `view`: ground, pad, grid and
/// booster always; trajectories, estimate and vectors as chosen in `opts`;
/// the plume when the engine produces thrust.
pub fn build_scene(
    flight: &Flight,
    sample: &Sample,
    view: CameraView,
    opts: &SceneOptions,
) -> SceneFrame {
    let eye = view.eye;
    let mut draws = vec![
        MeshDraw {
            mesh: MeshKind::Ground,
            model: Mat4::from_translation(view.rel(DVec3::new(eye.x, eye.y, 0.0))),
            unlit: false,
            tint: [1.0; 4],
        },
        MeshDraw {
            mesh: MeshKind::Pad,
            model: Mat4::from_translation(view.rel(DVec3::new(0.0, 0.0, PAD_HEIGHT_M)))
                * Mat4::from_scale(Vec3::new(PAD_RADIUS_M, PAD_RADIUS_M, 1.0)),
            unlit: false,
            tint: [1.0; 4],
        },
    ];
    let origin = booster_origin_world(sample);
    if origin.is_finite() && sample.att.is_finite() {
        draws.push(MeshDraw {
            mesh: MeshKind::Booster,
            model: Mat4::from_translation(view.rel(origin)) * Mat4::from_quat(sample.att.as_quat()),
            unlit: false,
            tint: [1.0; 4],
        });
    }
    if let Some(model) = plume_model(sample, &view) {
        draws.push(MeshDraw {
            mesh: MeshKind::Plume,
            model,
            unlit: true,
            tint: [1.0; 4],
        });
    }

    draws.extend(leg_draws(sample, &view));

    let mut grid = Lines {
        view: &view,
        out: Vec::new(),
    };
    let steps = (2.0 * GRID_HALF_M / GRID_STEP_M).round() as i32;
    for k in 0..=steps {
        let c = -GRID_HALF_M + f64::from(k) * GRID_STEP_M;
        let (lo, hi) = (-GRID_HALF_M, GRID_HALF_M);
        let z = GRID_HEIGHT_M;
        grid.segment(DVec3::new(c, lo, z), DVec3::new(c, hi, z), GRID);
        grid.segment(DVec3::new(lo, c, z), DVec3::new(hi, c, z), GRID);
    }
    let grid_out = grid.out;

    let mut lines = Lines {
        view: &view,
        out: Vec::new(),
    };
    if opts.trajectory {
        lines.polyline(flight.pos.iter().map(|&p| Some(p)), TRUE_TRAJ);
    }
    if opts.estimate
        && let Some(est) = &flight.est_pos
    {
        lines.polyline(est.iter().copied(), EST_TRAJ);
    }
    let lines_out = lines.out;

    let mut overlay = Lines {
        view: &view,
        out: Vec::new(),
    };
    // In far views (the fitted orbit camera is 7-8 km from a 5 km flight)
    // the booster is a few pixels: two concentric diamonds of constant
    // screen size mark where it is.
    let focus = booster_focus(sample);
    let distance = (focus - eye).length();
    if focus.is_finite() && distance >= MARKER_MIN_DISTANCE_M {
        let half = MARKER_FRACTION * distance;
        overlay.diamond(focus, half, BOOSTER_MARKER);
        overlay.diamond(focus, 0.85 * half, BOOSTER_MARKER);
    }
    if opts.estimate
        && let Some(p) = sample.est_pos
        && p.is_finite()
    {
        overlay.cross(p, EST_MARKER_M, EST_TRAJ);
    }
    if opts.vectors {
        overlay.arrow(sample.pos, sample.vel * VELOCITY_SCALE_S, VELOCITY);
        if sample.thrust > 0.0 {
            let dir = sample.att * thrust_dir_body(sample.gimbal);
            overlay.arrow(
                sample.pos,
                dir * sample.thrust * THRUST_SCALE_M_PER_N,
                THRUST,
            );
        }
    }
    let overlay_out = overlay.out;

    SceneFrame {
        view,
        draws,
        grid: grid_out,
        lines: lines_out,
        overlay: overlay_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Orbit, booster_focus, camera_view};
    use crate::palette::{BOOSTER_MARKER, EST_TRAJ, GRID, THRUST, TRUE_TRAJ, VELOCITY};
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
        let ground = find(&frame, MeshKind::Ground).expect("ground");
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

    /// Upright v5 flight with the nozzle 0.5 m above the foot plane
    /// (`cg_to_base` 14.0, CG at 14.5 m), gear deployed and unloaded.
    fn standing_flight() -> Flight {
        let rows = 3;
        let mut s = SynthFlight::descent(rows);
        s.version(Some("5"))
            .attitude([0.5, -0.5, -0.5, -0.5])
            .place([0.0, 0.0, 14.5])
            .set("base_altitude", Col::F64(vec![0.0; rows]))
            .set("gear_pos", Col::F64(vec![1.0; rows]));
        for k in 1..=LEGS {
            s.set(&format!("leg_load_n_{k}"), Col::F64(vec![0.0; rows]))
                .set(&format!("leg_stroke_m_{k}"), Col::F64(vec![0.0; rows]))
                .set(&format!("leg_failed_{k}"), Col::Bool(vec![false; rows]));
        }
        s.flight()
    }

    fn legs_of(frame: &SceneFrame) -> Vec<MeshDraw> {
        frame
            .draws
            .iter()
            .copied()
            .filter(|d| d.mesh == MeshKind::Leg)
            .collect()
    }

    #[test]
    fn feet_rest_on_the_ground_for_a_settled_v5_flight() {
        let f = standing_flight();
        let s = f.sample(0.0);
        assert!((s.cg_to_base - 14.0).abs() < 1e-9);
        let frame = scene_at(&f, 0.0, &SceneOptions::default());
        let eye_z = frame.view.eye.z as f32;
        let legs = legs_of(&frame);
        assert_eq!(legs.len(), LEGS);
        let nozzle = nozzle_world(&s);
        for (i, d) in legs.iter().enumerate() {
            let foot = d.model.transform_point3(Vec3::X);
            assert!(
                (foot.z + eye_z).abs() < 1e-3,
                "foot {i} at z = {}",
                foot.z + eye_z
            );
            let hinge = d.model.transform_point3(Vec3::ZERO);
            let (h_body, _) = leg_segment(i, 1.0, 0.0);
            let expect = frame.view.rel(nozzle + s.att * h_body);
            assert!((hinge - expect).length() < 1e-3, "hinge {i}");
        }
    }

    #[test]
    fn legs_follow_gear_pos() {
        let mut synth = SynthFlight::descent(3);
        synth
            .version(Some("5"))
            .attitude([0.5, -0.5, -0.5, -0.5])
            .place([0.0, 0.0, 100.0])
            .set("gear_pos", Col::F64(vec![0.0; 3]));
        let f = synth.flight();
        let s = f.sample(0.0);
        let frame = scene_at(&f, 0.0, &SceneOptions::default());
        let eye_z = frame.view.eye.z as f32;
        let nozzle_z = nozzle_world(&s).z as f32;
        let legs = legs_of(&frame);
        assert_eq!(legs.len(), LEGS);
        for d in legs {
            let foot_z = d.model.transform_point3(Vec3::X).z + eye_z;
            assert!(foot_z > nozzle_z + 10.0, "stowed foot at {foot_z}");
        }
    }

    #[test]
    fn overloaded_leg_is_tinted() {
        let rows = 3;
        let mut synth = SynthFlight::descent(rows);
        synth
            .version(Some("5"))
            .set("gear_pos", Col::F64(vec![1.0; rows]));
        for k in 1..=LEGS {
            let load = if k == 1 { 3.2e5 } else { 0.0 };
            synth
                .set(&format!("leg_load_n_{k}"), Col::F64(vec![load; rows]))
                .set(&format!("leg_stroke_m_{k}"), Col::F64(vec![0.0; rows]))
                .set(&format!("leg_failed_{k}"), Col::Bool(vec![k == 2; rows]));
        }
        let f = synth.flight();
        let legs = legs_of(&scene_at(&f, 0.0, &SceneOptions::default()));
        assert_eq!(legs[0].tint, crate::palette::LEG_OVER);
        assert_eq!(legs[1].tint, crate::palette::LEG_FAILED);
        assert_eq!(legs[2].tint, crate::palette::LEG_OK);
        assert_eq!(legs[3].tint, crate::palette::LEG_OK);
    }

    #[test]
    fn scene_has_four_leg_draws() {
        let f = SynthFlight::descent(2).flight();
        let frame = scene_at(&f, 0.0, &SceneOptions::default());
        assert_eq!(legs_of(&frame).len(), 4);
        assert!(frame.draws.iter().all(|d| d.model.is_finite()));
    }

    /// Default follow view of `f` at `t` (320x240).
    fn scene_at(f: &Flight, t: f64, opts: &SceneOptions) -> SceneFrame {
        let s = f.sample(t);
        let focus = booster_focus(&s);
        let view = camera_view(Orbit::FOLLOW_DEFAULT.eye(focus), focus, 320.0 / 240.0);
        build_scene(f, &s, view, opts)
    }

    /// Line vertices (grid, depth-tested and overlay) of colour `color`.
    fn vertices_of(frame: &SceneFrame, color: [f32; 4]) -> Vec<LineVertex> {
        frame
            .grid
            .iter()
            .chain(&frame.lines)
            .chain(&frame.overlay)
            .copied()
            .filter(|v| v.color == color)
            .collect()
    }

    #[test]
    fn thrust_direction_matches_sim_convention() {
        let close = |a: DVec3, b: DVec3| (a - b).length() < 1e-12;
        assert!(close(thrust_dir_body([0.0, 0.0]), DVec3::X));
        let (s, c) = 0.1_f64.sin_cos();
        assert!(close(thrust_dir_body([0.1, 0.0]), DVec3::new(c, 0.0, -s)));
        assert!(close(thrust_dir_body([0.0, 0.1]), DVec3::new(c, s, 0.0)));
    }

    #[test]
    fn plume_scales_with_throttle() {
        let length = |throttle: f64| {
            let f = SynthFlight::descent(2).engine(true, throttle, 6e5).flight();
            let s = f.sample(0.0);
            let view = camera_view(DVec3::new(0.0, -200.0, 1000.0), s.pos, 1.5);
            plume_model(&s, &view).map(|m| m.x_axis.length())
        };
        let half = length(0.5).expect("plume at half throttle");
        let full = length(1.0).expect("plume at full throttle");
        assert!((half / full - 0.5).abs() < 1e-5, "{half} / {full}");
        assert!((f64::from(full) - PLUME_MAX_LENGTH_M).abs() < 1e-3);

        let f = SynthFlight::descent(2).engine(false, 0.0, 0.0).flight();
        let s = f.sample(0.0);
        let view = camera_view(DVec3::new(0.0, -200.0, 1000.0), s.pos, 1.5);
        assert!(plume_model(&s, &view).is_none());
    }

    #[test]
    fn plume_points_away_from_thrust() {
        // Nose up, no gimbal: the plume runs from the nozzle straight down.
        let f = SynthFlight::descent(2).engine(true, 1.0, 6e5).flight();
        let s = f.sample(0.0);
        let view = camera_view(DVec3::new(0.0, -200.0, 1000.0), s.pos, 1.5);
        let m = plume_model(&s, &view).expect("plume");
        let base = m.transform_point3(Vec3::ZERO);
        let tip = m.transform_point3(Vec3::new(-1.0, 0.0, 0.0));
        assert!((base - view.rel(nozzle_world(&s))).length() < 1e-3);
        let down = tip - base;
        assert!(
            (down - Vec3::new(0.0, 0.0, -25.0)).length() < 1e-3,
            "{down}"
        );
    }

    /// Booster at ground contact: CG `cg_x` from the nozzle, tilted `tilt`
    /// about the east axis, the base exactly at ground (v4 telemetry with
    /// `altitude` the CG altitude and `base_altitude` 0).
    fn at_contact(cg_x: f64, tilt: f64) -> Flight {
        let q = DQuat::from_rotation_x(tilt) * DQuat::from_xyzw(-0.5, -0.5, -0.5, 0.5);
        let cg_alt = cg_x * tilt.cos();
        let mut synth = SynthFlight::descent(3);
        synth
            .version(Some("4"))
            .place([2.0, -1.0, cg_alt])
            .attitude([q.w, q.x, q.y, q.z])
            .engine(true, 0.5, 4e5)
            .set("base_altitude", Col::F64(vec![0.0; 3]));
        synth.flight()
    }

    #[test]
    fn nozzle_and_mesh_base_sit_on_ground_at_contact() {
        for (cg_x, tilt_deg) in [(14.2, 0.0), (14.0, 4.0), (14.4, 20.0)] {
            let f = at_contact(cg_x, f64::to_radians(tilt_deg));
            let s = f.sample(0.1);
            assert!((s.cg_to_base - cg_x).abs() < 1e-9, "{}", s.cg_to_base);
            let nozzle = nozzle_world(&s);
            assert!(nozzle.z.abs() < 0.01, "{tilt_deg} deg: nozzle at {nozzle}");

            let view = camera_view(DVec3::new(0.0, -200.0, 50.0), s.pos, 1.5);
            let frame = build_scene(&f, &s, view, &SceneOptions::default());
            // The mesh base is `BOOSTER_CG_X_M` behind the mesh origin.
            let booster = find(&frame, MeshKind::Booster).expect("booster");
            let base = booster
                .model
                .transform_point3(Vec3::new(-BOOSTER_CG_X_M as f32, 0.0, 0.0));
            let base_world = view.eye + base.as_dvec3();
            assert!((base_world - nozzle).length() < 0.01, "{base_world}");
            // The plume starts at the nozzle.
            let plume = find(&frame, MeshKind::Plume).expect("plume");
            let origin = view.eye + plume.model.transform_point3(Vec3::ZERO).as_dvec3();
            assert!((origin - nozzle).length() < 0.01, "{origin}");
        }
    }

    #[test]
    fn nozzle_falls_back_to_reference_distance_without_base_altitude() {
        let f = SynthFlight::descent(2).flight();
        let s = f.sample(0.0);
        assert_eq!(s.cg_to_base, BOOSTER_CG_X_M);
        assert!((nozzle_world(&s) - (s.pos - DVec3::new(0.0, 0.0, 15.0))).length() < 1e-9);
        assert_eq!(booster_origin_world(&s), s.pos);
    }

    #[test]
    fn invalid_estimate_not_drawn() {
        let mut synth = SynthFlight::descent(101);
        synth.set("est_valid", Col::Bool((0..101).map(|i| i < 50).collect()));
        let f = synth.flight();
        let opts = SceneOptions::default();
        assert_eq!(
            vertices_of(&scene_at(&f, 0.0, &opts), EST_TRAJ).len(),
            2 * 49 + 6
        );
        assert_eq!(
            vertices_of(&scene_at(&f, 8.0, &opts), EST_TRAJ).len(),
            2 * 49
        );

        synth.set("est_valid", Col::Bool(vec![false; 101]));
        let f = synth.flight();
        assert!(vertices_of(&scene_at(&f, 0.0, &opts), EST_TRAJ).is_empty());
    }

    #[test]
    fn trajectory_skips_non_finite() {
        let mut synth = SynthFlight::descent(101);
        let mut pos_u: Vec<f64> = (0..101).map(|i| 1000.0 - 5.0 * f64::from(i)).collect();
        pos_u[10] = f64::NAN;
        synth.set("pos_u", Col::F64(pos_u));
        let f = synth.flight();
        let frame = scene_at(&f, 0.0, &SceneOptions::default());
        let traj = vertices_of(&frame, TRUE_TRAJ);
        assert_eq!(traj.len(), 2 * 98);
        assert!(traj.iter().all(|v| Vec3::from_array(v.pos).is_finite()));
        assert!(
            frame
                .grid
                .iter()
                .chain(&frame.lines)
                .chain(&frame.overlay)
                .all(|v| Vec3::from_array(v.pos).is_finite())
        );
    }

    #[test]
    fn scene_options_hide_layers() {
        let f = SynthFlight::descent(101).flight();
        let opts = SceneOptions {
            trajectory: false,
            estimate: false,
            vectors: false,
        };
        let frame = scene_at(&f, 5.0, &opts);
        for color in [TRUE_TRAJ, EST_TRAJ, VELOCITY, THRUST] {
            assert!(vertices_of(&frame, color).is_empty(), "{color:?}");
        }
        assert!(!vertices_of(&frame, GRID).is_empty());

        let all = scene_at(&f, 5.0, &SceneOptions::default());
        for color in [TRUE_TRAJ, EST_TRAJ, VELOCITY, THRUST, GRID] {
            assert!(!vertices_of(&all, color).is_empty(), "{color:?}");
        }
        // Shaft plus two head segments per arrow.
        assert_eq!(vertices_of(&all, VELOCITY).len(), 6);
        assert_eq!(vertices_of(&all, THRUST).len(), 6);
    }

    #[test]
    fn arrows_start_at_cg_with_scaled_length() {
        let f = SynthFlight::descent(101).engine(true, 1.0, 6e5).flight();
        let frame = scene_at(&f, 5.0, &SceneOptions::default());
        let s = f.sample(5.0);
        let cg = frame.view.rel(s.pos);
        let vel = vertices_of(&frame, VELOCITY);
        assert!((Vec3::from_array(vel[0].pos) - cg).length() < 1e-3);
        let shaft = Vec3::from_array(vel[1].pos) - Vec3::from_array(vel[0].pos);
        assert!(
            (shaft - Vec3::new(0.0, 0.0, -10.0)).length() < 1e-3,
            "{shaft}"
        );
        let thrust = vertices_of(&frame, THRUST);
        let shaft = Vec3::from_array(thrust[1].pos) - Vec3::from_array(thrust[0].pos);
        assert!(
            (shaft - Vec3::new(0.0, 0.0, 18.0)).length() < 1e-3,
            "{shaft}"
        );
        // Head segments: 15 % of the length, 25 degrees off the shaft.
        let tip = Vec3::from_array(thrust[1].pos);
        for k in [2, 4] {
            assert!((Vec3::from_array(thrust[k].pos) - tip).length() < 1e-4);
            let back = Vec3::from_array(thrust[k + 1].pos) - tip;
            assert!((back.length() - 0.15 * 18.0).abs() < 1e-3);
            let angle = back.angle_between(-shaft).to_degrees();
            assert!((angle - 25.0).abs() < 1e-2, "{angle}");
        }
    }

    #[test]
    fn no_thrust_arrow_without_thrust() {
        let f = SynthFlight::descent(101).engine(true, 1.0, 0.0).flight();
        let frame = scene_at(&f, 5.0, &SceneOptions::default());
        assert!(vertices_of(&frame, THRUST).is_empty());
        assert!(find(&frame, MeshKind::Plume).is_none());
        let on = scene_at(
            &SynthFlight::descent(101).engine(true, 1.0, 6e5).flight(),
            5.0,
            &SceneOptions::default(),
        );
        let plume = find(&on, MeshKind::Plume).expect("plume");
        assert!(plume.unlit);
    }

    #[test]
    fn marker_only_in_far_views_and_constant_on_screen() {
        let f = SynthFlight::descent(101).flight();
        let s = f.sample(5.0);
        let focus = booster_focus(&s);
        let opts = SceneOptions::default();
        // Default follow view (120 m): no marker.
        assert!(vertices_of(&scene_at(&f, 5.0, &opts), BOOSTER_MARKER).is_empty());

        // Two diamonds (8 segments); the screen size does not depend on the
        // distance.
        let screen_size = |d: f64| {
            let orbit = Orbit {
                distance_m: d,
                ..Orbit::FOLLOW_DEFAULT
            };
            let view = camera_view(orbit.eye(focus), focus, 1.0);
            let frame = build_scene(&f, &s, view, &opts);
            let marker = vertices_of(&frame, BOOSTER_MARKER);
            assert_eq!(marker.len(), 16, "at {d} m");
            let px: Vec<(f32, f32)> = marker
                .iter()
                .map(|v| {
                    let world = view.eye + Vec3::from_array(v.pos).as_dvec3();
                    view.to_pixel(world, 720, 720).expect("in front")
                })
                .collect();
            let (cx, cy) = view.to_pixel(focus, 720, 720).unwrap();
            px.iter()
                .map(|(x, y)| (x - cx).abs().max((y - cy).abs()))
                .fold(0.0_f32, f32::max)
        };
        let near = screen_size(1.01 * MARKER_MIN_DISTANCE_M);
        let far = screen_size(50_000.0);
        assert!((6.0..=8.0).contains(&near), "{near} px");
        assert!((near - far).abs() < 0.2, "{near} px vs {far} px");

        // Not finite: no marker.
        let mut synth = SynthFlight::descent(101);
        synth.set("pos_e", Col::F64(vec![f64::NAN; 101]));
        let f = synth.flight();
        let s = f.sample(5.0);
        let view = camera_view(DVec3::new(0.0, -5000.0, 2000.0), DVec3::ZERO, 1.0);
        let frame = build_scene(&f, &s, view, &opts);
        assert!(vertices_of(&frame, BOOSTER_MARKER).is_empty());
    }

    #[test]
    fn short_or_non_finite_arrows_are_skipped() {
        let mut synth = SynthFlight::descent(101);
        synth.set("vel_u", Col::F64(vec![0.01; 101]));
        let f = synth.flight();
        let frame = scene_at(&f, 5.0, &SceneOptions::default());
        assert!(vertices_of(&frame, VELOCITY).is_empty());
        synth.set("vel_u", Col::F64(vec![f64::NAN; 101]));
        let f = synth.flight();
        let frame = scene_at(&f, 5.0, &SceneOptions::default());
        assert!(vertices_of(&frame, VELOCITY).is_empty());
    }
}
