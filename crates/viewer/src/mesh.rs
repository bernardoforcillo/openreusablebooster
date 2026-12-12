//! Scene geometry, built once on the CPU.
//!
//! The booster is in body axes relative to the CG (x = nose axis,
//! telemetry gives the CG position); terrain and platform
//! are unit shapes that the scene scales.

use crate::fins::{FIN_PLATE_CHORD_M, FIN_PLATE_SPAN_M, RCS_PUFF_LENGTH_M};
use crate::palette::{BOOSTER_BODY, BOOSTER_DARK, FIN, GROUND, PAD, PLUME, RCS_PUFF};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::TAU;

/// Total booster length (`vehicles/booster.toml`, Decision 3).
pub const BOOSTER_LENGTH_M: f64 = 41.2;
/// Booster diameter.
pub const BOOSTER_DIAMETER_M: f64 = 3.66;
/// Reference distance of the CG from the nozzle (`dry_cg_x`): the booster
/// mesh has its base this far behind its origin. The scene places the mesh
/// with the per-sample distance from the telemetry (`Sample::cg_to_base`);
/// this value is the fallback when the telemetry has no `base_altitude`.
pub const BOOSTER_CG_X_M: f64 = 15.0;

/// Segments around the cylinder and ogive axis.
const ROUND_SEGMENTS: u32 = 32;
/// Segments of the platform disc.
const PAD_SEGMENTS: u32 = 48;

/// Ogive length (truncated cone).
const NOSE_LENGTH_M: f32 = 2.0;
/// Radius of the ogive tip.
const NOSE_TIP_RADIUS_M: f32 = 1.0;

/// Radius of the plume tip, relative to its base radius.
const PLUME_TIP_RADIUS: f32 = 0.15;

/// Half side of the square section of a leg.
const LEG_HALF_SIDE_M: f32 = 0.2;

/// Thickness of a drawn grid-fin plate.
const FIN_PLATE_THICKNESS_M: f32 = 0.15;
/// Radii of an RCS puff at the thruster and at its far end.
const RCS_PUFF_BASE_RADIUS_M: f32 = 0.15;
const RCS_PUFF_TIP_RADIUS_M: f32 = 0.8;

/// Vertex for the mesh pipeline.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Indexed triangle mesh.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    fn vertex(&mut self, pos: Vec3, normal: Vec3, color: [f32; 4]) -> u32 {
        let i = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            pos: pos.to_array(),
            normal: normal.normalize().to_array(),
            color,
        });
        i
    }

    /// Triangle with counter-clockwise winding seen from the normals side.
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        let v = |i: u32| self.vertices[i as usize];
        let p = |i: u32| Vec3::from_array(v(i).pos);
        let n = |i: u32| Vec3::from_array(v(i).normal);
        let face = (p(b) - p(a)).cross(p(c) - p(a));
        if face.dot(n(a) + n(b) + n(c)) >= 0.0 {
            self.indices.extend([a, b, c]);
        } else {
            self.indices.extend([a, c, b]);
        }
    }

    /// Planar quadrilateral `p0 p1 p2 p3` (in order along the edge), normal
    /// single.
    fn quad(&mut self, p: [Vec3; 4], normal: Vec3, color: [f32; 4]) {
        let i = p.map(|q| self.vertex(q, normal, color));
        self.tri(i[0], i[1], i[2]);
        self.tri(i[0], i[2], i[3]);
    }

    /// Truncated cone along x from `(x0, r0)` to `(x1, r1)`, smooth normals.
    fn frustum(&mut self, x0: f32, r0: f32, x1: f32, r1: f32, color: [f32; 4]) {
        let base = self.vertices.len() as u32;
        let len = x1 - x0;
        for k in 0..=ROUND_SEGMENTS {
            let a = TAU * k as f32 / ROUND_SEGMENTS as f32;
            let (s, c) = a.sin_cos();
            let normal = Vec3::new(r0 - r1, len * c, len * s);
            self.vertex(Vec3::new(x0, r0 * c, r0 * s), normal, color);
            self.vertex(Vec3::new(x1, r1 * c, r1 * s), normal, color);
        }
        for k in 0..ROUND_SEGMENTS {
            let a0 = base + 2 * k;
            let (a1, b0, b1) = (a0 + 1, a0 + 2, a0 + 3);
            self.tri(a0, b0, b1);
            self.tri(a0, b1, a1);
        }
    }

    /// Disc in the plane `x = x0` with normal `±x`.
    fn cap_x(&mut self, x0: f32, r: f32, facing: f32, color: [f32; 4]) {
        let normal = Vec3::new(facing, 0.0, 0.0);
        let center = self.vertex(Vec3::new(x0, 0.0, 0.0), normal, color);
        let rim: Vec<u32> = (0..ROUND_SEGMENTS)
            .map(|k| {
                let (s, c) = (TAU * k as f32 / ROUND_SEGMENTS as f32).sin_cos();
                self.vertex(Vec3::new(x0, r * c, r * s), normal, color)
            })
            .collect();
        for k in 0..rim.len() {
            self.tri(center, rim[k], rim[(k + 1) % rim.len()]);
        }
    }
}

/// Booster in body axes relative to the CG: cylindrical body, ogive as a
/// truncated cone, end caps (the legs are drawn separately, see `leg_mesh`).
pub fn booster_mesh() -> Mesh {
    let mut m = Mesh::default();
    let r = (BOOSTER_DIAMETER_M / 2.0) as f32;
    let x_bottom = -BOOSTER_CG_X_M as f32;
    let x_top = (BOOSTER_LENGTH_M - BOOSTER_CG_X_M) as f32;
    let x_shoulder = x_top - NOSE_LENGTH_M;
    m.frustum(x_bottom, r, x_shoulder, r, BOOSTER_BODY);
    m.frustum(x_shoulder, r, x_top, NOSE_TIP_RADIUS_M, BOOSTER_BODY);
    m.cap_x(x_bottom, r, -1.0, BOOSTER_DARK);
    m.cap_x(x_top, NOSE_TIP_RADIUS_M, 1.0, BOOSTER_BODY);
    m
}

/// Leg: square prism along +x from 0 to 1, half side `LEG_HALF_SIDE_M` in y
/// and z, white (the scene tints it per leg and scales/rotates it from the
/// hinge to the foot).
pub fn leg_mesh() -> Mesh {
    let mut m = Mesh::default();
    let h = LEG_HALF_SIDE_M;
    let corners = [(-h, -h), (h, -h), (h, h), (-h, h)];
    let white = [1.0; 4];
    for k in 0..4 {
        let (a, b) = (corners[k], corners[(k + 1) % 4]);
        let p = [
            Vec3::new(0.0, a.0, a.1),
            Vec3::new(0.0, b.0, b.1),
            Vec3::new(1.0, b.0, b.1),
            Vec3::new(1.0, a.0, a.1),
        ];
        let mid = (a.0 + b.0, a.1 + b.1);
        m.quad(p, Vec3::new(0.0, mid.0, mid.1).normalize(), white);
    }
    let end = |x: f32| corners.map(|(y, z)| Vec3::new(x, y, z));
    m.quad(end(0.0), -Vec3::X, white);
    m.quad(end(1.0), Vec3::X, white);
    m
}

/// Earth radius of the curved ground: the spherical Earth of the
/// simulator (`sim_models::env::earth`, WGS-84 equatorial radius).
pub const EARTH_RADIUS_M: f64 = 6_378_137.0;

/// Ground drop below the pad tangent plane at horizontal distance `d`:
/// `d^2 / (2 RE)` (the sphere to second order; 158.7 m at 45 km).
pub fn ground_drop_m(d: f64) -> f64 {
    d * d / (2.0 * EARTH_RADIUS_M)
}

/// Half side of the ground square, in metres.
pub const GROUND_HALF_M: f32 = 200_000.0;

/// Tile edges of the ground from its centre outwards, in metres: tiles
/// double in size with distance, from 50 m up to `GROUND_HALF_M`.
const GROUND_EDGES_M: [f32; 14] = [
    0.0,
    50.0,
    100.0,
    200.0,
    400.0,
    800.0,
    1600.0,
    3200.0,
    6400.0,
    12800.0,
    25600.0,
    51200.0,
    102400.0,
    GROUND_HALF_M,
];

/// Ground square of side `2·GROUND_HALF_M` centred on the origin, split
/// into tiles that grow with the distance from the centre (the scene
/// centres it under the eye). Curved ground: every vertex is dropped by
/// `ground_drop_m` of its distance from the centre, with the matching
/// sphere normal; the scene adds the drop and tilt of the centre itself
/// relative to the pad (`scene::ground_model`).
///
/// A single huge quad would cross the near plane: once clipped, the depth
/// interpolated across it is too coarse to keep the grid, 0.1 m above,
/// in front of it at a few kilometres. Small tiles near the eye keep the
/// clipped triangles small, far tiles have no clipped vertex.
pub fn ground_mesh() -> Mesh {
    let mut m = Mesh::default();
    let coords: Vec<f32> = GROUND_EDGES_M
        .iter()
        .rev()
        .map(|&c| -c)
        .chain(GROUND_EDGES_M.iter().copied().skip(1))
        .collect();
    for (x0, x1) in coords.iter().zip(&coords[1..]) {
        for (y0, y1) in coords.iter().zip(&coords[1..]) {
            let i = [(*x0, *y0), (*x1, *y0), (*x1, *y1), (*x0, *y1)].map(|(x, y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                let z = -ground_drop_m(x.hypot(y));
                let normal = Vec3::new(
                    (x / EARTH_RADIUS_M) as f32,
                    (y / EARTH_RADIUS_M) as f32,
                    1.0,
                );
                m.vertex(Vec3::new(x as f32, y as f32, z as f32), normal, GROUND)
            });
            m.tri(i[0], i[1], i[2]);
            m.tri(i[0], i[2], i[3]);
        }
    }
    m
}

/// Grid-fin plate: span along +x from 0 (hinge) to `FIN_PLATE_SPAN_M`,
/// chord along y (centred), `FIN_PLATE_THICKNESS_M` thick along z. The scene
/// maps x/y/z to the fin's span/chord/normal axes (`fins::fin_axes`).
pub fn fin_mesh() -> Mesh {
    let mut m = Mesh::default();
    let (l, c, t) = (
        FIN_PLATE_SPAN_M as f32,
        (FIN_PLATE_CHORD_M / 2.0) as f32,
        FIN_PLATE_THICKNESS_M / 2.0,
    );
    let corner = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
    // Six faces of the box.
    for (normal, p) in [
        (
            Vec3::Z,
            [
                corner(0.0, -c, t),
                corner(l, -c, t),
                corner(l, c, t),
                corner(0.0, c, t),
            ],
        ),
        (
            -Vec3::Z,
            [
                corner(0.0, -c, -t),
                corner(l, -c, -t),
                corner(l, c, -t),
                corner(0.0, c, -t),
            ],
        ),
        (
            Vec3::Y,
            [
                corner(0.0, c, -t),
                corner(l, c, -t),
                corner(l, c, t),
                corner(0.0, c, t),
            ],
        ),
        (
            -Vec3::Y,
            [
                corner(0.0, -c, -t),
                corner(l, -c, -t),
                corner(l, -c, t),
                corner(0.0, -c, t),
            ],
        ),
        (
            Vec3::X,
            [
                corner(l, -c, -t),
                corner(l, c, -t),
                corner(l, c, t),
                corner(l, -c, t),
            ],
        ),
        (
            -Vec3::X,
            [
                corner(0.0, -c, -t),
                corner(0.0, c, -t),
                corner(0.0, c, t),
                corner(0.0, -c, t),
            ],
        ),
    ] {
        m.quad(p, normal, FIN);
    }
    m
}

/// RCS puff: cone along +x from radius `RCS_PUFF_BASE_RADIUS_M` at the
/// thruster (x = 0) to `RCS_PUFF_TIP_RADIUS_M` at `RCS_PUFF_LENGTH_M`, closed
/// at the far end. Drawn unlit; the scene points it along `-dir`.
pub fn rcs_puff_mesh() -> Mesh {
    let mut m = Mesh::default();
    let len = RCS_PUFF_LENGTH_M as f32;
    m.frustum(
        0.0,
        RCS_PUFF_BASE_RADIUS_M,
        len,
        RCS_PUFF_TIP_RADIUS_M,
        RCS_PUFF,
    );
    m.cap_x(len, RCS_PUFF_TIP_RADIUS_M, 1.0, RCS_PUFF);
    m
}

/// Disc of radius 1 in the plane z = 0, normal +z.
pub fn pad_mesh() -> Mesh {
    let mut m = Mesh::default();
    let center = m.vertex(Vec3::ZERO, Vec3::Z, PAD);
    let rim: Vec<u32> = (0..PAD_SEGMENTS)
        .map(|k| {
            let (s, c) = (TAU * k as f32 / PAD_SEGMENTS as f32).sin_cos();
            m.vertex(Vec3::new(c, s, 0.0), Vec3::Z, PAD)
        })
        .collect();
    for k in 0..rim.len() {
        m.tri(center, rim[k], rim[(k + 1) % rim.len()]);
    }
    m
}

/// Unit plume cone along -x: from x = 0 (radius 1) to x = -1 (radius
/// `PLUME_TIP_RADIUS`), closed at the tip. Drawn unlit, scaled by the scene.
pub fn plume_mesh() -> Mesh {
    let mut m = Mesh::default();
    m.frustum(-1.0, PLUME_TIP_RADIUS, 0.0, 1.0, PLUME);
    m.cap_x(-1.0, PLUME_TIP_RADIUS, -1.0, PLUME);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_well_formed(m: &Mesh) {
        assert!(!m.vertices.is_empty());
        assert_eq!(m.indices.len() % 3, 0);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        for v in &m.vertices {
            let n = Vec3::from_array(v.normal).length();
            assert!((n - 1.0).abs() < 1e-5, "normal of norm {n}");
            assert!(Vec3::from_array(v.pos).is_finite());
        }
        // Every triangle is counter-clockwise seen from the normals side.
        for t in m.indices.as_chunks::<3>().0 {
            let v = t.map(|i| m.vertices[i as usize]);
            let p = v.map(|x| Vec3::from_array(x.pos));
            let n: Vec3 = v.iter().map(|x| Vec3::from_array(x.normal)).sum();
            assert!((p[1] - p[0]).cross(p[2] - p[0]).dot(n) >= 0.0);
        }
    }

    #[test]
    fn booster_mesh_extents() {
        let m = booster_mesh();
        check_well_formed(&m);
        let xs = m.vertices.iter().map(|v| v.pos[0]);
        let min_x = xs.clone().fold(f32::INFINITY, f32::min);
        let max_x = xs.fold(f32::NEG_INFINITY, f32::max);
        assert!((min_x + 15.0).abs() < 1e-4, "min x = {min_x}");
        assert!((max_x - 26.2).abs() < 1e-4, "max x = {max_x}");
        let max_r = m
            .vertices
            .iter()
            .map(|v| v.pos[1].hypot(v.pos[2]))
            .fold(0.0_f32, f32::max);
        assert!((max_r - 1.83).abs() < 1e-3, "maximum radius {max_r}");
    }

    #[test]
    fn ground_drop_matches_sphere() {
        assert!((ground_drop_m(45_000.0) - 158.75).abs() < 0.5);
        assert!((ground_drop_m(100_000.0) - 783.9).abs() < 0.5);
        assert_eq!(ground_drop_m(0.0), 0.0);
        // Against the sphere itself: RE - sqrt(RE^2 - d^2) to 1e-4 at 200 km.
        let d: f64 = 200_000.0;
        let exact = EARTH_RADIUS_M - (EARTH_RADIUS_M * EARTH_RADIUS_M - d * d).sqrt();
        assert!((ground_drop_m(d) / exact - 1.0).abs() < 1e-3);
    }

    #[test]
    fn fin_and_rcs_meshes() {
        let f = fin_mesh();
        check_well_formed(&f);
        assert!(f.vertices.iter().all(|v| v.color == FIN));
        for v in &f.vertices {
            let [x, y, z] = v.pos;
            assert!((0.0..=1.5).contains(&x) && y.abs() <= 0.5 && z.abs() <= 0.1);
        }
        let p = rcs_puff_mesh();
        check_well_formed(&p);
        assert!(p.vertices.iter().all(|v| v.color == RCS_PUFF));
        let max_x = p.vertices.iter().map(|v| v.pos[0]).fold(0.0_f32, f32::max);
        let min_x = p.vertices.iter().map(|v| v.pos[0]).fold(1.0_f32, f32::min);
        assert_eq!((min_x, max_x), (0.0, 3.0));
    }

    #[test]
    fn leg_mesh_is_a_white_unit_prism_along_x() {
        let m = leg_mesh();
        check_well_formed(&m);
        assert!(m.vertices.iter().all(|v| v.color == [1.0; 4]));
        for v in &m.vertices {
            let [x, y, z] = v.pos;
            assert!((0.0..=1.0).contains(&x));
            assert!((y.abs() - 0.2).abs() < 1e-6 && (z.abs() - 0.2).abs() < 1e-6);
        }
    }

    #[test]
    fn plume_mesh_is_unit_cone_along_minus_x() {
        let m = plume_mesh();
        check_well_formed(&m);
        assert!(m.vertices.iter().all(|v| v.color == PLUME));
        for v in &m.vertices {
            let [x, y, z] = v.pos;
            assert!((-1.0 - 1e-6..=1e-6).contains(&x), "x = {x}");
            // Radius shrinks linearly from 1 at x = 0 to 0.15 at x = -1.
            let r_max = 1.0 + 0.85 * x;
            assert!(y.hypot(z) <= r_max + 1e-5, "{:?}", v.pos);
        }
        let r_at = |x0: f32| {
            m.vertices
                .iter()
                .filter(|v| v.pos[0] == x0)
                .map(|v| v.pos[1].hypot(v.pos[2]))
                .fold(0.0_f32, f32::max)
        };
        assert!((r_at(0.0) - 1.0).abs() < 1e-5);
        assert!((r_at(-1.0) - 0.15).abs() < 1e-5);
    }

    #[test]
    fn ground_and_pad_meshes() {
        let g = ground_mesh();
        check_well_formed(&g);
        let h = GROUND_HALF_M;
        for v in &g.vertices {
            let [x, y, z] = v.pos.map(f64::from);
            let drop = ground_drop_m(x.hypot(y));
            assert!((z + drop).abs() <= 1e-6 * drop.max(1.0), "{:?}", v.pos);
            assert!(x.abs() <= f64::from(h) && y.abs() <= f64::from(h));
            // Sphere normal: tilted outwards by d / RE.
            let n = Vec3::from_array(v.normal).as_dvec3();
            let want = glam::DVec3::new(x / EARTH_RADIUS_M, y / EARTH_RADIUS_M, 1.0).normalize();
            assert!((n - want).length() < 1e-6, "{n}");
        }
        // The far corner is 6.27 km below the centre.
        let corner = g
            .vertices
            .iter()
            .map(|v| v.pos[2])
            .fold(f32::INFINITY, f32::min);
        assert!((f64::from(corner) + 6271.0).abs() < 1.0, "{corner}");
        // The tiles cover the square exactly once (area projected on xy).
        let area: f64 = g
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = t.map(|i| {
                    let v = Vec3::from_array(g.vertices[i as usize].pos).as_dvec3();
                    v.with_z(0.0)
                });
                (p[1] - p[0]).cross(p[2] - p[0]).length() / 2.0
            })
            .sum();
        let side = 2.0 * f64::from(h);
        assert!((area / (side * side) - 1.0).abs() < 1e-9, "area {area}");
        // No tile side is longer than its distance from the centre (or
        // 50 m): the tiles near the eye are small.
        for t in g.indices.as_chunks::<3>().0 {
            let p = t.map(|i| Vec3::from_array(g.vertices[i as usize].pos));
            let near = p
                .iter()
                .map(|q| q.x.abs().max(q.y.abs()))
                .fold(f32::MAX, f32::min);
            let lo = p[0].min(p[1]).min(p[2]);
            let hi = p[0].max(p[1]).max(p[2]);
            let size = (hi.x - lo.x).max(hi.y - lo.y);
            assert!(size <= near.max(50.0) + 1e-3, "tile {size} m at {near} m");
        }
        let p = pad_mesh();
        check_well_formed(&p);
        assert_eq!(p.vertices.len(), 49);
        assert_eq!(p.indices.len(), 48 * 3);
        assert!(
            p.vertices
                .iter()
                .all(|v| v.pos[2] == 0.0 && v.pos[0].hypot(v.pos[1]) <= 1.0 + 1e-6)
        );
    }
}
