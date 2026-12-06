//! Geometria della scena, costruita una volta sulla CPU.
//!
//! Il booster e' in assi corpo relativi al baricentro (x = asse del muso,
//! la telemetria da' la posizione del baricentro); terreno e piattaforma
//! sono forme unitarie che la scena scala.

use crate::palette::{BOOSTER_BODY, BOOSTER_DARK, GROUND, PAD, PLUME};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::TAU;

/// Lunghezza totale del booster (`vehicles/booster.toml`, Decisione 3).
pub const BOOSTER_LENGTH_M: f64 = 41.2;
/// Diametro del booster.
pub const BOOSTER_DIAMETER_M: f64 = 3.66;
/// Reference distance of the CG from the nozzle (`dry_cg_x`): the booster
/// mesh has its base this far behind its origin. The scene places the mesh
/// with the per-sample distance from the telemetry (`Sample::cg_to_base`);
/// this value is the fallback when the telemetry has no `base_altitude`.
pub const BOOSTER_CG_X_M: f64 = 15.0;

/// Segmenti attorno all'asse di cilindro e ogiva.
const ROUND_SEGMENTS: u32 = 32;
/// Segmenti del disco della piattaforma.
const PAD_SEGMENTS: u32 = 48;

/// Lunghezza dell'ogiva (tronco di cono).
const NOSE_LENGTH_M: f32 = 2.0;
/// Raggio della punta dell'ogiva.
const NOSE_TIP_RADIUS_M: f32 = 1.0;

/// Radius of the plume tip, relative to its base radius.
const PLUME_TIP_RADIUS: f32 = 0.15;

/// Gambe: attacco e piede (piani x e raggi), lato della sezione quadrata.
const LEG_ATTACH_X_M: f32 = -7.0;
const LEG_ATTACH_R_M: f32 = 1.83;
const LEG_FOOT_X_M: f32 = -16.0;
const LEG_FOOT_R_M: f32 = 5.0;
const LEG_HALF_SIDE_M: f32 = 0.2;

/// Vertice per la pipeline delle mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Mesh indicizzata a triangoli.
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

    /// Triangolo con avvolgimento antiorario visto dal lato delle normali.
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

    /// Quadrilatero piano `p0 p1 p2 p3` (in ordine lungo il bordo), normale
    /// unica.
    fn quad(&mut self, p: [Vec3; 4], normal: Vec3, color: [f32; 4]) {
        let i = p.map(|q| self.vertex(q, normal, color));
        self.tri(i[0], i[1], i[2]);
        self.tri(i[0], i[2], i[3]);
    }

    /// Tronco di cono lungo x da `(x0, r0)` a `(x1, r1)`, normali lisce.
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

    /// Disco nel piano `x = x0` con normale `±x`.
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

    /// Gamba all'angolo `phi` (nel piano y-z, da +y verso +z): prisma con le
    /// facce terminali nei piani `x = LEG_ATTACH_X_M` e `x = LEG_FOOT_X_M`.
    fn leg(&mut self, phi: f32, color: [f32; 4]) {
        let (s, c) = phi.sin_cos();
        let radial = Vec3::new(0.0, c, s);
        let tangent = Vec3::new(0.0, -s, c);
        let h = LEG_HALF_SIDE_M;
        // Angoli della sezione, in ordine attorno all'asse.
        let offsets = [(-h, -h), (h, -h), (h, h), (-h, h)].map(|(a, b)| a * radial + b * tangent);
        let attach = Vec3::new(LEG_ATTACH_X_M, 0.0, 0.0) + LEG_ATTACH_R_M * radial;
        let foot = Vec3::new(LEG_FOOT_X_M, 0.0, 0.0) + LEG_FOOT_R_M * radial;
        let top = offsets.map(|o| attach + o);
        let bottom = offsets.map(|o| foot + o);
        let mid = (attach + foot) * 0.5;
        for k in 0..4 {
            let j = (k + 1) % 4;
            let p = [top[k], top[j], bottom[j], bottom[k]];
            let mut n = (p[1] - p[0]).cross(p[3] - p[0]).normalize();
            // Normale uscente dall'asse della gamba.
            let center = (p[0] + p[1] + p[2] + p[3]) * 0.25;
            if n.dot(center - mid) < 0.0 {
                n = -n;
            }
            self.quad(p, n, color);
        }
        self.quad(top, Vec3::X, color);
        self.quad(bottom, -Vec3::X, color);
    }
}

/// Booster in assi corpo relativi al baricentro: corpo cilindrico, ogiva a
/// tronco di cono, tappi e quattro gambe aperte.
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
    for deg in [45.0_f32, 135.0, 225.0, 315.0] {
        m.leg(deg.to_radians(), BOOSTER_DARK);
    }
    m
}

/// Half side of the ground square, in metres.
pub const GROUND_HALF_M: f32 = 100_000.0;

/// Tile edges of the ground from its centre outwards, in metres: tiles
/// double in size with distance, from 50 m up to `GROUND_HALF_M`.
const GROUND_EDGES_M: [f32; 13] = [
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
    GROUND_HALF_M,
];

/// Ground square of side `2·GROUND_HALF_M` in the plane z = 0, centred on
/// the origin, normal +z, split into tiles that grow with the distance from
/// the centre (the scene centres it under the eye).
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
            let p =
                [(*x0, *y0), (*x1, *y0), (*x1, *y1), (*x0, *y1)].map(|(x, y)| Vec3::new(x, y, 0.0));
            m.quad(p, Vec3::Z, GROUND);
        }
    }
    m
}

/// Disco di raggio 1 nel piano z = 0, normale +z.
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
            assert!((n - 1.0).abs() < 1e-5, "normale di norma {n}");
            assert!(Vec3::from_array(v.pos).is_finite());
        }
        // Ogni triangolo e' antiorario visto dal lato delle normali.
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
        assert!((min_x + 16.0).abs() < 1e-4, "min x = {min_x}");
        assert!((max_x - 26.2).abs() < 1e-4, "max x = {max_x}");
        let max_r = m
            .vertices
            .iter()
            .map(|v| v.pos[1].hypot(v.pos[2]))
            .fold(0.0_f32, f32::max);
        assert!(max_r <= 5.3, "raggio massimo {max_r}");
        assert!((max_r - 5.204).abs() < 1e-3, "raggio massimo {max_r}");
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
        assert!(g.vertices.iter().all(|v| v.pos[2] == 0.0
            && v.pos[0].abs() <= h
            && v.pos[1].abs() <= h
            && v.normal == [0.0, 0.0, 1.0]));
        // The tiles cover the square exactly once.
        let area: f64 = g
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = t.map(|i| Vec3::from_array(g.vertices[i as usize].pos).as_dvec3());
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
