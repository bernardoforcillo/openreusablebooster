//! Gravità centrale con termine J2.

use nalgebra::Vector3;

pub trait Gravity {
    /// Accelerazione gravitazionale in frame inerziale [m/s^2].
    fn accel_i(&self, pos_i: &Vector3<f64>) -> Vector3<f64>;
}

#[derive(Debug, Clone, Copy)]
pub struct PointMassJ2 {
    pub mu: f64,
    pub j2: f64,
    pub re: f64,
}

impl PointMassJ2 {
    pub const EARTH: PointMassJ2 = PointMassJ2 {
        mu: 3.986004418e14,
        j2: 1.08262668e-3,
        re: 6378137.0,
    };
}

impl Gravity for PointMassJ2 {
    fn accel_i(&self, p: &Vector3<f64>) -> Vector3<f64> {
        let r2 = p.norm_squared();
        let r = r2.sqrt();
        let central = -self.mu / (r2 * r) * p;
        if self.j2 == 0.0 {
            return central;
        }
        let k = 1.5 * self.j2 * (self.re / r).powi(2);
        let z2 = p.z * p.z / r2;
        let f = -self.mu / (r2 * r);
        Vector3::new(
            f * p.x * k * (1.0 - 5.0 * z2),
            f * p.y * k * (1.0 - 5.0 * z2),
            f * p.z * k * (3.0 - 5.0 * z2),
        ) + central
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn gravity_surface_magnitude() {
        let g = PointMassJ2::EARTH;
        let eq = g.accel_i(&Vector3::new(g.re, 0.0, 0.0)).norm();
        assert!((9.79..=9.82).contains(&eq), "{eq}");
        let g0 = PointMassJ2 { j2: 0.0, ..g };
        let m = g0.accel_i(&Vector3::new(0.0, g.re, 0.0)).norm();
        assert_relative_eq!(m, g.mu / (g.re * g.re), max_relative = 1e-12);
    }

    #[test]
    fn gravity_points_to_center() {
        let g = PointMassJ2::EARTH;
        let a = g.accel_i(&Vector3::new(0.0, 0.0, g.re));
        assert!(a.z < 0.0 && a.x == 0.0 && a.y == 0.0);
    }
}
