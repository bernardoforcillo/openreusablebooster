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

    #[test]
    fn gravity_j2_matches_analytic_equator_and_pole() {
        // Sulla sfera r = Re: |g_eq| = mu/Re^2 (1 + 3/2 J2) e
        // |g_polo| = mu/Re^2 (1 - 3 J2), entrambi radiali.
        let g = PointMassJ2::EARTH;
        let g0 = g.mu / (g.re * g.re);
        for p in [
            Vector3::new(g.re, 0.0, 0.0),
            Vector3::new(0.0, -g.re, 0.0),
            Vector3::new(g.re, g.re, 0.0) / 2.0_f64.sqrt(),
        ] {
            let a = g.accel_i(&p);
            assert_relative_eq!(a.norm(), g0 * (1.0 + 1.5 * g.j2), max_relative = 1e-9);
            assert_relative_eq!(a.dot(&p) / (a.norm() * p.norm()), -1.0, epsilon = 1e-12);
        }
        for p in [Vector3::new(0.0, 0.0, g.re), Vector3::new(0.0, 0.0, -g.re)] {
            let a = g.accel_i(&p);
            assert_relative_eq!(a.norm(), g0 * (1.0 - 3.0 * g.j2), max_relative = 1e-9);
            assert_relative_eq!(a.dot(&p) / (a.norm() * p.norm()), -1.0, epsilon = 1e-12);
        }
        // Valori numerici di riferimento (mu, J2, Re di EARTH).
        let eq = g.accel_i(&Vector3::new(g.re, 0.0, 0.0)).norm();
        let pole = g.accel_i(&Vector3::new(0.0, 0.0, g.re)).norm();
        assert_relative_eq!(eq, 9.814197, max_relative = 1e-7);
        assert_relative_eq!(pole, 9.766462, max_relative = 1e-7);
    }

    /// Potenziale gravitazionale (energia per unita' di massa) con J2.
    fn potential(g: &PointMassJ2, p: &Vector3<f64>) -> f64 {
        let r = p.norm();
        let s2 = (p.z / r).powi(2);
        -g.mu / r + g.mu * g.j2 * g.re * g.re * (3.0 * s2 - 1.0) / (2.0 * r.powi(3))
    }

    #[test]
    fn gravity_is_gradient_of_j2_potential() {
        // a = -grad U, verificato con differenze centrali in punti generici.
        let g = PointMassJ2::EARTH;
        for p in [
            Vector3::new(6.5e6, 1.2e6, 2.3e6),
            Vector3::new(-3.0e6, 4.0e6, -5.5e6),
            Vector3::new(1.0e6, -2.0e6, 6.6e6),
        ] {
            let a = g.accel_i(&p);
            let h = 10.0;
            for i in 0..3 {
                let mut d = Vector3::zeros();
                d[i] = h;
                let grad = (potential(&g, &(p + d)) - potential(&g, &(p - d))) / (2.0 * h);
                assert_relative_eq!(a[i], -grad, epsilon = 1e-7 * a.norm());
            }
        }
    }
}
