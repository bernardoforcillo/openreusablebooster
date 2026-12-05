//! Massa e inerzia variabili con il propellente.
//!
//! Asse corpo +x verso la punta, x = 0 all'ugello. Il propellente e un cilindro
//! pieno appoggiato sul fondo del serbatoio.

use nalgebra::Matrix3;
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
pub struct MassModel {
    pub dry_mass: f64,
    /// Inerzia a secco nel corpo, attorno al cg a secco, kg m^2.
    pub dry_inertia_b: Matrix3<f64>,
    pub dry_cg_x: f64,
    pub tank_radius: f64,
    pub tank_bottom_x: f64,
    pub prop_density: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MassProps {
    pub mass: f64,
    pub cg_x: f64,
    /// Inerzia totale nel corpo attorno al cg combinato.
    pub inertia_b: Matrix3<f64>,
}

/// Massa, baricentro e inerzia in funzione del propellente residuo.
pub trait MassProperties {
    fn properties(&self, prop_mass: f64) -> MassProps;
}

impl MassProperties for MassModel {
    fn properties(&self, prop_mass: f64) -> MassProps {
        MassModel::properties(self, prop_mass)
    }
}

impl MassModel {
    pub fn properties(&self, prop_mass: f64) -> MassProps {
        let mp = prop_mass.max(0.0);
        if mp == 0.0 {
            return MassProps {
                mass: self.dry_mass,
                cg_x: self.dry_cg_x,
                inertia_b: self.dry_inertia_b,
            };
        }
        let r2 = self.tank_radius * self.tank_radius;
        let h = mp / (self.prop_density * PI * r2);
        let xp = self.tank_bottom_x + 0.5 * h;
        let mass = self.dry_mass + mp;
        let cg_x = (self.dry_mass * self.dry_cg_x + mp * xp) / mass;
        // Cilindro pieno attorno al proprio cg.
        let ip_roll = 0.5 * mp * r2;
        let ip_t = mp * (3.0 * r2 + h * h) / 12.0;
        let inertia_p = Matrix3::from_diagonal(&nalgebra::Vector3::new(ip_roll, ip_t, ip_t));
        // Teorema degli assi paralleli: spostamento lungo x, quindi solo yy e zz.
        let dd = self.dry_cg_x - cg_x;
        let dp = xp - cg_x;
        let shift = self.dry_mass * dd * dd + mp * dp * dp;
        let shift_m = Matrix3::from_diagonal(&nalgebra::Vector3::new(0.0, shift, shift));
        MassProps {
            mass,
            cg_x,
            inertia_b: self.dry_inertia_b + inertia_p + shift_m,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    fn model() -> MassModel {
        MassModel {
            dry_mass: 22200.0,
            dry_inertia_b: Matrix3::from_diagonal(&nalgebra::Vector3::new(6.0e4, 3.0e6, 3.0e6)),
            dry_cg_x: 15.0,
            tank_radius: 1.83,
            tank_bottom_x: 2.0,
            prop_density: 1000.0,
        }
    }

    #[test]
    fn mass_properties_monotonic() {
        let m = model();
        let dry = m.properties(0.0);
        assert_eq!(dry.mass, 22200.0);
        assert_eq!(dry.cg_x, 15.0);
        assert_eq!(dry.inertia_b, m.dry_inertia_b);
        let mut prev = dry;
        for p in [1000.0, 5000.0, 20000.0, 100000.0] {
            let cur = m.properties(p);
            assert!(cur.mass > prev.mass);
            assert!(cur.cg_x < prev.cg_x);
            assert!(cur.inertia_b[(1, 1)] > prev.inertia_b[(1, 1)]);
            assert!(cur.inertia_b[(2, 2)] > prev.inertia_b[(2, 2)]);
            prev = cur;
        }
    }

    #[test]
    fn combined_cg_is_mass_weighted() {
        let m = model();
        let p = m.properties(10000.0);
        let h = 10000.0 / (1000.0 * std::f64::consts::PI * 1.83 * 1.83);
        let cg = (22200.0 * 15.0 + 10000.0 * (2.0 + h / 2.0)) / 32200.0;
        assert!((p.cg_x - cg).abs() < 1e-9);
    }
}
