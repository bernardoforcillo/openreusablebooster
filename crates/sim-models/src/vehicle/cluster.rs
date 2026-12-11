//! Engine cluster geometry: where each engine sits and whether it gimbals.
//!
//! Engine 0 is the centre engine, on the axis at the nozzle exit plane and
//! the only gimballed one (its loads go through the simulator's gimballed
//! thrust law). The outer engines are fixed and push along body +x.

use nalgebra::Vector3;

/// Mount point of one engine in body axes (x = 0 at the nozzle exit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineMount {
    /// Thrust application point, m, body axes.
    pub pos_b: Vector3<f64>,
    /// True only for the centre engine.
    pub gimballed: bool,
}

/// Fixed (not gimballed) engine at `mount`: force along +x, torque (pos - cg) x F.
pub fn fixed_engine_loads(
    thrust: f64,
    mount: &EngineMount,
    cg_x: f64,
) -> (Vector3<f64>, Vector3<f64>) {
    let f = Vector3::new(thrust, 0.0, 0.0);
    let r = mount.pos_b - Vector3::new(cg_x, 0.0, 0.0);
    (f, r.cross(&f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::VehicleConfig;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    #[test]
    fn three_engine_set_has_no_torque() {
        let c = VehicleConfig::load(Path::new(PATH)).unwrap();
        let m = c.engine_mounts();
        let (f1, t1) = fixed_engine_loads(845e3, &m[1], 7.9);
        let (f5, t5) = fixed_engine_loads(845e3, &m[5], 7.9);
        assert!((t1 + t5).norm() < 1e-6, "{:?}", t1 + t5);
        assert_eq!(f1, Vector3::new(845e3, 0.0, 0.0));
        assert_eq!(f5, f1);
        // A single outer engine alone does make a torque: R * T.
        assert!((t1.norm() - 1.25 * 845e3).abs() < 1e-6);
    }

    #[test]
    fn engine_on_the_axis_makes_no_torque() {
        let m = EngineMount {
            pos_b: Vector3::zeros(),
            gimballed: true,
        };
        let (f, t) = fixed_engine_loads(1000.0, &m, 15.0);
        assert_eq!(f, Vector3::new(1000.0, 0.0, 0.0));
        assert_eq!(t, Vector3::zeros());
    }
}
