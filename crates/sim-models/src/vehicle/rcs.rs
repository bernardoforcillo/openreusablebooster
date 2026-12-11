//! Cold-gas reaction control system: up to 8 on/off thrusters.
//!
//! Bit `j` of the valve mask opens thruster `j`. Valves switch per physics
//! tick with no lag; bits beyond the thruster count are ignored. The gas
//! tank and its exhaustion are tracked by the simulator, not here.

use super::engine::G0;
use nalgebra::Vector3;

/// One thruster: application point and unit force direction in body axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RcsThruster {
    pub pos_b: Vector3<f64>,
    pub dir_b: Vector3<f64>,
    /// Thrust when the valve is open, N.
    pub thrust_n: f64,
}

/// Thruster layout and gas properties of the RCS.
#[derive(Debug, Clone, PartialEq)]
pub struct RcsModel {
    pub thrusters: Vec<RcsThruster>,
    /// Specific impulse of the cold gas, s.
    pub isp_s: f64,
    /// Usable gas at start, kg (counted inside the dry mass).
    pub gas_mass_kg: f64,
}

impl RcsModel {
    fn open(&self, mask: u8) -> impl Iterator<Item = &RcsThruster> {
        self.thrusters
            .iter()
            .take(8)
            .enumerate()
            .filter(move |(j, _)| mask & (1u8 << j) != 0)
            .map(|(_, t)| t)
    }

    /// Force and torque about the CG (on the body axis at `cg_x`) of the
    /// thrusters open in `mask`, body axes.
    pub fn loads(&self, mask: u8, cg_x: f64) -> (Vector3<f64>, Vector3<f64>) {
        let cg = Vector3::new(cg_x, 0.0, 0.0);
        let mut force = Vector3::zeros();
        let mut torque = Vector3::zeros();
        for t in self.open(mask) {
            let f = t.dir_b * t.thrust_n;
            force += f;
            torque += (t.pos_b - cg).cross(&f);
        }
        (force, torque)
    }

    /// Gas mass flow of the thrusters open in `mask`: sum thrust/(isp g0), kg/s.
    pub fn gas_flow_kg_s(&self, mask: u8) -> f64 {
        self.open(mask)
            .map(|t| t.thrust_n / (self.isp_s * G0))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::VehicleConfig;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    fn close(got: Vector3<f64>, want: Vector3<f64>) {
        let tol = 1e-6 * want.norm().max(1.0);
        assert!((got - want).norm() <= tol, "got {got:?}, want {want:?}");
    }

    #[test]
    fn rcs_thruster_torques_match_layout() {
        let c = VehicleConfig::load(Path::new(PATH)).unwrap();
        let r = c.rcs_model().unwrap();
        let cg = 7.9;
        let (f, t) = r.loads(0x01, cg);
        close(f, Vector3::new(0.0, -2000.0, 0.0));
        close(t, Vector3::new(0.0, 0.0, -62_200.0));
        close(r.loads(0x02, cg).1, Vector3::new(0.0, 62_200.0, 0.0));
        close(r.loads(0x04, cg).1, Vector3::new(0.0, 0.0, 62_200.0));
        close(r.loads(0x08, cg).1, Vector3::new(0.0, -62_200.0, 0.0));
        close(r.loads(0x10, cg).1, Vector3::new(1830.0, -31_100.0, 0.0));
        let (f, t) = r.loads(0x30, cg);
        close(f, Vector3::zeros());
        close(t, Vector3::new(3660.0, 0.0, 0.0));
        let (f, t) = r.loads(0xC0, cg);
        close(f, Vector3::zeros());
        close(t, Vector3::new(-3660.0, 0.0, 0.0));
        let flow = r.gas_flow_kg_s(0x01);
        assert!((flow - 2.91347).abs() < 1e-5, "{flow}");
        assert!((flow - 2000.0 / (70.0 * 9.80665)).abs() < 1e-12);
    }

    #[test]
    fn closed_valves_give_nothing() {
        let c = VehicleConfig::load(Path::new(PATH)).unwrap();
        let r = c.rcs_model().unwrap();
        assert_eq!(r.loads(0, 7.9), (Vector3::zeros(), Vector3::zeros()));
        assert_eq!(r.gas_flow_kg_s(0), 0.0);
        // All 8 open: 4 x 2 kN + 4 x 1 kN.
        let all = r.gas_flow_kg_s(0xFF);
        assert!((all - 12_000.0 / (70.0 * G0)).abs() < 1e-12);
    }

    #[test]
    fn bits_beyond_thruster_count_are_ignored() {
        let r = RcsModel {
            thrusters: vec![RcsThruster {
                pos_b: Vector3::new(39.0, 1.83, 0.0),
                dir_b: Vector3::new(0.0, -1.0, 0.0),
                thrust_n: 2000.0,
            }],
            isp_s: 70.0,
            gas_mass_kg: 300.0,
        };
        assert_eq!(r.loads(0xFE, 7.9), (Vector3::zeros(), Vector3::zeros()));
        assert_eq!(r.gas_flow_kg_s(0xFE), 0.0);
    }
}
