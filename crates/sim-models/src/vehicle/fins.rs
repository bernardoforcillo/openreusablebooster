//! Grid fins: deploy latch, 4-fin actuator and per-fin force law.
//!
//! Fin `i` sits at azimuth `phi_i` (from body +y towards +z). Its force acts
//! at `(hinge_x, R cos phi_i, R sin phi_i)` along `t_i = (0, -sin phi_i,
//! cos phi_i)`, so a positive deflection on every fin is a positive roll
//! torque. With deploy fraction `p`, `v = v_rel_b` and `q = 0.5 rho |v|^2`:
//!
//! - `sigma = -v.x/|v|` (+1 engine-first, -1 nose-first);
//! - `k = q * area * cn_delta * eff(M) * sigma * p`;
//! - fin force `k * delta_i * t_i`;
//! - fin drag `F_x = -p * n_fins * drag_area * q * v.x/|v|` on the axis.

use nalgebra::Vector3;

/// Number of grid fins.
pub const FINS: usize = 4;

/// Deploy fraction at or above which the latch snaps to fully deployed.
pub const FIN_DEPLOY_SNAP: f64 = 1.0 - 1e-9;

/// Four independent fin actuators: first order, rate limit, angle limit.
#[derive(Debug, Clone, PartialEq)]
pub struct FinActuator {
    /// Maximum deflection, rad.
    pub max_angle: f64,
    /// Maximum rate, rad/s.
    pub max_rate: f64,
    /// First-order time constant, s.
    pub tau: f64,
    angle: [f64; FINS],
}

impl FinActuator {
    pub fn new(max_angle: f64, max_rate: f64, tau: f64) -> Self {
        Self {
            max_angle: max_angle.max(0.0),
            max_rate: max_rate.max(0.0),
            tau,
            angle: [0.0; FINS],
        }
    }

    /// Current deflections, rad.
    pub fn angles(&self) -> [f64; FINS] {
        self.angle
    }

    /// Advances by `dt` toward `cmd` (rad) and returns the deflections.
    pub fn update(&mut self, cmd: [f64; FINS], dt: f64) -> [f64; FINS] {
        // Exact first-order step; tau <= 0 means instantaneous response.
        let dt = dt.max(0.0);
        let k = if self.tau > 0.0 {
            1.0 - (-dt / self.tau).exp()
        } else {
            1.0
        };
        let max_step = self.max_rate * dt;
        for (a, c) in self.angle.iter_mut().zip(cmd) {
            if !c.is_finite() {
                continue; // a non-finite command holds the fin
            }
            let step = ((c - *a) * k).clamp(-max_step, max_step);
            *a = (*a + step).clamp(-self.max_angle, self.max_angle);
        }
        self.angle
    }
}

/// Deploy-only latch of the grid fins: 0 = stowed, 1 = deployed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinDeploy {
    pos: f64,
}

impl FinDeploy {
    pub fn new(pos: f64) -> Self {
        let pos = if pos.is_finite() {
            pos.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self { pos }
    }

    /// Deploy fraction in `[0, 1]`.
    pub fn pos(&self) -> f64 {
        self.pos
    }

    /// Deploy-only: pos += dt/deploy_s while cmd, snapped to 1.0 at >= 1 - 1e-9; cmd false holds.
    pub fn update(&mut self, cmd: bool, deploy_s: f64, dt: f64) -> f64 {
        if cmd && self.pos < 1.0 {
            let step = if deploy_s > 0.0 && deploy_s.is_finite() {
                dt.max(0.0) / deploy_s
            } else {
                1.0
            };
            let next = self.pos + step;
            if next.is_finite() {
                self.pos = if next >= FIN_DEPLOY_SNAP { 1.0 } else { next };
            }
        }
        self.pos
    }
}

/// Air flow seen by the fins: relative velocity in body axes, density and Mach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinFlow {
    pub v_rel_b: Vector3<f64>,
    pub density: f64,
    pub mach: f64,
}

/// Grid fin set, from `[grid_fins]` with the angles in radians.
#[derive(Debug, Clone, PartialEq)]
pub struct GridFins {
    /// Fin azimuths, rad.
    pub azimuths: [f64; FINS],
    pub hinge_x_m: f64,
    pub span_radius_m: f64,
    pub area_m2: f64,
    pub cn_delta_per_rad: f64,
    /// Maximum deflection, rad.
    pub max_deflection: f64,
    /// Maximum deflection rate, rad/s.
    pub max_rate: f64,
    pub tau_s: f64,
    pub deploy_s: f64,
    /// Drag area of one fully deployed fin, m^2.
    pub drag_area_m2: f64,
    pub eff_mach: Vec<f64>,
    pub eff: Vec<f64>,
}

impl GridFins {
    /// Actuator with this fin set's limits, starting at zero deflection.
    pub fn actuator(&self) -> FinActuator {
        FinActuator::new(self.max_deflection, self.max_rate, self.tau_s)
    }

    /// Effectiveness at `mach`: linear in `eff_mach`, clamped at the ends.
    pub fn effectiveness(&self, mach: f64) -> f64 {
        let (xs, ys) = (&self.eff_mach, &self.eff);
        let n = xs.len().min(ys.len());
        if n == 0 {
            return 0.0;
        }
        if mach.is_nan() || mach <= xs[0] {
            return ys[0];
        }
        if mach >= xs[n - 1] {
            return ys[n - 1];
        }
        let i = xs[..n].partition_point(|&x| x <= mach).clamp(1, n - 1);
        let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
        y0 + (y1 - y0) * (mach - x0) / (x1 - x0)
    }

    /// Force and torque about the CG (on the axis at `cg_x`), body axes.
    /// Zero if deploy == 0 or |v| < 1e-3 or not finite.
    pub fn loads(
        &self,
        deploy: f64,
        deflection: [f64; FINS],
        flow: &FinFlow,
        cg_x: f64,
    ) -> (Vector3<f64>, Vector3<f64>) {
        let zero = (Vector3::zeros(), Vector3::zeros());
        let v = flow.v_rel_b;
        let speed = v.norm();
        let finite = deploy.is_finite()
            && speed.is_finite()
            && flow.density.is_finite()
            && flow.mach.is_finite()
            && cg_x.is_finite()
            && deflection.iter().all(|d| d.is_finite());
        if !finite || deploy <= 0.0 || speed < 1e-3 {
            return zero;
        }
        let p = deploy.min(1.0);
        let q = 0.5 * flow.density * speed * speed;
        let axial = v.x / speed; // -sigma
        let k =
            q * self.area_m2 * self.cn_delta_per_rad * self.effectiveness(flow.mach) * -axial * p;
        let cg = Vector3::new(cg_x, 0.0, 0.0);
        let mut force = Vector3::new(-p * FINS as f64 * self.drag_area_m2 * q * axial, 0.0, 0.0);
        let mut torque = Vector3::zeros();
        for (phi, d) in self.azimuths.iter().zip(deflection) {
            let (s, c) = phi.sin_cos();
            let f = Vector3::new(0.0, -s, c) * (k * d);
            let pos = Vector3::new(
                self.hinge_x_m,
                self.span_radius_m * c,
                self.span_radius_m * s,
            );
            force += f;
            torque += (pos - cg).cross(&f);
        }
        (force, torque)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::VehicleConfig;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    fn fins() -> GridFins {
        VehicleConfig::load(Path::new(PATH))
            .unwrap()
            .grid_fins()
            .unwrap()
    }

    fn rel(got: f64, want: f64) {
        assert!(
            (got - want).abs() <= 1e-9 * want.abs(),
            "got {got}, want {want}"
        );
    }

    fn engine_first() -> FinFlow {
        // q = 0.5 * 0.5 * 300^2 = 22 500 Pa; eff(0.9) = 0.75.
        FinFlow {
            v_rel_b: Vector3::new(-300.0, 0.0, 0.0),
            density: 0.5,
            mach: 0.9,
        }
    }

    #[test]
    fn effectiveness_interpolates_and_clamps() {
        let g = fins();
        assert_eq!(g.effectiveness(0.0), 1.0);
        assert_eq!(g.effectiveness(-1.0), 1.0);
        rel(g.effectiveness(0.9), 0.75);
        rel(g.effectiveness(1.7), 0.65);
        assert_eq!(g.effectiveness(7.0), 0.6);
        assert_eq!(g.effectiveness(25.0), 0.6);
    }

    #[test]
    fn fin_pitch_pair_gives_pure_torque() {
        let g = fins();
        let (f, t) = g.loads(1.0, [-0.1, 0.0, 0.1, 0.0], &engine_first(), 14.5);
        rel(f.x, 142_200.0);
        assert!(f.y.abs() < 1e-6, "{}", f.y);
        rel(f.z, -12_656.25);
        assert!(t.x.abs() < 1e-6, "{}", t.x);
        rel(t.y, 303_750.0);
        assert!(t.z.abs() < 1e-6, "{}", t.z);
    }

    #[test]
    fn fin_roll_pair_gives_pure_roll() {
        let g = fins();
        let (f, t) = g.loads(1.0, [0.1; 4], &engine_first(), 14.5);
        let k = 63_281.25;
        rel(t.x, 4.0 * 2.6 * k * 0.1);
        rel(t.x, 65_812.5);
        assert!(t.y.abs() < 1e-6 && t.z.abs() < 1e-6, "{t:?}");
        assert!(f.y.abs() < 1e-6 && f.z.abs() < 1e-6, "{f:?}");
        rel(f.x, 142_200.0);
    }

    #[test]
    fn fins_need_deploy_and_air() {
        let g = fins();
        let d = [-0.1, 0.05, 0.1, -0.02];
        let zero = (Vector3::zeros(), Vector3::zeros());
        assert_eq!(g.loads(0.0, d, &engine_first(), 14.5), zero);
        let still = FinFlow {
            v_rel_b: Vector3::zeros(),
            ..engine_first()
        };
        assert_eq!(g.loads(1.0, d, &still, 14.5), zero);
        let nan = FinFlow {
            v_rel_b: Vector3::new(f64::NAN, 0.0, 0.0),
            ..engine_first()
        };
        assert_eq!(g.loads(1.0, d, &nan, 14.5), zero);
        assert_eq!(g.loads(f64::NAN, d, &engine_first(), 14.5), zero);
        // Nose-first flow reverses every force component.
        let nose = FinFlow {
            v_rel_b: Vector3::new(300.0, 0.0, 0.0),
            ..engine_first()
        };
        let (fe, te) = g.loads(1.0, d, &engine_first(), 14.5);
        let (fn_, tn) = g.loads(1.0, d, &nose, 14.5);
        assert!((fe + fn_).norm() < 1e-6 * fe.norm(), "{fe:?} {fn_:?}");
        assert!((te + tn).norm() < 1e-6 * te.norm(), "{te:?} {tn:?}");
        assert!(fn_.x < 0.0);
        // Half deployed: half of everything.
        let (fh, th) = g.loads(0.5, d, &engine_first(), 14.5);
        assert!((fh * 2.0 - fe).norm() < 1e-9 * fe.norm());
        assert!((th * 2.0 - te).norm() < 1e-9 * te.norm());
    }

    #[test]
    fn fin_actuator_limits_rate_and_lag() {
        let g = fins();
        let mut a = g.actuator();
        let (max, rate, tau, dt) = (20f64.to_radians(), 35f64.to_radians(), 0.05, 0.001);
        assert_eq!((a.max_angle, a.max_rate, a.tau), (max, rate, tau));
        let cmd = [max, -max, max, 0.0];
        let mut prev = a.angles();
        let mut lag_checked = 0;
        let mut reached = None;
        for n in 1..=2000 {
            let now = a.update(cmd, dt);
            for i in 0..FINS {
                assert!((now[i] - prev[i]).abs() <= rate * dt + 1e-15, "tick {n}");
            }
            // Below the rate limit the error decays as exp(-dt/tau).
            let (e0, e1) = (max - prev[0], max - now[0]);
            if e0 * (1.0 / tau) < 0.9 * rate && e0 > 1e-6 {
                assert!((e1 / e0 - (-dt / tau).exp()).abs() < 1e-9, "tick {n}");
                lag_checked += 1;
            }
            if reached.is_none() && (max - now[0]) < 1e-6 {
                reached = Some(n);
            }
            prev = now;
        }
        assert!(lag_checked > 100, "{lag_checked}");
        let t = reached.unwrap() as f64 * dt;
        assert!(t >= max / rate, "reached in {t} s");
        assert!((prev[0] - max).abs() < 1e-9 && (prev[1] + max).abs() < 1e-9);
        assert_eq!(prev[3], 0.0);
        // Saturation at +-20 deg.
        for _ in 0..3000 {
            prev = a.update([1.0, -1.0, 0.5, -0.5], dt);
        }
        assert_eq!(prev, [max, -max, max, -max]);
    }

    #[test]
    fn fin_deploy_latch_snaps_at_one() {
        let mut d = FinDeploy::new(0.0);
        for _ in 0..500 {
            d.update(true, 1.0, 0.001);
        }
        let half = d.pos();
        assert!((half - 0.5).abs() < 1e-9);
        for _ in 0..10 {
            assert_eq!(d.update(false, 1.0, 0.001), half);
        }
        let mut d = FinDeploy::new(0.0);
        for _ in 0..1000 {
            d.update(true, 1.0, 0.001);
        }
        assert_eq!(d.pos(), 1.0);
        assert_eq!(d.update(true, 1.0, 0.001), 1.0);
        assert_eq!(d.update(false, 1.0, 0.001), 1.0);
        assert_eq!(FinDeploy::new(f64::NAN).pos(), 0.0);
        assert_eq!(FinDeploy::new(2.0).pos(), 1.0);
    }
}
