//! Deployable landing gear: leg kinematics, actuator, aero increment and
//! structural probes.
//!
//! Derived physical parameters (rationale for the `[landing_gear]` values of
//! `vehicles/booster.toml`):
//!
//! - **Landing mass.** Dry 22 200 kg plus 300-2 800 kg of propellant left at
//!   touchdown in the M1 envelope: 22.5-25 t; reference 25 t. Weight per leg at
//!   25 t: 25 000 x 9.81 / 4 = 61.3 kN.
//! - **Stiffness `k = 6.0e5 N/m`.** Static stroke per leg = 61.3e3 / 6.0e5 =
//!   0.102 m at 25 t (0.091 m dry).
//! - **Damping `c = 6.0e4 N*s/m`.** Vertical mode on 4 legs: `omega_n =
//!   sqrt(4k/m) = 9.80 rad/s` (1.56 Hz) at 25 t; `zeta = 4c / (2 sqrt(4 k m)) =
//!   0.49` (0.52 at 22.5 t, 0.47 at 27.5 t).
//! - **Leg failure load `leg_max_load_n = 3.4e5 N`.** Peak per-leg normal load
//!   of a vertical 4-leg touchdown, engine off, gravity 9.81, 1-DOF integration
//!   of the same force law (dt 1e-5 s): 5.0 m/s gives 3.03e5 / 3.09e5 / 3.18e5 N
//!   and 6.0 m/s gives 3.62e5 / 3.68e5 / 3.77e5 N at 22.5 / 25 / 27.5 t. 3.4e5 N
//!   gives a failure speed of 5.5 m/s at 25 t (5.7 at 22.5 t, 5.4 at 27.5 t):
//!   every mass survives 5.0 m/s and breaks at 6.0 m/s. Load factor 5.5 x the
//!   static load. Maximum stroke at 6.0 m/s is 0.39 m at 25 t (0.42 m at
//!   27.5 t) < `foot_below_nozzle_m = 0.5`: a leg fails before the nozzle can
//!   strike.
//! - **Friction `mu = 0.6`, `v_eps = 0.05 m/s`.** Dry metal/composite pad on
//!   concrete 0.5-0.7. At the settle speed 0.05 m/s friction is already 71 % of
//!   `mu N`. Creep under the tangential part of J2 + centrifugal acceleration on
//!   the sphere (~0.03 m/s^2) is `0.03 / (mu g) * v_eps ~ 2.5e-4 m/s`, far below
//!   the settle threshold (valid only if the friction mode is integrated stably,
//!   which the contact sub-stepping of sim-core guarantees).
//! - **Leg kinematics.** Each leg is a rigid rod hinged on the body at
//!   `hinge_x_m = 3.0`, `hinge_radius_m = 1.83` (tank wall). Deployed foot at
//!   `x = -0.5`, `r = 9.0`: leg length `L = hypot(3.5, 7.17) = 7.979 m`,
//!   deployed angle `theta_d = atan2(7.17, -3.5) = 116.02 deg` from body +x.
//!   Gear position `p in [0, 1]` rotates the leg `theta = p * theta_d` about the
//!   hinge: stowed (`p = 0`) the foot lies along the body at `x = 10.979`,
//!   `r = 1.83`; the foot x decreases monotonically with `p`, so the deployed
//!   foot is the lowest point of the travel.
//! - **Gear aero.** `aero_drag_area_m2 = 6.0` (4 legs x ~0.5 m effective width x
//!   8 m x sin 64 deg x Cd ~1.0 x ~0.4 for shielding by the body wake and the
//!   plume), applied as `delta_ca = p * 6.0 / ref_area * cos(aoa)`.
//!   `aero_xcp_shift_m = -2.0` (legs add area near the base: CP moves aft).
//! - **Static tip-over angles (dry, CG 15.5 m above the foot plane).** Towards
//!   an edge between two legs: 22.3 deg; towards a leg: 30.1 deg.
//! - **Structural probes.** Nozzle exit centre plus rings at the outer radius
//!   `diameter/2 = 1.83` at `x = 0, 5, ..., 40` and `x = length = 41.2`,
//!   azimuths 0/90/180/270 deg: 41 probes. A probe at or below the ground with
//!   closing speed > 1.0 m/s, or in contact for more than 0.1 s, is a
//!   structural impact. Probes carry no force.

use super::aero::AeroCoeffs;
use super::config::GeometryConfig;
use super::contact::ContactParams;
use msgs::GearCommand;
use nalgebra::Vector3;
use serde::Deserialize;

/// Number of landing legs.
pub const LEGS: usize = 4;

/// `[landing_gear]` section of the vehicle file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandingGearConfig {
    /// Leg azimuths in body axes, from +y towards +z [deg].
    pub azimuths_deg: [f64; LEGS],
    pub hinge_x_m: f64,
    pub hinge_radius_m: f64,
    pub foot_radius_m: f64,
    pub foot_below_nozzle_m: f64,
    pub deploy_s: f64,
    pub stow_s: f64,
    pub stiffness_n_per_m: f64,
    pub damping_n_s_per_m: f64,
    pub leg_max_load_n: f64,
    pub friction_mu: f64,
    pub friction_v_eps_mps: f64,
    pub aero_drag_area_m2: f64,
    pub aero_xcp_shift_m: f64,
    pub structural_impact_speed_mps: f64,
    pub structural_contact_max_s: f64,
    pub probe_spacing_m: f64,
}

impl LandingGearConfig {
    pub fn validate(&self) -> Result<(), String> {
        fn pos(name: &str, v: f64) -> Result<(), String> {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(format!("landing_gear.{name}: must be finite and > 0"))
            }
        }
        fn nonneg(name: &str, v: f64) -> Result<(), String> {
            if v.is_finite() && v >= 0.0 {
                Ok(())
            } else {
                Err(format!("landing_gear.{name}: must be finite and >= 0"))
            }
        }
        for a in self.azimuths_deg {
            if !a.is_finite() {
                return Err("landing_gear.azimuths_deg: must be finite".into());
            }
        }
        if !self.hinge_x_m.is_finite() {
            return Err("landing_gear.hinge_x_m: must be finite".into());
        }
        pos("hinge_radius_m", self.hinge_radius_m)?;
        pos("deploy_s", self.deploy_s)?;
        pos("stow_s", self.stow_s)?;
        pos("stiffness_n_per_m", self.stiffness_n_per_m)?;
        pos("leg_max_load_n", self.leg_max_load_n)?;
        pos("friction_v_eps_mps", self.friction_v_eps_mps)?;
        pos(
            "structural_impact_speed_mps",
            self.structural_impact_speed_mps,
        )?;
        pos("structural_contact_max_s", self.structural_contact_max_s)?;
        pos("probe_spacing_m", self.probe_spacing_m)?;
        nonneg("damping_n_s_per_m", self.damping_n_s_per_m)?;
        nonneg("friction_mu", self.friction_mu)?;
        nonneg("aero_drag_area_m2", self.aero_drag_area_m2)?;
        nonneg("foot_below_nozzle_m", self.foot_below_nozzle_m)?;
        if !self.aero_xcp_shift_m.is_finite() {
            return Err("landing_gear.aero_xcp_shift_m: must be finite".into());
        }
        if !(self.foot_radius_m.is_finite() && self.foot_radius_m > self.hinge_radius_m) {
            return Err("landing_gear.foot_radius_m: must be finite and > hinge_radius_m".into());
        }
        Ok(())
    }
}

/// Leg geometry derived from a validated [`LandingGearConfig`].
#[derive(Debug, Clone, PartialEq)]
pub struct LandingGear {
    pub config: LandingGearConfig,
    length_m: f64,
    deployed_angle_rad: f64,
}

impl LandingGear {
    pub fn new(config: LandingGearConfig) -> Self {
        let dx = -config.foot_below_nozzle_m - config.hinge_x_m;
        let dr = config.foot_radius_m - config.hinge_radius_m;
        Self {
            length_m: dx.hypot(dr),
            deployed_angle_rad: dr.atan2(dx),
            config,
        }
    }

    pub fn leg_length_m(&self) -> f64 {
        self.length_m
    }

    /// Deployed leg angle from body +x [rad].
    pub fn deployed_angle_rad(&self) -> f64 {
        self.deployed_angle_rad
    }

    fn azimuth_unit(&self, i: usize) -> (f64, f64) {
        let a = self.config.azimuths_deg[i].to_radians();
        (a.cos(), a.sin())
    }

    /// Hinge of leg `i`, body axes, origin at the nozzle exit centre.
    pub fn hinge_body(&self, i: usize) -> Vector3<f64> {
        let (c, s) = self.azimuth_unit(i);
        let r = self.config.hinge_radius_m;
        Vector3::new(self.config.hinge_x_m, r * c, r * s)
    }

    /// Foot of leg `i` at gear position `pos` (clamped to [0, 1]), body axes,
    /// origin at the nozzle exit centre.
    pub fn foot_body(&self, i: usize, pos: f64) -> Vector3<f64> {
        let (c, s) = self.azimuth_unit(i);
        let theta = pos.clamp(0.0, 1.0) * self.deployed_angle_rad;
        let (st, ct) = theta.sin_cos();
        self.hinge_body(i) + Vector3::new(ct, st * c, st * s) * self.length_m
    }

    /// Foot-plane centre: `(-foot_below_nozzle_m, 0, 0)`.
    pub fn foot_plane_body(&self) -> Vector3<f64> {
        Vector3::new(-self.config.foot_below_nozzle_m, 0.0, 0.0)
    }

    pub fn contact_params(&self) -> ContactParams {
        let c = &self.config;
        ContactParams {
            stiffness_n_per_m: c.stiffness_n_per_m,
            damping_n_s_per_m: c.damping_n_s_per_m,
            friction_mu: c.friction_mu,
            friction_v_eps_mps: c.friction_v_eps_mps,
        }
    }

    /// Aero increment at gear position `pos`.
    pub fn aero(&self, pos: f64) -> GearAero {
        GearAero {
            pos: pos.clamp(0.0, 1.0),
            drag_area_m2: self.config.aero_drag_area_m2,
            xcp_shift_m: self.config.aero_xcp_shift_m,
        }
    }
}

/// Aerodynamic increment of the gear at position `pos`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearAero {
    pub pos: f64,
    pub drag_area_m2: f64,
    pub xcp_shift_m: f64,
}

impl GearAero {
    /// No gear contribution.
    pub const NONE: GearAero = GearAero {
        pos: 0.0,
        drag_area_m2: 0.0,
        xcp_shift_m: 0.0,
    };

    /// `ca += pos * drag_area / ref_area * cos(aoa)`; `xcp += pos * xcp_shift`;
    /// `cn` unchanged.
    pub fn apply(&self, c: AeroCoeffs, aoa_rad: f64, ref_area: f64) -> AeroCoeffs {
        AeroCoeffs {
            ca: c.ca + self.pos * self.drag_area_m2 / ref_area * aoa_rad.cos(),
            cn: c.cn,
            xcp: c.xcp + self.pos * self.xcp_shift_m,
        }
    }
}

/// Nozzle exit centre plus rings at radius `diameter/2`, `x = 0, s, 2s, ... <=
/// length` and `x = length`, azimuths 0/90/180/270 deg.
pub fn structural_probes(geometry: &GeometryConfig, spacing_m: f64) -> Vec<Vector3<f64>> {
    let r = geometry.diameter / 2.0;
    let mut xs = Vec::new();
    let mut k = 0usize;
    loop {
        let x = k as f64 * spacing_m;
        if x > geometry.length + 1e-9 {
            break;
        }
        xs.push(x);
        k += 1;
    }
    if xs
        .last()
        .is_none_or(|&x| (x - geometry.length).abs() > 1e-9)
    {
        xs.push(geometry.length);
    }
    let mut p = vec![Vector3::zeros()];
    for x in xs {
        for az in [0.0f64, 90.0, 180.0, 270.0] {
            let a = az.to_radians();
            p.push(Vector3::new(x, r * a.cos(), r * a.sin()));
        }
    }
    p
}

/// Gear position and lock state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearState {
    pub pos: f64,
    pub locked: bool,
}

/// Tolerance against rounding of the per-tick position increments (as
/// `ThrottleActuator` uses 1e-9 against the dt sum): 2000 x (1e-3 / 2.0) sums to
/// 0.9999999999999453, and 4000 x (1e-3 / 4.0) subtracted from 1.0 leaves 8.2e-14.
pub const GEAR_POS_SNAP: f64 = 1e-9;

/// Gear drive: constant-rate travel between stowed (0) and locked down (1).
#[derive(Debug, Clone, PartialEq)]
pub struct GearActuator {
    deploy_s: f64,
    stow_s: f64,
    pos: f64,
    locked: bool,
    lock_fails: bool,
}

impl GearActuator {
    /// Locked iff `initial_pos >= 1 - GEAR_POS_SNAP` (then pos is exactly 1.0).
    pub fn new(deploy_s: f64, stow_s: f64, initial_pos: f64) -> Self {
        let p = if initial_pos.is_nan() {
            0.0
        } else {
            initial_pos.clamp(0.0, 1.0)
        };
        let locked = p >= 1.0 - GEAR_POS_SNAP;
        Self {
            deploy_s,
            stow_s,
            pos: if locked { 1.0 } else { p },
            locked,
            lock_fails: false,
        }
    }

    /// Fault hook: the gear reaches position 1 but never locks (`true` also
    /// unlocks a locked gear).
    pub fn set_lock_failure(&mut self, fails: bool) {
        self.lock_fails = fails;
        if fails {
            self.locked = false;
        }
    }

    /// Deploy: `pos += dt/deploy_s`; if `pos >= 1 - GEAR_POS_SNAP` then pos = 1.0
    /// exactly and `locked = !lock_fails` (so the lock lands on the
    /// `deploy_s/dt`-th tick, not one later). Stow: unlocks at once,
    /// `pos -= dt/stow_s`; if `pos <= GEAR_POS_SNAP` then pos = 0.0 exactly.
    /// The position is a travel fraction, not a time; the snap keeps the end
    /// points exact and the result deterministic.
    pub fn update(&mut self, cmd: GearCommand, dt: f64) -> GearState {
        match cmd {
            GearCommand::Deploy => {
                self.pos += dt / self.deploy_s;
                if self.pos >= 1.0 - GEAR_POS_SNAP {
                    self.pos = 1.0;
                    self.locked = !self.lock_fails;
                }
            }
            GearCommand::Stow => {
                self.locked = false;
                self.pos -= dt / self.stow_s;
                if self.pos <= GEAR_POS_SNAP {
                    self.pos = 0.0;
                }
            }
        }
        self.state()
    }

    pub fn state(&self) -> GearState {
        GearState {
            pos: self.pos,
            locked: self.locked,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::config::VehicleConfig;
    use std::f64::consts::PI;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    fn cfg() -> VehicleConfig {
        VehicleConfig::load(Path::new(PATH)).unwrap()
    }

    fn gear() -> LandingGear {
        cfg().landing_gear()
    }

    #[test]
    fn leg_length_and_deployed_angle() {
        let g = gear();
        assert!((g.leg_length_m() - 3.5f64.hypot(7.17)).abs() < 1e-12);
        assert!((g.deployed_angle_rad().to_degrees() - 116.0197).abs() < 1e-3);
    }

    #[test]
    fn deployed_feet_at_spec_positions() {
        let g = gear();
        for (i, az) in [45.0f64, 135.0, 225.0, 315.0].iter().enumerate() {
            let f = g.foot_body(i, 1.0);
            let a = az.to_radians();
            assert!((f - Vector3::new(-0.5, 9.0 * a.cos(), 9.0 * a.sin())).norm() < 1e-9);
        }
        assert_eq!(g.foot_plane_body(), Vector3::new(-0.5, 0.0, 0.0));
    }

    #[test]
    fn stowed_feet_fold_along_the_body() {
        let g = gear();
        let a = 45.0f64.to_radians();
        let want = Vector3::new(3.0 + g.leg_length_m(), 1.83 * a.cos(), 1.83 * a.sin());
        assert!((g.foot_body(0, 0.0) - want).norm() < 1e-9);
    }

    #[test]
    fn foot_descends_monotonically_while_deploying() {
        let g = gear();
        for k in 0..100 {
            let a = g.foot_body(0, k as f64 / 100.0).x;
            let b = g.foot_body(0, (k + 1) as f64 / 100.0).x;
            assert!(b < a, "k = {k}");
        }
    }

    /// 1-DOF vertical touchdown on 4 legs; returns (peak per-leg load, max stroke).
    fn touchdown(c: &LandingGearConfig, m: f64, v0: f64) -> (f64, f64) {
        let p = LandingGear::new(c.clone()).contact_params();
        let dt = 1e-5;
        let (mut d, mut v) = (0.0f64, v0);
        let (mut peak, mut stroke) = (0.0f64, 0.0f64);
        let mut t = 0.0;
        while t < 3.0 {
            let n = foot_force_n(&p, d, v);
            peak = peak.max(n);
            stroke = stroke.max(d);
            let a = 9.81 - LEGS as f64 * n / m;
            d += v * dt;
            v += a * dt;
            t += dt;
            if d <= 0.0 {
                break;
            }
        }
        (peak, stroke)
    }

    fn foot_force_n(p: &ContactParams, d: f64, v: f64) -> f64 {
        super::super::contact::foot_force(p, &Vector3::z(), d, v, &Vector3::zeros()).normal_n
    }

    #[test]
    fn leg_max_load_breaks_between_5_and_6_mps() {
        let c = cfg();
        let cfg = &c.landing_gear;
        for m in [22_500.0, 25_000.0, 27_500.0] {
            let (p5, _) = touchdown(cfg, m, 5.0);
            let (p6, s6) = touchdown(cfg, m, 6.0);
            assert!(p5 < cfg.leg_max_load_n, "m {m}: {p5}");
            assert!(p6 > cfg.leg_max_load_n, "m {m}: {p6}");
            assert!(s6 < cfg.foot_below_nozzle_m, "m {m}: {s6}");
        }
    }

    #[test]
    fn deployed_gear_adds_drag_and_moves_cp_aft() {
        let g = gear();
        let base = AeroCoeffs {
            ca: -0.30,
            cn: 0.0,
            xcp: 24.0,
        };
        let c = g.aero(1.0).apply(base, PI, 10.52);
        assert!((c.ca - (-0.30 - 6.0 / 10.52)).abs() < 1e-12);
        assert!((c.xcp - 22.0).abs() < 1e-12 && c.cn == 0.0);
        assert_eq!(g.aero(0.0).apply(base, PI, 10.52), base);
        assert!((g.aero(0.5).apply(base, PI, 10.52).xcp - 23.0).abs() < 1e-12);
        assert_eq!(GearAero::NONE.apply(base, 0.3, 10.52), base);
    }

    #[test]
    fn probes_cover_nozzle_and_body() {
        let c = cfg();
        let p = structural_probes(&c.geometry, 5.0);
        assert_eq!(p.len(), 41);
        assert_eq!(p[0], Vector3::zeros());
        assert!(p.iter().any(|q| (q.x - 41.2).abs() < 1e-12));
        assert!(p[1..].iter().all(|q| (q.y.hypot(q.z) - 1.83).abs() < 1e-9));
    }

    const DT: f64 = 1e-3;

    #[test]
    fn actuator_deploys_in_two_seconds_and_locks_at_the_end() {
        let mut a = GearActuator::new(2.0, 4.0, 0.0);
        for _ in 0..1000 {
            a.update(GearCommand::Deploy, DT);
        }
        assert!((a.state().pos - 0.5).abs() < 1e-9 && !a.state().locked);
        for _ in 0..999 {
            a.update(GearCommand::Deploy, DT);
        }
        assert!(!a.state().locked && a.state().pos < 1.0); // tick 1999: still travelling
        a.update(GearCommand::Deploy, DT); // tick 2000: snaps and locks
        assert_eq!(
            a.state(),
            GearState {
                pos: 1.0,
                locked: true
            }
        );
    }

    #[test]
    fn actuator_stow_unlocks_at_once_and_takes_four_seconds() {
        let mut a = GearActuator::new(2.0, 4.0, 1.0);
        a.update(GearCommand::Stow, DT);
        assert!(!a.state().locked);
        for _ in 1..3999 {
            a.update(GearCommand::Stow, DT);
        }
        assert!(a.state().pos > 0.0);
        a.update(GearCommand::Stow, DT);
        assert_eq!(a.state().pos, 0.0);
    }

    #[test]
    fn actuator_reverses_mid_travel() {
        let mut a = GearActuator::new(2.0, 4.0, 0.0);
        for _ in 0..500 {
            a.update(GearCommand::Deploy, DT);
        }
        for _ in 0..500 {
            a.update(GearCommand::Stow, DT);
        }
        assert!((a.state().pos - 0.125).abs() < 1e-9);
    }

    #[test]
    fn lock_failure_reaches_down_but_never_locks() {
        let mut a = GearActuator::new(2.0, 4.0, 0.0);
        a.set_lock_failure(true);
        for _ in 0..3000 {
            a.update(GearCommand::Deploy, DT);
        }
        assert_eq!(
            a.state(),
            GearState {
                pos: 1.0,
                locked: false
            }
        );
        let mut b = GearActuator::new(2.0, 4.0, 1.0);
        b.set_lock_failure(true);
        assert!(!b.state().locked);
    }

    #[test]
    fn initial_position_one_starts_locked() {
        assert_eq!(
            GearActuator::new(2.0, 4.0, 1.0).state(),
            GearState {
                pos: 1.0,
                locked: true
            }
        );
        assert!(!GearActuator::new(2.0, 4.0, 0.7).state().locked);
    }

    #[test]
    fn actuator_snap_is_exact_at_other_rates() {
        let mut a = GearActuator::new(2.0, 4.0, 0.0);
        for k in 1..=200 {
            let s = a.update(GearCommand::Deploy, 1e-2);
            assert_eq!(s.locked, k == 200, "tick {k}");
        }
        assert_eq!(a.state().pos, 1.0);
        for k in 1..=400 {
            a.update(GearCommand::Stow, 1e-2);
            assert_eq!(a.state().pos == 0.0, k == 400, "tick {k}");
        }
    }
}
