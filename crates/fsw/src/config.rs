//! FSW boot parameters: the vehicle it knows about, the pad and the navigation
//! handover state.
//!
//! The mass and engine formulas repeat `MassModel::properties` and
//! `LinearEngine` of the simulator: the FSW cannot depend on `sim-models`, and
//! Task 5 compares the two sides numerically.

use crate::env::G0;
use core::f64::consts::{FRAC_PI_2, PI};
use core::fmt;

/// Maximum number of points of the `ca0(Mach)` table.
pub const MAX_AERO_POINTS: usize = 16;

/// Vehicle data known on board. SI units, angles in radians; body axis +x
/// towards the nose, x = 0 at the nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleParams {
    /// Dry mass, kg.
    pub dry_mass: f64,
    /// Dry center of gravity from the nozzle, m.
    pub dry_cg_x: f64,
    /// Dry transverse (yy) moment of inertia about the dry CG, kg m^2.
    pub dry_inertia_t: f64,
    /// Inner radius of the tank, m.
    pub tank_radius: f64,
    /// Tank bottom from the nozzle, m.
    pub tank_bottom_x: f64,
    /// Mean propellant density, kg/m^3.
    pub prop_density: f64,
    /// Vacuum thrust at throttle 1, N.
    pub thrust_vac: f64,
    /// Vacuum specific impulse, s.
    pub isp_vac: f64,
    /// Nozzle exit area, m^2.
    pub exit_area: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
    /// Delay between the ignition command and the thrust, s.
    pub ignition_delay_s: f64,
    /// First-order time constant of the throttle, s.
    pub throttle_tau_s: f64,
    /// Maximum gimbal deflection per axis, rad.
    pub gimbal_max_rad: f64,
    /// Maximum gimbal rate, rad/s.
    pub gimbal_rate_rad_s: f64,
    /// Aerodynamic reference area, m^2.
    pub ref_area: f64,
    /// Mach nodes of the `ca0` table (increasing); the first `ca0_len` are valid.
    pub ca0_mach: [f64; MAX_AERO_POINTS],
    /// Axial coefficient at zero incidence (magnitude) at the `ca0_mach` nodes.
    pub ca0: [f64; MAX_AERO_POINTS],
    pub ca0_len: usize,
    /// Foot plane (lowest point of the deployed landing gear) below the
    /// nozzle exit plane, m. The FSW ground reference (`base_altitude`) is
    /// the foot plane, `cg_x + foot_offset_m` behind the CG.
    pub foot_offset_m: f64,
    /// Axial drag area of the fully deployed landing gear, m^2: the gear
    /// adds `gear_pos·gear_drag_area_m2·q` to the drag (engine-first descent).
    pub gear_drag_area_m2: f64,
}

/// Mass, center of gravity and transverse inertia with a given propellant load.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProps {
    /// kg.
    pub mass: f64,
    /// Combined center of gravity from the nozzle, m.
    pub cg_x: f64,
    /// Transverse (yy) inertia about the combined CG, kg m^2.
    pub inertia_t: f64,
}

impl VehicleParams {
    /// Mass, center of gravity and transverse inertia with `prop_mass` kg of
    /// propellant: solid cylinder on the tank bottom, plus the parallel-axis
    /// theorem (as in `MassModel::properties`).
    pub fn mass_props(&self, prop_mass: f64) -> MassProps {
        let mp = prop_mass.max(0.0);
        if mp == 0.0 {
            return MassProps {
                mass: self.dry_mass,
                cg_x: self.dry_cg_x,
                inertia_t: self.dry_inertia_t,
            };
        }
        let r2 = self.tank_radius * self.tank_radius;
        let h = mp / (self.prop_density * PI * r2);
        let xp = self.tank_bottom_x + 0.5 * h;
        let mass = self.dry_mass + mp;
        let cg_x = (self.dry_mass * self.dry_cg_x + mp * xp) / mass;
        let ip_t = mp * (3.0 * r2 + h * h) / 12.0;
        let dd = self.dry_cg_x - cg_x;
        let dp = xp - cg_x;
        let shift = self.dry_mass * dd * dd + mp * dp * dp;
        MassProps {
            mass,
            cg_x,
            inertia_t: self.dry_inertia_t + ip_t + shift,
        }
    }

    /// `ca0(Mach)` by linear interpolation, saturated at the end nodes (NaN
    /// gives the first node; an empty table gives 0).
    pub fn ca0_at(&self, mach: f64) -> f64 {
        let n = self.ca0_len.min(MAX_AERO_POINTS);
        if n == 0 {
            return 0.0;
        }
        let (xs, ys) = (&self.ca0_mach[..n], &self.ca0[..n]);
        if mach.is_nan() || mach <= xs[0] {
            return ys[0];
        }
        if mach >= xs[n - 1] {
            return ys[n - 1];
        }
        for i in 1..n {
            if mach <= xs[i] {
                let (x0, x1) = (xs[i - 1], xs[i]);
                let u = (mach - x0) / (x1 - x0);
                return ys[i - 1] + u * (ys[i] - ys[i - 1]);
            }
        }
        ys[n - 1]
    }

    /// Thrust with the actual throttle `throttle` and the ambient pressure `p_amb`
    /// (Pa), as in `LinearEngine`: throttle <= 0 (or NaN) means engine off,
    /// otherwise the throttle is limited to `[min, max]` and the thrust is never
    /// negative.
    pub fn thrust(&self, throttle: f64, p_amb: f64) -> f64 {
        if throttle.is_nan() || throttle <= 0.0 {
            return 0.0;
        }
        let thr = self.limit_throttle(throttle);
        (thr * self.thrust_vac - p_amb * self.exit_area).max(0.0)
    }

    /// Propellant flow rate (positive) with the actual throttle `throttle`, kg/s.
    pub fn mdot(&self, throttle: f64) -> f64 {
        if throttle.is_nan() || throttle <= 0.0 {
            return 0.0;
        }
        let thr = self.limit_throttle(throttle);
        thr * self.thrust_vac / (self.isp_vac * G0)
    }

    /// `throttle` limited to `[min_throttle, max_throttle]`. Unlike
    /// `f64::clamp` it never panics, whatever the bounds (a configuration
    /// that skipped [`FswConfig::validate`]): the maximum wins.
    pub fn limit_throttle(&self, throttle: f64) -> f64 {
        throttle.max(self.min_throttle).min(self.max_throttle)
    }

    /// Checks every parameter: finite, positive where it divides or scales a
    /// physical quantity, throttle bounds ordered, `ca0` table usable.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("vehicle.dry_mass", self.dry_mass)?;
        positive("vehicle.dry_cg_x", self.dry_cg_x)?;
        positive("vehicle.dry_inertia_t", self.dry_inertia_t)?;
        positive("vehicle.tank_radius", self.tank_radius)?;
        finite("vehicle.tank_bottom_x", self.tank_bottom_x)?;
        positive("vehicle.prop_density", self.prop_density)?;
        positive("vehicle.thrust_vac", self.thrust_vac)?;
        positive("vehicle.isp_vac", self.isp_vac)?;
        non_negative("vehicle.exit_area", self.exit_area)?;
        non_negative("vehicle.min_throttle", self.min_throttle)?;
        positive("vehicle.max_throttle", self.max_throttle)?;
        if self.min_throttle > self.max_throttle {
            return Err(ConfigError {
                field: "vehicle.min_throttle",
                rule: "must not exceed vehicle.max_throttle",
            });
        }
        non_negative("vehicle.ignition_delay_s", self.ignition_delay_s)?;
        non_negative("vehicle.throttle_tau_s", self.throttle_tau_s)?;
        positive("vehicle.gimbal_max_rad", self.gimbal_max_rad)?;
        positive("vehicle.gimbal_rate_rad_s", self.gimbal_rate_rad_s)?;
        positive("vehicle.ref_area", self.ref_area)?;
        if self.ca0_len > MAX_AERO_POINTS {
            return Err(ConfigError {
                field: "vehicle.ca0_len",
                rule: "must not exceed MAX_AERO_POINTS",
            });
        }
        let n = self.ca0_len;
        for i in 0..n {
            finite("vehicle.ca0_mach", self.ca0_mach[i])?;
            finite("vehicle.ca0", self.ca0[i])?;
            if i > 0 && self.ca0_mach[i] <= self.ca0_mach[i - 1] {
                return Err(ConfigError {
                    field: "vehicle.ca0_mach",
                    rule: "must be strictly increasing",
                });
            }
        }
        non_negative("vehicle.foot_offset_m", self.foot_offset_m)?;
        non_negative("vehicle.gear_drag_area_m2", self.gear_drag_area_m2)?;
        Ok(())
    }
}

/// A parameter of [`FswConfig`] that breaks a rule of
/// [`FswConfig::validate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigError {
    /// Path of the parameter, e.g. `vehicle.min_throttle`.
    pub field: &'static str,
    pub rule: &'static str,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.field, self.rule)
    }
}

fn finite(field: &'static str, v: f64) -> Result<(), ConfigError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ConfigError {
            field,
            rule: "must be finite",
        })
    }
}

fn positive(field: &'static str, v: f64) -> Result<(), ConfigError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(ConfigError {
            field,
            rule: "must be finite and > 0",
        })
    }
}

fn non_negative(field: &'static str, v: f64) -> Result<(), ConfigError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(ConfigError {
            field,
            rule: "must be finite and >= 0",
        })
    }
}

/// Vehicle of `vehicles/booster.toml`, copied as literals for the in-file
/// tests of the crate. `ca0` is the magnitude of the aoa = 180° column of the
/// `ca` table.
#[cfg(test)]
pub(crate) fn booster() -> VehicleParams {
    let mut ca0_mach = [0.0; MAX_AERO_POINTS];
    let mut ca0 = [0.0; MAX_AERO_POINTS];
    let mach = [0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0];
    let ca = [
        0.30, 0.30, 0.35, 0.55, 0.80, 1.15, 1.20, 1.10, 0.90, 0.70, 0.50, 0.35,
    ];
    ca0_mach[..12].copy_from_slice(&mach);
    ca0[..12].copy_from_slice(&ca);
    VehicleParams {
        dry_mass: 22200.0,
        dry_cg_x: 15.0,
        dry_inertia_t: 3.0e6,
        tank_radius: 1.83,
        tank_bottom_x: 2.0,
        prop_density: 1000.0,
        thrust_vac: 914e3,
        isp_vac: 311.0,
        exit_area: 0.68,
        min_throttle: 0.40,
        max_throttle: 1.0,
        ignition_delay_s: 0.2,
        throttle_tau_s: 0.1,
        gimbal_max_rad: 5.0f64.to_radians(),
        gimbal_rate_rad_s: 20.0f64.to_radians(),
        ref_area: 10.52,
        ca0_mach,
        ca0,
        ca0_len: 12,
        foot_offset_m: 0.5,
        gear_drag_area_m2: 6.0,
    }
}

/// Lateral guidance law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LateralLaw {
    /// Position -> velocity cascade (the M1 verdict law).
    Cascade,
    /// ZEM/ZEV, for comparison.
    ZemZev,
}

/// FSW boot configuration, loaded before flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FswConfig {
    pub vehicle: VehicleParams,
    /// Latitude (spherical) of the pad, rad.
    pub pad_lat_rad: f64,
    /// Longitude of the pad, rad.
    pub pad_lon_rad: f64,
    /// Navigation handover state.
    pub init: msgs::NavInit,
    pub lateral: LateralLaw,
}

impl FswConfig {
    /// Checks the whole boot configuration before the FSW is built: the
    /// vehicle (`VehicleParams::validate`), the pad coordinates and the
    /// navigation handover (finite state, non-degenerate quaternion,
    /// non-negative sigmas). The FSW itself never validates: the composition
    /// root calls this and refuses to fly an invalid configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.vehicle.validate()?;
        finite("pad_lat_rad", self.pad_lat_rad)?;
        if !(-FRAC_PI_2..=FRAC_PI_2).contains(&self.pad_lat_rad) {
            return Err(ConfigError {
                field: "pad_lat_rad",
                rule: "must be within [-pi/2, pi/2]",
            });
        }
        finite("pad_lon_rad", self.pad_lon_rad)?;
        let i = &self.init;
        for v in i.pos_ecef {
            finite("init.pos_ecef", v)?;
        }
        for v in i.vel_ecef {
            finite("init.vel_ecef", v)?;
        }
        for v in i.q_ecef_b {
            finite("init.q_ecef_b", v)?;
        }
        let q2: f64 = i.q_ecef_b.iter().map(|v| v * v).sum();
        if q2 < 1e-12 {
            return Err(ConfigError {
                field: "init.q_ecef_b",
                rule: "must not be zero",
            });
        }
        finite("init.prop_mass_kg", i.prop_mass_kg)?;
        non_negative("init.sigma_pos_m", i.sigma_pos_m)?;
        non_negative("init.sigma_vel_mps", i.sigma_vel_mps)?;
        non_negative("init.sigma_att_rad", i.sigma_att_rad)?;
        non_negative("init.sigma_prop_kg", i.sigma_prop_kg)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_mass_props() {
        let v = booster();
        let m = v.mass_props(0.0);
        assert_eq!(m.mass, 22200.0);
        assert_eq!(m.cg_x, 15.0);
        assert_eq!(m.inertia_t, 3e6);
        assert_eq!(
            m,
            MassProps {
                mass: v.dry_mass,
                cg_x: v.dry_cg_x,
                inertia_t: v.dry_inertia_t
            }
        );
    }

    #[test]
    fn ca0_interpolates_and_clamps() {
        let mut v = booster();
        v.ca0_mach[..2].copy_from_slice(&[0.0, 1.0]);
        v.ca0[..2].copy_from_slice(&[0.30, 1.20]);
        v.ca0_len = 2;
        assert!((v.ca0_at(0.5) - 0.75).abs() < 1e-15);
        assert_eq!(v.ca0_at(-1.0), 0.30);
        assert_eq!(v.ca0_at(9.0), 1.20);
    }

    #[test]
    fn booster_ca0_nodes() {
        let v = booster();
        assert_eq!(v.ca0_at(0.0), 0.30);
        assert_eq!(v.ca0_at(1.1), 1.20);
        assert!((v.ca0_at(1.05) - 1.175).abs() < 1e-12);
        assert_eq!(v.ca0_at(f64::NAN), 0.30);
        let mut e = v;
        e.ca0_len = 0;
        assert_eq!(e.ca0_at(1.0), 0.0);
    }

    #[test]
    fn mass_props_grow_with_propellant() {
        let v = booster();
        let p = v.mass_props(10000.0);
        let h = 10000.0 / (1000.0 * PI * 1.83 * 1.83);
        let cg = (22200.0 * 15.0 + 10000.0 * (2.0 + h / 2.0)) / 32200.0;
        assert_eq!(p.mass, 32200.0);
        assert!((p.cg_x - cg).abs() < 1e-9);
        assert!(p.inertia_t > v.dry_inertia_t);
        assert_eq!(v.mass_props(-5.0), v.mass_props(0.0));
    }

    fn config() -> FswConfig {
        FswConfig {
            vehicle: booster(),
            pad_lat_rad: 28.5f64.to_radians(),
            pad_lon_rad: -80.6f64.to_radians(),
            init: msgs::NavInit {
                t: msgs::TimeNs(0),
                pos_ecef: [6.0e6, 0.0, 0.0],
                vel_ecef: [0.0; 3],
                q_ecef_b: [1.0, 0.0, 0.0, 0.0],
                prop_mass_kg: 4000.0,
                sigma_pos_m: 3.0,
                sigma_vel_mps: 0.3,
                sigma_att_rad: 0.01,
                sigma_prop_kg: 50.0,
            },
            lateral: LateralLaw::Cascade,
        }
    }

    #[test]
    fn valid_config_passes() {
        assert_eq!(config().validate(), Ok(()));
        let mut c = config();
        // Bounds may coincide, sigmas may be zero.
        c.vehicle.min_throttle = 1.0;
        c.init.sigma_prop_kg = 0.0;
        // The foot plane may coincide with the nozzle exit plane.
        c.vehicle.foot_offset_m = 0.0;
        assert_eq!(c.validate(), Ok(()));
    }

    #[test]
    fn invalid_configs_are_rejected_with_the_field() {
        type Breaker = fn(&mut FswConfig);
        let cases: [(Breaker, &str); 21] = [
            (|c| c.vehicle.min_throttle = 1.1, "vehicle.min_throttle"),
            (|c| c.vehicle.max_throttle = 0.3, "vehicle.min_throttle"),
            (
                |c| c.vehicle.min_throttle = f64::NAN,
                "vehicle.min_throttle",
            ),
            (|c| c.vehicle.min_throttle = -0.1, "vehicle.min_throttle"),
            (
                |c| c.vehicle.max_throttle = f64::INFINITY,
                "vehicle.max_throttle",
            ),
            (
                |c| c.vehicle.gimbal_max_rad = -0.1,
                "vehicle.gimbal_max_rad",
            ),
            (
                |c| c.vehicle.gimbal_max_rad = f64::NAN,
                "vehicle.gimbal_max_rad",
            ),
            (
                |c| c.vehicle.gimbal_rate_rad_s = 0.0,
                "vehicle.gimbal_rate_rad_s",
            ),
            (|c| c.vehicle.dry_mass = 0.0, "vehicle.dry_mass"),
            (|c| c.vehicle.dry_cg_x = f64::NAN, "vehicle.dry_cg_x"),
            (|c| c.vehicle.thrust_vac = -1.0, "vehicle.thrust_vac"),
            (
                |c| c.vehicle.ca0_len = MAX_AERO_POINTS + 1,
                "vehicle.ca0_len",
            ),
            (|c| c.vehicle.ca0_mach[3] = 0.1, "vehicle.ca0_mach"),
            (|c| c.vehicle.ca0[2] = f64::NAN, "vehicle.ca0"),
            (|c| c.vehicle.foot_offset_m = -0.1, "vehicle.foot_offset_m"),
            (
                |c| c.vehicle.foot_offset_m = f64::NAN,
                "vehicle.foot_offset_m",
            ),
            (
                |c| c.vehicle.gear_drag_area_m2 = -1.0,
                "vehicle.gear_drag_area_m2",
            ),
            (|c| c.pad_lat_rad = 2.0, "pad_lat_rad"),
            (|c| c.init.q_ecef_b = [0.0; 4], "init.q_ecef_b"),
            (|c| c.init.pos_ecef[1] = f64::NAN, "init.pos_ecef"),
            (|c| c.init.sigma_att_rad = -1.0, "init.sigma_att_rad"),
        ];
        for (i, (break_it, field)) in cases.iter().enumerate() {
            let mut c = config();
            break_it(&mut c);
            let Err(e) = c.validate() else {
                panic!("case {i} must be rejected");
            };
            assert_eq!(e.field, *field, "case {i}: {e}");
        }
    }

    #[test]
    fn throttle_limit_never_panics() {
        let mut v = booster();
        assert_eq!(v.limit_throttle(0.1), 0.4);
        assert_eq!(v.limit_throttle(1.5), 1.0);
        // Crossed or NaN bounds (an unvalidated configuration): no panic.
        v.min_throttle = 0.9;
        v.max_throttle = 0.3;
        assert_eq!(v.limit_throttle(0.5), 0.3);
        assert!(v.thrust(0.5, 0.0).is_finite());
        assert!(v.mdot(0.5).is_finite());
        v.min_throttle = f64::NAN;
        v.max_throttle = f64::NAN;
        assert_eq!(v.limit_throttle(0.5), 0.5);
    }

    #[test]
    fn engine_thrust_and_mdot() {
        let v = booster();
        assert_eq!(v.thrust(0.0, 0.0), 0.0);
        assert_eq!(v.thrust(f64::NAN, 0.0), 0.0);
        assert_eq!(v.mdot(-1.0), 0.0);
        // Throttle limited to the minimum and back-pressure at sea level.
        assert_eq!(v.thrust(0.1, 101325.0), v.thrust(0.4, 101325.0));
        assert!((v.thrust(1.0, 101325.0) - (914e3 - 101325.0 * 0.68)).abs() < 1e-6);
        assert!((v.mdot(1.0) - 914e3 / (311.0 * G0)).abs() < 1e-9);
        // Never negative.
        assert_eq!(v.thrust(0.4, 1e7), 0.0);
    }
}
