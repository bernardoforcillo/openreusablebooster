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

/// Maximum number of points of the grid-fin effectiveness table.
pub const MAX_FIN_EFF_POINTS: usize = 8;

/// Maximum number of engines of the cluster (one bit of the engine mask each).
pub const MAX_ENGINES: usize = msgs::MAX_ENGINES;

/// Engine set: the centre engine only (engine 0).
pub const ENGINES_CENTRE: u16 = 0x001;
/// Engine set: the centre engine plus the outer pair at 0 and 180 deg
/// (engines 0, 1 and 5), with no net torque.
pub const ENGINES_THREE: u16 = 0x023;
/// Engine set: all nine engines (unused by the RTLS plan).
pub const ENGINES_ALL: u16 = 0x1FF;

/// Engine cluster known on board: engine 0 is the centre engine (on the
/// axis, the only gimballed one), engines `1..count` sit on the outer ring.
/// Without a `[cluster]` the vehicle has the single centre engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterParams {
    /// Number of engines, centre included (`1..=MAX_ENGINES`).
    pub count: usize,
    /// `(y, z)` of each engine at the nozzle exit plane, body axes, m. The
    /// first `count` are valid.
    pub mount_yz: [[f64; 2]; MAX_ENGINES],
}

impl ClusterParams {
    /// The single centre engine (a vehicle without `[cluster]`).
    pub const SINGLE: ClusterParams = ClusterParams {
        count: 1,
        mount_yz: [[0.0; 2]; MAX_ENGINES],
    };
}

/// One cold-gas RCS thruster: position and unit force direction in body
/// axes, thrust in N.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RcsThrusterParams {
    pub pos_b: [f64; 3],
    pub dir_b: [f64; 3],
    pub thrust_n: f64,
}

impl RcsThrusterParams {
    /// An unused slot.
    pub const NONE: RcsThrusterParams = RcsThrusterParams {
        pos_b: [0.0; 3],
        dir_b: [0.0; 3],
        thrust_n: 0.0,
    };
}

/// Cold-gas RCS: bit `j` of the valve mask is thruster `j`; the first
/// `count` thrusters are valid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RcsParams {
    pub thrusters: [RcsThrusterParams; msgs::MAX_RCS_THRUSTERS],
    pub count: usize,
    /// Specific impulse of the gas, s.
    pub isp_s: f64,
    /// Usable gas at start, kg (counted inside the dry mass).
    pub gas_kg: f64,
}

/// Four grid fins at azimuths 0, 90, 180 and 270 deg (from body +y towards
/// +z). SI units, angles in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinParams {
    /// Hinge station from the nozzle, m.
    pub hinge_x_m: f64,
    /// Radius of each fin's centre of pressure, m.
    pub span_radius_m: f64,
    /// Area of one fin, m^2.
    pub area_m2: f64,
    /// Normal-force slope per rad of deflection.
    pub cn_delta_per_rad: f64,
    /// Deflection limit, rad.
    pub max_rad: f64,
    /// Deflection rate limit, rad/s.
    pub rate_rad_s: f64,
    /// First-order time constant of the actuator, s.
    pub tau_s: f64,
    /// Duration of the linear deploy latch, s.
    pub deploy_s: f64,
    /// Axial drag area of one fully deployed fin, m^2.
    pub drag_area_m2: f64,
    /// Mach nodes of the effectiveness table (increasing); the first
    /// `eff_len` are valid.
    pub eff_mach: [f64; MAX_FIN_EFF_POINTS],
    /// Effectiveness at the `eff_mach` nodes.
    pub eff: [f64; MAX_FIN_EFF_POINTS],
    pub eff_len: usize,
}

/// Mission flown by the FSW and its targets, from the scenario `[mission]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MissionConfig {
    pub profile: msgs::MissionProfile,
    /// Sea point (east, north) from the pad, m: the aim before commit and
    /// the divert target.
    pub target_sea_en_m: [f64; 2],
    /// Altitude below which the descending vehicle may commit to the pad, m.
    pub commit_alt_m: f64,
}

impl MissionConfig {
    /// M1 landing (the scenario default).
    pub const LANDING: MissionConfig = MissionConfig {
        profile: msgs::MissionProfile::Landing,
        target_sea_en_m: [1000.0, 0.0],
        commit_alt_m: 60000.0,
    };
}

/// Linear interpolation of `(xs, ys)` saturated at the end nodes; NaN gives
/// the first node, an empty table 0. Same formula as the simulator's
/// `GridFins::effectiveness`.
pub(crate) fn interp_sat(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return 0.0;
    }
    if x.is_nan() || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i = xs[..n].partition_point(|&v| v <= x).clamp(1, n - 1);
    let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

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
    /// Engine cluster (`ClusterParams::SINGLE` without `[cluster]`).
    pub cluster: ClusterParams,
    /// Cold-gas RCS, if the vehicle has one.
    pub rcs: Option<RcsParams>,
    /// Grid fins, if the vehicle has them.
    pub fins: Option<FinParams>,
    /// Normal-force slope near aoa = 180 deg, per rad:
    /// `cn(M = 0, 165 deg) / (15 deg in rad)` of the aero table.
    pub cn_slope_180: f64,
    /// Centre of pressure at aoa = 180 deg (M = 0), m from the nozzle.
    pub xcp_180_m: f64,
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

    /// Thrust of `n_lit` engines at the same actual throttle `level`, N:
    /// `n_lit * thrust(level, p_amb)`. `n_lit = 1` is bit-identical to
    /// [`Self::thrust`].
    pub fn thrust_set(&self, level: f64, p_amb: f64, n_lit: u32) -> f64 {
        f64::from(n_lit) * self.thrust(level, p_amb)
    }

    /// Propellant flow of `n_lit` engines at the actual throttle `level`,
    /// kg/s: `n_lit * mdot(level)`.
    pub fn mdot_set(&self, level: f64, n_lit: u32) -> f64 {
        f64::from(n_lit) * self.mdot(level)
    }

    /// Grid-fin effectiveness at `mach` by linear interpolation, saturated at
    /// the end nodes (NaN gives the first node, as the simulator). 0 without
    /// fins.
    pub fn fin_eff(&self, mach: f64) -> f64 {
        match &self.fins {
            Some(f) => {
                let n = f.eff_len.min(MAX_FIN_EFF_POINTS);
                interp_sat(&f.eff_mach[..n], &f.eff[..n], mach)
            }
            None => 0.0,
        }
    }

    /// Fin-trim factor of the glide with the centre of gravity at `cg_x`:
    /// `1 - (xcp_180 - cg_x)/(hinge_x - cg_x)`, the share of the body normal
    /// force left once the fins hold the glide angle. 1.0 without fins.
    pub fn fin_trim_eta(&self, cg_x: f64) -> f64 {
        match &self.fins {
            Some(f) => 1.0 - (self.xcp_180_m - cg_x) / (f.hinge_x_m - cg_x),
            None => 1.0,
        }
    }

    /// `throttle` limited to `[min_throttle, max_throttle]`. Unlike
    /// `f64::clamp` it never panics, whatever the bounds (a configuration
    /// that skipped [`FswConfig::validate`]): the maximum wins.
    pub fn limit_throttle(&self, throttle: f64) -> f64 {
        throttle.max(self.min_throttle).min(self.max_throttle)
    }

    /// Checks every parameter: finite, positive where it divides or scales a
    /// physical quantity, throttle bounds ordered, `ca0` table usable, and the
    /// cluster, RCS and grid-fin data (counts within the fixed arrays, unit
    /// RCS directions, fin limit below pi/2, increasing effectiveness nodes).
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
        let c = &self.cluster;
        if !(1..=MAX_ENGINES).contains(&c.count) {
            return Err(ConfigError {
                field: "vehicle.cluster.count",
                rule: "must be in 1..=MAX_ENGINES",
            });
        }
        for yz in &c.mount_yz[..c.count] {
            finite("vehicle.cluster.mount_yz", yz[0])?;
            finite("vehicle.cluster.mount_yz", yz[1])?;
        }
        if let Some(r) = &self.rcs {
            if r.count > msgs::MAX_RCS_THRUSTERS {
                return Err(ConfigError {
                    field: "vehicle.rcs.count",
                    rule: "must not exceed MAX_RCS_THRUSTERS",
                });
            }
            positive("vehicle.rcs.isp_s", r.isp_s)?;
            non_negative("vehicle.rcs.gas_kg", r.gas_kg)?;
            for t in &r.thrusters[..r.count] {
                for p in t.pos_b {
                    finite("vehicle.rcs.pos_b", p)?;
                }
                let d = t.dir_b;
                let n = libm::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if !(n.is_finite() && (n - 1.0).abs() <= 1e-9) {
                    return Err(ConfigError {
                        field: "vehicle.rcs.dir_b",
                        rule: "must be a unit vector (+-1e-9)",
                    });
                }
                positive("vehicle.rcs.thrust_n", t.thrust_n)?;
            }
        }
        if let Some(f) = &self.fins {
            positive("vehicle.fins.hinge_x_m", f.hinge_x_m)?;
            positive("vehicle.fins.span_radius_m", f.span_radius_m)?;
            positive("vehicle.fins.area_m2", f.area_m2)?;
            positive("vehicle.fins.cn_delta_per_rad", f.cn_delta_per_rad)?;
            positive("vehicle.fins.max_rad", f.max_rad)?;
            if f.max_rad >= FRAC_PI_2 {
                return Err(ConfigError {
                    field: "vehicle.fins.max_rad",
                    rule: "must be below pi/2",
                });
            }
            positive("vehicle.fins.rate_rad_s", f.rate_rad_s)?;
            non_negative("vehicle.fins.tau_s", f.tau_s)?;
            positive("vehicle.fins.deploy_s", f.deploy_s)?;
            non_negative("vehicle.fins.drag_area_m2", f.drag_area_m2)?;
            if !(1..=MAX_FIN_EFF_POINTS).contains(&f.eff_len) {
                return Err(ConfigError {
                    field: "vehicle.fins.eff_len",
                    rule: "must be in 1..=MAX_FIN_EFF_POINTS",
                });
            }
            for i in 0..f.eff_len {
                finite("vehicle.fins.eff_mach", f.eff_mach[i])?;
                non_negative("vehicle.fins.eff", f.eff[i])?;
                if i > 0 && f.eff_mach[i] <= f.eff_mach[i - 1] {
                    return Err(ConfigError {
                        field: "vehicle.fins.eff_mach",
                        rule: "must be strictly increasing",
                    });
                }
            }
        }
        non_negative("vehicle.cn_slope_180", self.cn_slope_180)?;
        finite("vehicle.xcp_180_m", self.xcp_180_m)?;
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
        cluster: booster_cluster(),
        rcs: Some(booster_rcs()),
        fins: Some(booster_fins()),
        cn_slope_180: 0.6005 / 15.0f64.to_radians(),
        xcp_180_m: 24.0,
    }
}

/// `[cluster]` of `vehicles/booster.toml`: centre engine plus 8 engines on
/// radius 1.25 m at azimuths 0, 45, ..., 315 deg.
#[cfg(test)]
pub(crate) fn booster_cluster() -> ClusterParams {
    let mut mount_yz = [[0.0; 2]; MAX_ENGINES];
    for (i, yz) in mount_yz.iter_mut().enumerate().skip(1).take(8) {
        let az = ((i - 1) as f64 * 45.0).to_radians();
        let (s, c) = (libm::sin(az), libm::cos(az));
        *yz = [1.25 * c, 1.25 * s];
    }
    ClusterParams { count: 9, mount_yz }
}

/// `[rcs]` of `vehicles/booster.toml`.
#[cfg(test)]
pub(crate) fn booster_rcs() -> RcsParams {
    let t = |pos_b: [f64; 3], dir_b: [f64; 3], thrust_n: f64| RcsThrusterParams {
        pos_b,
        dir_b,
        thrust_n,
    };
    RcsParams {
        thrusters: [
            t([39.0, 1.83, 0.0], [0.0, -1.0, 0.0], 2000.0),
            t([39.0, 0.0, 1.83], [0.0, 0.0, -1.0], 2000.0),
            t([39.0, -1.83, 0.0], [0.0, 1.0, 0.0], 2000.0),
            t([39.0, 0.0, -1.83], [0.0, 0.0, 1.0], 2000.0),
            t([39.0, 1.83, 0.0], [0.0, 0.0, 1.0], 1000.0),
            t([39.0, -1.83, 0.0], [0.0, 0.0, -1.0], 1000.0),
            t([39.0, 1.83, 0.0], [0.0, 0.0, -1.0], 1000.0),
            t([39.0, -1.83, 0.0], [0.0, 0.0, 1.0], 1000.0),
        ],
        count: 8,
        isp_s: 70.0,
        gas_kg: 300.0,
    }
}

/// `[grid_fins]` of `vehicles/booster.toml`, angles in radians.
#[cfg(test)]
pub(crate) fn booster_fins() -> FinParams {
    let mut eff_mach = [0.0; MAX_FIN_EFF_POINTS];
    let mut eff = [0.0; MAX_FIN_EFF_POINTS];
    eff_mach[..6].copy_from_slice(&[0.0, 0.8, 1.0, 1.4, 2.0, 7.0]);
    eff[..6].copy_from_slice(&[1.0, 1.0, 0.5, 0.5, 0.8, 0.6]);
    FinParams {
        hinge_x_m: 38.5,
        span_radius_m: 2.6,
        area_m2: 1.5,
        cn_delta_per_rad: 2.5,
        max_rad: 20.0f64.to_radians(),
        rate_rad_s: 35.0f64.to_radians(),
        tau_s: 0.05,
        deploy_s: 1.0,
        drag_area_m2: 1.58,
        eff_mach,
        eff,
        eff_len: 6,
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
    /// Mission profile and targets.
    pub mission: MissionConfig,
}

impl FswConfig {
    /// Checks the whole boot configuration before the FSW is built: the
    /// vehicle (`VehicleParams::validate`), the pad coordinates and the
    /// navigation handover (finite state, non-degenerate quaternion,
    /// non-negative sigmas) and the mission (finite sea target, commit
    /// altitude > 0, RCS and grid fins present for the RTLS profile). The FSW
    /// itself never validates: the composition root calls this and refuses to
    /// fly an invalid configuration.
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
        let m = &self.mission;
        for v in m.target_sea_en_m {
            finite("mission.target_sea_en_m", v)?;
        }
        positive("mission.commit_alt_m", m.commit_alt_m)?;
        if m.profile == msgs::MissionProfile::Rtls
            && (self.vehicle.rcs.is_none() || self.vehicle.fins.is_none())
        {
            return Err(ConfigError {
                field: "mission.profile",
                rule: "rtls needs the RCS and the grid fins",
            });
        }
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
            mission: MissionConfig::LANDING,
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

    #[test]
    fn thrust_set_one_engine_is_bit_identical() {
        let v = booster();
        let levels = [0.0, 0.1, 0.4, 0.55, 0.7, 0.8, 0.95, 1.0, 1.2, f64::NAN];
        let pressures = [0.0, 101325.0];
        let mut n = 0;
        for l in levels {
            for p in pressures {
                assert_eq!(
                    v.thrust_set(l, p, 1).to_bits(),
                    v.thrust(l, p).to_bits(),
                    "level {l}, p {p}"
                );
                assert_eq!(v.mdot_set(l, 1).to_bits(), v.mdot(l).to_bits());
                n += 1;
            }
        }
        assert_eq!(n, 20);
    }

    #[test]
    fn thrust_set_scales_with_engine_count() {
        let v = booster();
        for (l, p) in [(0.4, 0.0), (0.7, 2000.0), (1.0, 101325.0)] {
            assert_eq!(v.thrust_set(l, p, 3), 3.0 * v.thrust(l, p));
            assert_eq!(v.mdot_set(l, 3), 3.0 * v.mdot(l));
        }
        assert_eq!(v.thrust_set(1.0, 0.0, 0), 0.0);
    }

    #[test]
    fn fin_eff_interpolates_and_clamps() {
        let v = booster();
        assert!((v.fin_eff(0.9) - 0.75).abs() < 1e-12, "{}", v.fin_eff(0.9));
        assert_eq!(v.fin_eff(10.0), 0.6);
        assert_eq!(v.fin_eff(7.0), 0.6);
        assert_eq!(v.fin_eff(0.5), 1.0);
        assert_eq!(v.fin_eff(-1.0), 1.0);
        assert_eq!(v.fin_eff(1.2), 0.5);
        assert!((v.fin_eff(1.7) - 0.65).abs() < 1e-12);
        let mut none = v;
        none.fins = None;
        assert_eq!(none.fin_eff(0.9), 0.0);
    }

    #[test]
    fn fin_trim_eta_value() {
        let v = booster();
        let eta = v.fin_trim_eta(14.0);
        assert!((eta - (1.0 - 10.0 / 24.5)).abs() < 1e-12);
        assert!((eta - 0.591837).abs() < 1e-6, "{eta}");
        let mut none = v;
        none.fins = None;
        assert_eq!(none.fin_trim_eta(14.0), 1.0);
    }

    #[test]
    fn ca0_saturates_above_last_node() {
        // The flat extension above Mach 5 that replaces a Mach 7 row.
        let v = booster();
        assert_eq!(v.ca0_at(7.0), v.ca0_at(5.0));
        assert_eq!(v.ca0_at(20.0), v.ca0_at(5.0));
        assert_eq!(v.ca0_at(5.0), 0.35);
    }

    #[test]
    fn booster_fixture_validates() {
        let v = booster();
        assert_eq!(v.validate(), Ok(()));
        assert!((v.cn_slope_180 - 2.2938).abs() < 1e-4, "{}", v.cn_slope_180);
        let mut single = v;
        single.cluster = ClusterParams::SINGLE;
        single.rcs = None;
        single.fins = None;
        assert_eq!(single.validate(), Ok(()));
    }

    #[test]
    fn validate_rejects_bad_cluster_rcs_fins() {
        type Breaker = fn(&mut VehicleParams);
        fn rcs(v: &mut VehicleParams) -> &mut RcsParams {
            v.rcs.as_mut().unwrap()
        }
        fn fins(v: &mut VehicleParams) -> &mut FinParams {
            v.fins.as_mut().unwrap()
        }
        let cases: [(Breaker, &str); 22] = [
            (|v| v.cluster.count = 0, "vehicle.cluster.count"),
            (
                |v| v.cluster.count = MAX_ENGINES + 1,
                "vehicle.cluster.count",
            ),
            (
                |v| v.cluster.mount_yz[8][1] = f64::NAN,
                "vehicle.cluster.mount_yz",
            ),
            (|v| rcs(v).count = 9, "vehicle.rcs.count"),
            (|v| rcs(v).isp_s = 0.0, "vehicle.rcs.isp_s"),
            (|v| rcs(v).gas_kg = -1.0, "vehicle.rcs.gas_kg"),
            (
                |v| rcs(v).thrusters[3].pos_b[0] = f64::INFINITY,
                "vehicle.rcs.pos_b",
            ),
            (
                |v| rcs(v).thrusters[2].dir_b = [0.0, 2.0, 0.0],
                "vehicle.rcs.dir_b",
            ),
            (
                |v| rcs(v).thrusters[7].thrust_n = 0.0,
                "vehicle.rcs.thrust_n",
            ),
            (|v| fins(v).hinge_x_m = 0.0, "vehicle.fins.hinge_x_m"),
            (|v| fins(v).area_m2 = f64::NAN, "vehicle.fins.area_m2"),
            (
                |v| fins(v).cn_delta_per_rad = -2.5,
                "vehicle.fins.cn_delta_per_rad",
            ),
            (|v| fins(v).max_rad = 0.0, "vehicle.fins.max_rad"),
            (|v| fins(v).max_rad = FRAC_PI_2, "vehicle.fins.max_rad"),
            (|v| fins(v).rate_rad_s = 0.0, "vehicle.fins.rate_rad_s"),
            (|v| fins(v).deploy_s = 0.0, "vehicle.fins.deploy_s"),
            (|v| fins(v).eff_len = 0, "vehicle.fins.eff_len"),
            (
                |v| fins(v).eff_len = MAX_FIN_EFF_POINTS + 1,
                "vehicle.fins.eff_len",
            ),
            (|v| fins(v).eff_mach[2] = 0.5, "vehicle.fins.eff_mach"),
            (|v| fins(v).eff[1] = -0.1, "vehicle.fins.eff"),
            (|v| v.cn_slope_180 = f64::NAN, "vehicle.cn_slope_180"),
            (|v| v.xcp_180_m = f64::INFINITY, "vehicle.xcp_180_m"),
        ];
        for (i, (break_it, field)) in cases.iter().enumerate() {
            let mut v = booster();
            break_it(&mut v);
            let Err(e) = v.validate() else {
                panic!("case {i} must be rejected");
            };
            assert_eq!(e.field, *field, "case {i}: {e}");
        }
        // Slots past `count` are not checked.
        let mut v = booster();
        v.cluster.count = 1;
        v.cluster.mount_yz[3] = [f64::NAN; 2];
        rcs(&mut v).count = 2;
        rcs(&mut v).thrusters[5] = RcsThrusterParams::NONE;
        assert_eq!(v.validate(), Ok(()));
    }

    #[test]
    fn mission_config_is_validated() {
        assert_eq!(config().mission, MissionConfig::LANDING);
        assert_eq!(
            MissionConfig::LANDING.profile,
            msgs::MissionProfile::Landing
        );
        assert_eq!(MissionConfig::LANDING.target_sea_en_m, [1000.0, 0.0]);
        assert_eq!(MissionConfig::LANDING.commit_alt_m, 60000.0);
        let mut c = config();
        c.mission.profile = msgs::MissionProfile::Rtls;
        assert_eq!(c.validate(), Ok(()));
        c.vehicle.rcs = None;
        assert_eq!(c.validate().unwrap_err().field, "mission.profile");
        let mut c = config();
        c.mission.profile = msgs::MissionProfile::Rtls;
        c.vehicle.fins = None;
        assert_eq!(c.validate().unwrap_err().field, "mission.profile");
        let mut c = config();
        c.mission.commit_alt_m = 0.0;
        assert_eq!(c.validate().unwrap_err().field, "mission.commit_alt_m");
        let mut c = config();
        c.mission.target_sea_en_m[1] = f64::NAN;
        assert_eq!(c.validate().unwrap_err().field, "mission.target_sea_en_m");
        // The Landing profile flies without RCS or fins (M1 vehicles).
        let mut c = config();
        c.vehicle.rcs = None;
        c.vehicle.fins = None;
        assert_eq!(c.validate(), Ok(()));
    }
}
