//! Engine-off point-mass fall, used by the event manager to aim the sampled
//! horizontal velocity (Decision 12).
//!
//! A port of `sim-runner`'s `campaign::ballistic::Ballistic::fall` without
//! the ignition prediction (`orb-lab` may not depend on `sim-runner`): a
//! 3-DOF point mass (the CG) in a flat ENU frame, gravity `G`, the US76
//! atmosphere at geopotential altitude, drag `|ca(M, π)|·q·S` along −v, no
//! wind, constant mass `dry + prop`, explicit midpoint steps of `DT`. The
//! fall ends when the CG height reaches the base height `cg_x(prop) +
//! foot_offset` of a vertical vehicle (the foot plane touches the ground),
//! linearly interpolated inside the last step.

use crate::error::LabError;
use orb_lab_gpu::EnvParams;
use orb_lab_gpu::cpu::actuators::mass_props;
use sim_models::env::earth::geometric_to_geopotential;
use sim_models::env::{Atmosphere, UsStd1976};
use sim_models::vehicle::{Aero, TableAero, VehicleConfig};
use std::f64::consts::PI;

/// Gravity of the flat-Earth model, m/s^2.
const G: f64 = 9.80;
/// Integration step, s.
const DT: f64 = 0.01;
/// Step limit (10000 s): any fall ends long before.
const MAX_STEPS: u64 = 1_000_000;
/// Speed below which drag is zero, m/s.
const MIN_SPEED: f64 = 1e-3;

/// One vertical fall with its horizontal drag tracer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallReach {
    /// Time to impact, s.
    pub t_fall_s: f64,
    /// `∫u dt` up to impact, s: a small horizontal speed `s` moves the impact
    /// point by `s·reach_s` (`reach_s == t_fall_s` without drag).
    pub reach_s: f64,
}

/// The point-mass fall model of one vehicle.
pub struct FallModel {
    vehicle: VehicleConfig,
    nominal: EnvParams,
    aero: TableAero,
    ref_area: f64,
    foot_offset: f64,
    drag: bool,
}

impl FallModel {
    /// The model of `vehicle` with the nominal parameters `nominal` (dry
    /// mass and CG); `drag = false` drops the aerodynamic drag.
    pub fn new(vehicle: &VehicleConfig, nominal: &EnvParams, drag: bool) -> Result<Self, LabError> {
        let aero = vehicle
            .aero()
            .map_err(|e| LabError::Config(format!("vehicle aero table: {e}")))?;
        Ok(FallModel {
            vehicle: vehicle.clone(),
            nominal: nominal.clone(),
            aero,
            ref_area: vehicle.geometry.ref_area,
            foot_offset: vehicle.landing_gear.foot_below_nozzle_m,
            drag,
        })
    }

    /// CG height above the foot plane of a vertical vehicle, m.
    pub fn base_height_m(&self, prop_kg: f64) -> f64 {
        mass_props(&self.vehicle, &self.nominal, prop_kg).cg_x + self.foot_offset
    }

    fn mass(&self, prop_kg: f64) -> f64 {
        self.nominal.dry_mass_kg + prop_kg
    }

    /// Drag deceleration per unit velocity, `drag/(m·|v|)`, 1/s.
    fn drag_k(&self, h: f64, speed: f64, m: f64) -> f64 {
        if !self.drag || speed <= MIN_SPEED {
            return 0.0;
        }
        let atm = UsStd1976.sample(geometric_to_geopotential(h));
        if atm.density <= 0.0 || atm.speed_of_sound <= 0.0 {
            return 0.0;
        }
        let ca = self.aero.coeffs(speed / atm.speed_of_sound, PI).ca.abs();
        let drag = ca * 0.5 * atm.density * speed * speed * self.ref_area;
        drag / (m * speed)
    }

    fn accel(&self, h: f64, v: [f64; 3], m: f64) -> [f64; 3] {
        let k = self.drag_k(h, (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(), m);
        [-k * v[0], -k * v[1], -G - k * v[2]]
    }

    /// Impact point (E, N) relative to the start of a fall from CG altitude
    /// `alt_m` with ground velocity `vel_enu` and propellant `prop_kg`
    /// (NaN if the fall never ends).
    pub fn impact_en(&self, alt_m: f64, vel_enu: [f64; 3], prop_kg: f64) -> [f64; 2] {
        let m = self.mass(prop_kg);
        let base_h = self.base_height_m(prop_kg);
        let mut p = [0.0, 0.0, alt_m];
        let mut v = vel_enu;
        for _ in 0..MAX_STEPS {
            let a1 = self.accel(p[2], v, m);
            let mut p_mid = p;
            let mut v_mid = v;
            for i in 0..3 {
                p_mid[i] += 0.5 * DT * v[i];
                v_mid[i] += 0.5 * DT * a1[i];
            }
            let a2 = self.accel(p_mid[2], v_mid, m);
            let mut p_new = p;
            let mut v_new = v;
            for i in 0..3 {
                p_new[i] += DT * v_mid[i];
                v_new[i] += DT * a2[i];
            }
            if p_new[2] <= base_h {
                // Linear interpolation to base height 0.
                let f = (p[2] - base_h) / (p[2] - p_new[2]);
                return [p[0] + f * (p_new[0] - p[0]), p[1] + f * (p_new[1] - p[1])];
            }
            p = p_new;
            v = v_new;
        }
        [f64::NAN; 2]
    }

    /// One vertical fall from CG altitude `alt_m` at descent speed
    /// `descent_mps`, with the horizontal tracer `u` (`u0 = 1`,
    /// `du/dt = −(drag/(m·|v|))·u`) integrated by the same midpoint steps.
    /// Returns the fall time and `∫u dt` (both NaN if the fall never ends).
    pub fn reach(&self, alt_m: f64, descent_mps: f64, prop_kg: f64) -> FallReach {
        let m = self.mass(prop_kg);
        let base_h = self.base_height_m(prop_kg);
        let (mut h, mut vz, mut u, mut r) = (alt_m, -descent_mps, 1.0, 0.0);
        for k in 0..MAX_STEPS {
            let k1 = self.drag_k(h, vz.abs(), m);
            let h_mid = h + 0.5 * DT * vz;
            let vz_mid = vz + 0.5 * DT * (-G - k1 * vz);
            let u_mid = u - 0.5 * DT * k1 * u;
            let k2 = self.drag_k(h_mid, vz_mid.abs(), m);
            let h_new = h + DT * vz_mid;
            let vz_new = vz + DT * (-G - k2 * vz_mid);
            let u_new = u - DT * k2 * u_mid;
            let r_new = r + DT * u_mid;
            if h_new <= base_h {
                // Linear interpolation to base height 0.
                let f = (h - base_h) / (h - h_new);
                return FallReach {
                    t_fall_s: (k as f64 + f) * DT,
                    reach_s: r + f * (r_new - r),
                };
            }
            (h, vz, u, r) = (h_new, vz_new, u_new, r_new);
        }
        FallReach {
            t_fall_s: f64::NAN,
            reach_s: f64::NAN,
        }
    }
}
