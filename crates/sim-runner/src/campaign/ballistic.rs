//! Engine-off fall of a point mass, used by the sampler to aim the impact
//! point and to predict the ignition instant of the flight software.
//!
//! The point mass is the CG (`alt_m` is the CG altitude, as in a scenario).
//! Ground contact and the flight software use the foot plane (deployed
//! landing gear, `foot_offset_m` below the nozzle exit plane), `cg_x(prop) +
//! foot_offset_m` below the CG of a vertical vehicle: the fall uses the base
//! height `h_base = h − cg_x − foot_offset_m` for the impact and the ignition
//! prediction. The radar altimeter is mounted at the nozzle exit plane, so
//! its threshold uses the nozzle height `h_nozzle = h − cg_x`.

use crate::wiring::vehicle_params;
use fsw::config::VehicleParams;
use fsw::guidance::predictor::{H_IGN, ignition_prediction};
use sim_models::env::earth::geometric_to_geopotential;
use sim_models::env::{Atmosphere, UsStd1976};
use sim_models::vehicle::{Aero, TableAero, VehicleConfig};
use std::f64::consts::PI;

/// Gravity of the flat-Earth model, m/s^2.
const G: f64 = 9.80;
/// Integration step, s.
const DT: f64 = 0.01;
/// Steps between two ignition predictions (every 0.1 s).
const IGN_EVERY: u64 = 10;
/// Step limit (10000 s): the fall always ends long before.
const MAX_STEPS: u64 = 1_000_000;
/// Speed below which drag is zero, m/s.
const MIN_SPEED: f64 = 1e-3;

/// Result of a ballistic fall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallisticResult {
    /// Impact point (E, N) relative to the start, m.
    pub impact_en: [f64; 2],
    /// Time of impact (base height 0), s.
    pub t_fall: f64,
    /// First instant with nozzle height (radar mount, `cg_x` below the CG)
    /// below the radar threshold (0 if the fall starts below it), s.
    pub t_below_radar: f64,
    /// First instant, on the 0.1 s grid, at which the flight software would
    /// ignite (`h_stop <= H_IGN`); NaN if not requested or never reached.
    pub t_ign_pred: f64,
    /// Base height at `t_ign_pred`, m (NaN if none).
    pub h_ign: f64,
    /// Descent speed at `t_ign_pred`, m/s (NaN if none).
    pub v_d_ign: f64,
    /// `prop_ok` of the ignition prediction at `t_ign_pred` (`false` if none).
    pub ign_feasible: bool,
}

/// 3-DOF point-mass model in a flat ENU frame: gravity `G`, US76 atmosphere,
/// drag `|ca(M, 180 deg)| q S` along -v, no wind. Mass and propellant do not
/// change during the fall.
pub struct Ballistic {
    params: VehicleParams,
    aero: TableAero,
    radar_below_m: f64,
}

impl Ballistic {
    pub fn new(vehicle: &VehicleConfig, radar_below_m: f64) -> Result<Self, String> {
        let aero = vehicle
            .aero()
            .map_err(|e| format!("invalid aero table: {e}"))?;
        Ok(Self {
            params: vehicle_params(vehicle)?,
            aero,
            radar_below_m,
        })
    }

    /// Vehicle data as known by the flight software.
    pub fn params(&self) -> &VehicleParams {
        &self.params
    }

    /// Acceleration (ENU) with altitude `h`, velocity `v` and mass `m`.
    fn accel(&self, h: f64, v: [f64; 3], m: f64) -> [f64; 3] {
        let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let mut a = [0.0, 0.0, -G];
        if speed > MIN_SPEED {
            let atm = UsStd1976.sample(geometric_to_geopotential(h));
            if atm.density > 0.0 && atm.speed_of_sound > 0.0 {
                let ca = self.aero.coeffs(speed / atm.speed_of_sound, PI).ca.abs();
                let drag = ca * 0.5 * atm.density * speed * speed * self.params.ref_area;
                let k = drag / (m * speed);
                for i in 0..3 {
                    a[i] -= k * v[i];
                }
            }
        }
        a
    }

    /// Falls from altitude `alt_m` with ground velocity `vel_enu` and
    /// propellant `prop_kg`, engine off, until base height 0. With
    /// `find_ignition` also predicts the ignition instant of the flight
    /// software, with its own rule (see `BallisticResult::t_ign_pred`).
    pub fn fall(
        &self,
        alt_m: f64,
        vel_enu: [f64; 3],
        prop_kg: f64,
        find_ignition: bool,
    ) -> BallisticResult {
        let m = self.params.dry_mass + prop_kg;
        // Height of the CG above the foot plane of a vertical vehicle.
        let cg_x = self.params.mass_props(prop_kg).cg_x;
        let base_h = cg_x + self.params.foot_offset_m;
        // Height of the CG above the nozzle exit plane (radar mount).
        let nozzle_h = cg_x;
        let mut p = [0.0, 0.0, alt_m];
        let mut v = vel_enu;
        let mut r = BallisticResult {
            impact_en: [f64::NAN; 2],
            t_fall: f64::NAN,
            t_below_radar: if alt_m - nozzle_h < self.radar_below_m {
                0.0
            } else {
                f64::NAN
            },
            t_ign_pred: f64::NAN,
            h_ign: f64::NAN,
            v_d_ign: f64::NAN,
            ign_feasible: false,
        };
        let mut look_for_ignition = find_ignition;
        for k in 0..MAX_STEPS {
            let t = k as f64 * DT;
            if look_for_ignition && k % IGN_EVERY == 0 {
                let (h, v_d) = (p[2] - base_h, -v[2]);
                let pred = ignition_prediction(&self.params, h, v_d, m, prop_kg, 1.0);
                if pred.h_stop <= H_IGN {
                    r.t_ign_pred = t;
                    r.h_ign = h;
                    r.v_d_ign = v_d;
                    r.ign_feasible = pred.prop_ok;
                    look_for_ignition = false;
                }
            }
            // Explicit midpoint step.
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
                r.impact_en = [p[0] + f * (p_new[0] - p[0]), p[1] + f * (p_new[1] - p[1])];
                r.t_fall = t + f * DT;
                break;
            }
            p = p_new;
            v = v_new;
            if r.t_below_radar.is_nan() && p[2] - nozzle_h < self.radar_below_m {
                r.t_below_radar = (k + 1) as f64 * DT;
            }
        }
        if r.t_below_radar.is_nan() {
            // Threshold at or below the ground: it is crossed at impact.
            r.t_below_radar = r.t_fall;
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    pub(crate) fn booster() -> VehicleConfig {
        VehicleConfig::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vehicles/booster.toml"),
        )
        .unwrap()
    }

    #[test]
    fn ballistic_is_sync() {
        fn assert_sync<T: Sync>() {}
        assert_sync::<Ballistic>();
    }

    #[test]
    fn ballistic_ignition_only_on_request() {
        let b = Ballistic::new(&booster(), 4900.0).unwrap();
        let vel = [0.0, 0.0, -270.0];
        let off = b.fall(4500.0, vel, 4720.0, false);
        assert!(off.t_ign_pred.is_nan() && off.h_ign.is_nan() && off.v_d_ign.is_nan());
        assert!(!off.ign_feasible);
        let on = b.fall(4500.0, vel, 4720.0, true);
        assert!(on.t_ign_pred > 0.0 && on.t_ign_pred < on.t_fall, "{on:?}");
        assert!(on.h_ign > 0.0 && on.v_d_ign > 20.0, "{on:?}");
        assert!(on.ign_feasible);
        assert_eq!(on.impact_en, off.impact_en);
        assert_eq!(on.t_fall, off.t_fall);
        // Vertical fall: no horizontal drift; starting below the radar
        // threshold gives t_below_radar = 0.
        assert_eq!(off.impact_en, [0.0, 0.0]);
        assert_eq!(off.t_below_radar, 0.0);
    }

    #[test]
    fn radar_crossing_and_horizontal_drift() {
        let b = Ballistic::new(&booster(), 4900.0).unwrap();
        let r = b.fall(6000.0, [30.0, -40.0, -250.0], 4000.0, false);
        // ~1100 m at 250+ m/s: a little over 4 s.
        assert!(r.t_below_radar > 3.5 && r.t_below_radar < 4.5, "{r:?}");
        assert!(r.t_fall > r.t_below_radar);
        // Drag slows the horizontal motion: less than the vacuum distance,
        // along the same direction.
        let d = r.impact_en[0].hypot(r.impact_en[1]);
        assert!(d > 0.3 * 50.0 * r.t_fall && d < 50.0 * r.t_fall, "{r:?}");
        assert!((r.impact_en[1] / r.impact_en[0] + 4.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn impact_at_foot_plane_height() {
        // The fall ends when the foot plane, cg_x + foot_offset_m below the
        // CG, reaches the ground: a 10 m drop of the feet, ~1.43 s (drag at
        // ~14 m/s near sea level adds well under 1 %).
        let v = booster();
        let b = Ballistic::new(&v, 4900.0).unwrap();
        let p = b.params();
        assert_eq!(p.foot_offset_m, v.landing_gear.foot_below_nozzle_m);
        assert_eq!(p.foot_offset_m, 0.5);
        let h0 = p.mass_props(0.0).cg_x + p.foot_offset_m;
        let r = b.fall(h0 + 10.0, [0.0; 3], 0.0, false);
        let want = (2.0 * 10.0 / G).sqrt();
        assert!(
            r.t_fall > want && r.t_fall < want * 1.01,
            "{} vs {want}",
            r.t_fall
        );
    }

    #[test]
    fn radar_threshold_uses_nozzle_height() {
        // The radar sits at the nozzle exit, foot_offset_m above the foot
        // plane: starting at rest with the nozzle 0.2 m above the threshold
        // (feet already 0.3 m below it), the radar crosses it after a 0.2 m
        // drop, ~0.20 s, not at t = 0.
        let v = booster();
        let radar = 100.0;
        let b = Ballistic::new(&v, radar).unwrap();
        let cg_x = b.params().mass_props(0.0).cg_x;
        let r = b.fall(cg_x + radar + 0.2, [0.0; 3], 0.0, false);
        let want = (2.0 * 0.2 / G).sqrt();
        assert!(
            (r.t_below_radar - want).abs() < 2.0 * DT,
            "{} vs {want}",
            r.t_below_radar
        );
        // The impact still uses the foot plane.
        let foot_drop = radar + 0.2 - b.params().foot_offset_m;
        assert!(r.t_fall > (2.0 * foot_drop / G).sqrt(), "{r:?}");
        // Nozzle already below the threshold: crossed at the start.
        let r = b.fall(cg_x + radar - 0.1, [0.0; 3], 0.0, false);
        assert_eq!(r.t_below_radar, 0.0);
    }

    #[test]
    fn too_little_propellant_is_infeasible() {
        let b = Ballistic::new(&booster(), 4900.0).unwrap();
        let r = b.fall(3000.0, [0.0, 0.0, -350.0], 300.0, true);
        assert!(!r.ign_feasible, "{r:?}");
    }
}
