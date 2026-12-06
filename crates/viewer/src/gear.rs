//! Landing gear constants mirrored from the vehicle definition.
//!
//! The viewer never depends on the simulator crates, so the geometry it needs
//! is repeated here (cross-checked against `vehicles/booster.toml` by a test).

use crate::palette::{LEG_FAILED, LEG_OK, LEG_OVER, LEG_WARN};
use glam::DVec3;

/// Foot plane below the nozzle exit (`vehicles/booster.toml`
/// `[landing_gear].foot_below_nozzle_m`). From telemetry schema v5 the column
/// `base_altitude` is the altitude of the foot plane, not of the nozzle exit.
pub const FOOT_BELOW_NOZZLE_M: f64 = 0.5;
/// Number of landing legs.
pub const LEGS: usize = 4;

/// Body azimuths of the legs, degrees from body +y towards +z
/// (`[landing_gear].azimuths_deg`).
pub const LEG_AZIMUTHS_DEG: [f64; LEGS] = [45.0, 135.0, 225.0, 315.0];
/// Hinge station on the body axis, m from the nozzle exit (`hinge_x_m`).
pub const LEG_HINGE_X_M: f64 = 3.0;
/// Hinge radius (`hinge_radius_m`).
pub const LEG_HINGE_R_M: f64 = 1.83;
/// Deployed foot radius (`foot_radius_m`).
pub const FOOT_RADIUS_M: f64 = 9.0;
/// Normal load at which a leg breaks (`leg_max_load_n`).
pub const LEG_MAX_LOAD_N: f64 = 3.4e5;

/// Hinge and foot of leg `i` in body axes relative to the nozzle exit
/// centre, at gear position `pos` (clamped to [0, 1]); the foot is pulled
/// towards the hinge by `stroke` m.
///
/// Same kinematics as `sim_models::vehicle::gear::LandingGear::foot_body`: a
/// rigid rod from the hinge to the deployed foot, rotated about the hinge by
/// `pos * theta_d`.
pub fn leg_segment(i: usize, pos: f64, stroke: f64) -> (DVec3, DVec3) {
    let (s, c) = LEG_AZIMUTHS_DEG[i].to_radians().sin_cos();
    let dx = -FOOT_BELOW_NOZZLE_M - LEG_HINGE_X_M;
    let dr = FOOT_RADIUS_M - LEG_HINGE_R_M;
    let length = dx.hypot(dr);
    let theta = pos.clamp(0.0, 1.0) * dr.atan2(dx);
    let (st, ct) = theta.sin_cos();
    let hinge = DVec3::new(LEG_HINGE_X_M, LEG_HINGE_R_M * c, LEG_HINGE_R_M * s);
    let dir = DVec3::new(ct, st * c, st * s);
    (hinge, hinge + dir * (length - stroke))
}

/// Colour of a leg by its load: `LEG_FAILED` if failed, `LEG_OVER` from 90 %
/// of the failure load, `LEG_WARN` from 50 %, otherwise `LEG_OK` (also for a
/// non-finite load).
pub fn leg_color(load_n: f64, failed: bool) -> [f32; 4] {
    if failed {
        LEG_FAILED
    } else if load_n >= 0.9 * LEG_MAX_LOAD_N {
        LEG_OVER
    } else if load_n >= 0.5 * LEG_MAX_LOAD_N {
        LEG_WARN
    } else {
        LEG_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the `[landing_gear]` section of `vehicles/booster.toml`.
    fn booster_toml_gear() -> std::collections::BTreeMap<String, String> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");
        let text = std::fs::read_to_string(path).expect("booster.toml");
        let mut in_gear = false;
        let mut out = std::collections::BTreeMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                in_gear = line == "[landing_gear]";
            } else if in_gear && let Some((k, v)) = line.split_once('=') {
                out.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        out
    }

    #[test]
    fn constants_match_booster_toml() {
        let g = booster_toml_gear();
        let num = |k: &str| -> f64 { g[k].parse().unwrap_or_else(|_| panic!("{k}")) };
        let azimuths: Vec<f64> = g["azimuths_deg"]
            .trim_matches(['[', ']'])
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect();
        assert_eq!(azimuths, LEG_AZIMUTHS_DEG);
        assert_eq!(num("hinge_x_m"), LEG_HINGE_X_M);
        assert_eq!(num("hinge_radius_m"), LEG_HINGE_R_M);
        assert_eq!(num("foot_radius_m"), FOOT_RADIUS_M);
        assert_eq!(num("foot_below_nozzle_m"), FOOT_BELOW_NOZZLE_M);
        assert_eq!(num("leg_max_load_n"), LEG_MAX_LOAD_N);
    }

    #[test]
    fn deployed_leg_reaches_the_foot_plane() {
        let foot = leg_segment(0, 1.0, 0.0).1;
        let r = FOOT_RADIUS_M * 45.0_f64.to_radians().cos();
        assert!((foot - DVec3::new(-0.5, r, r)).length() < 1e-9);
    }

    #[test]
    fn stowed_leg_lies_along_the_body() {
        let foot = leg_segment(0, 0.0, 0.0).1;
        assert!((foot.x - (3.0 + 3.5_f64.hypot(7.17))).abs() < 1e-9);
        assert!((foot.y.hypot(foot.z) - 1.83).abs() < 1e-9);
    }

    #[test]
    fn stroke_shortens_the_leg() {
        let l = 3.5_f64.hypot(7.17);
        let (h, f) = leg_segment(2, 0.7, 0.1);
        assert!(((f - h).length() - (l - 0.1)).abs() < 1e-9);
    }

    #[test]
    fn leg_colour_thresholds() {
        assert_eq!(leg_color(0.0, false), LEG_OK);
        assert_eq!(leg_color(0.5 * LEG_MAX_LOAD_N, false), LEG_WARN);
        assert_eq!(leg_color(0.9 * LEG_MAX_LOAD_N, false), LEG_OVER);
        assert_eq!(leg_color(0.0, true), LEG_FAILED);
        assert_eq!(leg_color(f64::NAN, false), LEG_OK);
    }
}
