//! Grid-fin and RCS constants mirrored from the vehicle definition.
//!
//! The viewer never depends on the simulator crates, so the geometry it needs
//! is repeated here (cross-checked against `vehicles/booster.toml` by a test,
//! as `gear.rs` does for the legs).

use glam::{DQuat, DVec3};

/// Number of grid fins.
pub const FINS: usize = 4;
/// Hinge station on the body axis, m from the nozzle exit
/// (`[grid_fins].hinge_x_m`).
pub const FIN_HINGE_X_M: f64 = 38.5;
/// Radius of each fin's centre of pressure (`span_radius_m`).
pub const FIN_SPAN_RADIUS_M: f64 = 2.6;
/// Body azimuths of the fins, degrees from body +y towards +z
/// (`azimuths_deg`).
pub const FIN_AZIMUTHS_DEG: [f64; FINS] = [0.0, 90.0, 180.0, 270.0];
/// Drawn plate: span (radial when open) and chord (tangential when open).
pub const FIN_PLATE_SPAN_M: f64 = 1.5;
pub const FIN_PLATE_CHORD_M: f64 = 1.0;
/// Radius of the fin hinge line: the plate centre sits on
/// `FIN_SPAN_RADIUS_M` when the fin is open.
pub const FIN_HINGE_R_M: f64 = FIN_SPAN_RADIUS_M - FIN_PLATE_SPAN_M / 2.0;

/// Number of RCS thrusters (bit j of `rcs_cmd` = thruster j).
pub const RCS_COUNT: usize = 8;
/// RCS thrusters `(pos_m, dir)` in body axes from the nozzle exit
/// (`[[rcs.thrusters]]`); `dir` is the direction of the force on the
/// vehicle, so the gas leaves along `-dir`.
pub const RCS_THRUSTERS: [([f64; 3], [f64; 3]); RCS_COUNT] = [
    ([39.0, 1.83, 0.0], [0.0, -1.0, 0.0]),
    ([39.0, 0.0, 1.83], [0.0, 0.0, -1.0]),
    ([39.0, -1.83, 0.0], [0.0, 1.0, 0.0]),
    ([39.0, 0.0, -1.83], [0.0, 0.0, 1.0]),
    ([39.0, 1.83, 0.0], [0.0, 0.0, 1.0]),
    ([39.0, -1.83, 0.0], [0.0, 0.0, -1.0]),
    ([39.0, 1.83, 0.0], [0.0, 0.0, -1.0]),
    ([39.0, -1.83, 0.0], [0.0, 0.0, 1.0]),
];
/// Length of a drawn RCS puff.
pub const RCS_PUFF_LENGTH_M: f64 = 3.0;

/// Axes of fin `i` in body axes, relative to the nozzle exit centre:
/// `(hinge, span, chord)`. `span` runs from the hinge along the plate (radial
/// when open), `chord` across it.
///
/// At `deploy = 0` the plate is folded along the body towards the tail
/// (`span = -x`); at 1 it is open (`span` radial). The deflection `act_rad`
/// turns the plate about its span axis; it is scaled by the deploy position,
/// since the fin actuator keeps moving while the fins are stowed and those
/// angles are not physical. Inputs are clamped (`deploy` to [0, 1]) and a
/// non-finite deflection is drawn as 0.
pub fn fin_axes(i: usize, deploy: f64, act_rad: f64) -> (DVec3, DVec3, DVec3) {
    let (s, c) = FIN_AZIMUTHS_DEG[i].to_radians().sin_cos();
    let radial = DVec3::new(0.0, c, s);
    let tangent = DVec3::new(0.0, -s, c);
    let deploy = if deploy.is_finite() {
        deploy.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fold = (1.0 - deploy) * std::f64::consts::FRAC_PI_2;
    let span = fold.cos() * radial - fold.sin() * DVec3::X;
    let act = if act_rad.is_finite() { act_rad } else { 0.0 };
    let chord = DQuat::from_axis_angle(span, deploy * act) * tangent;
    let hinge = DVec3::new(FIN_HINGE_X_M, 0.0, 0.0) + FIN_HINGE_R_M * radial;
    (hinge, span, chord)
}

/// Bits of `rcs_cmd` that name a thruster, in order.
pub fn rcs_firing(rcs_cmd: u32) -> impl Iterator<Item = usize> {
    (0..RCS_COUNT).filter(move |j| rcs_cmd & (1 << j) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `key = value` lines of `section` in `vehicles/booster.toml` (array
    /// tables give one map per entry).
    fn booster_toml_sections(section: &str) -> Vec<std::collections::BTreeMap<String, String>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");
        let text = std::fs::read_to_string(path).expect("booster.toml");
        let mut out: Vec<std::collections::BTreeMap<String, String>> = Vec::new();
        let mut inside = false;
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                inside = line == section;
                if inside {
                    out.push(Default::default());
                }
            } else if inside && let Some((k, v)) = line.split_once('=') {
                out.last_mut()
                    .expect("section")
                    .insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        out
    }

    fn array(v: &str) -> Vec<f64> {
        v.trim_matches(['[', ']'])
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect()
    }

    #[test]
    fn viewer_fin_and_rcs_constants_match_vehicle_toml() {
        let fins = booster_toml_sections("[grid_fins]");
        assert_eq!(fins.len(), 1);
        let g = &fins[0];
        assert_eq!(g["hinge_x_m"].parse::<f64>().unwrap(), FIN_HINGE_X_M);
        assert_eq!(
            g["span_radius_m"].parse::<f64>().unwrap(),
            FIN_SPAN_RADIUS_M
        );
        assert_eq!(array(&g["azimuths_deg"]), FIN_AZIMUTHS_DEG);

        let thrusters = booster_toml_sections("[[rcs.thrusters]]");
        assert_eq!(thrusters.len(), RCS_COUNT);
        for (j, (t, (pos, dir))) in thrusters.iter().zip(RCS_THRUSTERS).enumerate() {
            assert_eq!(array(&t["pos_m"]), pos, "thruster {j} pos");
            assert_eq!(array(&t["dir"]), dir, "thruster {j} dir");
        }
    }

    #[test]
    fn open_fin_is_radial_and_centred_on_span_radius() {
        for i in 0..FINS {
            let (hinge, span, chord) = fin_axes(i, 1.0, 0.0);
            let centre = hinge + span * FIN_PLATE_SPAN_M / 2.0;
            assert!((centre.y.hypot(centre.z) - FIN_SPAN_RADIUS_M).abs() < 1e-12);
            assert!((centre.x - FIN_HINGE_X_M).abs() < 1e-12);
            assert!(span.x.abs() < 1e-12 && chord.x.abs() < 1e-12);
            assert!(span.dot(chord).abs() < 1e-12);
        }
    }

    #[test]
    fn stowed_fin_lies_along_the_body() {
        let (hinge, span, _) = fin_axes(1, 0.0, 0.3);
        assert!((span - DVec3::NEG_X).length() < 1e-12);
        let tip = hinge + span * FIN_PLATE_SPAN_M;
        assert!((tip.y.hypot(tip.z) - FIN_HINGE_R_M).abs() < 1e-12);
        // Stowed deflections are not drawn.
        assert_eq!(fin_axes(1, 0.0, 0.3), fin_axes(1, 0.0, 0.0));
    }

    #[test]
    fn deflection_turns_the_chord_about_the_span() {
        let (_, span, chord) = fin_axes(0, 1.0, 0.2);
        let (_, _, chord0) = fin_axes(0, 1.0, 0.0);
        assert!((chord.angle_between(chord0) - 0.2).abs() < 1e-12);
        assert!(span.dot(chord).abs() < 1e-12);
        assert_eq!(fin_axes(0, 1.0, f64::NAN), fin_axes(0, 1.0, 0.0));
    }

    #[test]
    fn rcs_bits() {
        assert_eq!(rcs_firing(0).count(), 0);
        assert_eq!(rcs_firing(0b1010_0001).collect::<Vec<_>>(), [0, 5, 7]);
        assert_eq!(rcs_firing(0x100).count(), 0);
    }
}
