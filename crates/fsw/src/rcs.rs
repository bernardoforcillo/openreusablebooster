//! RTLS RCS attitude law: phase-plane control and a pair-based thruster map.
//!
//! The thruster map is built on board from the RCS layout: every single
//! thruster and every pair is a candidate set, and each (axis, sign) gets the
//! smallest set whose torque is pure on that axis. With the booster layout
//! the canted pitch thrusters 4-7 are never used alone for roll (each makes
//! 17 times more pitch than roll torque); only the pairs `{4, 5}` and
//! `{6, 7}` are pure roll.
//!
//! The law is a per-axis phase plane: the rate command follows the braking
//! curve `sqrt(alpha |e|)` up to a rate limit, and an axis fires on its rate
//! error with hysteresis (`EPS_ON`, `EPS_OFF`) and minimum on and off times
//! (`MIN_ON_CYCLES`, `MIN_OFF_CYCLES`).

use crate::config::RcsParams;
use crate::math::{Quat, Vec3};
use crate::rtls_consts::{EPS_OFF, EPS_ON, MIN_OFF_CYCLES, MIN_ON_CYCLES};

/// Width of the valve mask (one bit per thruster).
const MAX_THRUSTERS: usize = msgs::MAX_RCS_THRUSTERS;

/// A set is pure on an axis when each other torque component is at most this
/// share of the axis component.
const PURITY: f64 = 0.1;

/// Masks for (axis, sign): `pos[k]` makes a positive torque about body axis
/// `k` (x, y, z), `neg[k]` a negative one; 0 means no pure set (the axis
/// cannot be fired in that sign).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisMap {
    pub pos: [u8; 3],
    pub neg: [u8; 3],
}

/// Number of valid thrusters of `p` (at most the mask width).
fn thruster_count(p: &RcsParams) -> usize {
    p.count.min(MAX_THRUSTERS)
}

/// Summed torque about the CG (on the body axis at `cg_x`) of the thrusters
/// open in `mask`, body axes, N m: the FSW mirror of `RcsModel::loads`
/// (same operations, same order). Bits beyond the thruster count are
/// ignored.
pub fn mask_torque(p: &RcsParams, mask: u8, cg_x: f64) -> Vec3 {
    let cg = Vec3::new(cg_x, 0.0, 0.0);
    let mut torque = Vec3::ZERO;
    for (j, t) in p.thrusters.iter().take(thruster_count(p)).enumerate() {
        if mask & (1u8 << j) != 0 {
            let f = Vec3::from_array(t.dir_b).scale(t.thrust_n);
            torque = torque + (Vec3::from_array(t.pos_b) - cg).cross(f);
        }
    }
    torque
}

/// Whether `tau` is pure on `axis`: a non-zero, finite axis component and
/// every other component at most `PURITY` of it.
fn pure_on(tau: [f64; 3], axis: usize) -> bool {
    let a = tau[axis].abs();
    if !(a > 0.0 && a.is_finite()) {
        return false;
    }
    (0..3).all(|k| k == axis || tau[k].abs() <= PURITY * a)
}

/// Thruster map of the RCS `p` with the CG at `cg_x`.
///
/// The candidates are every single thruster and every pair of valid
/// thrusters (at most 8 + 28 sets). The torque of a set is the sum of its
/// thrusters' torques ([`mask_torque`]). For each (axis, sign) the pure set
/// with the fewest thrusters wins, ties going to the lowest mask value; an
/// (axis, sign) with no pure set gets mask 0.
pub fn axis_map(p: &RcsParams, cg_x: f64) -> AxisMap {
    let n = thruster_count(p);
    let mut map = AxisMap {
        pos: [0; 3],
        neg: [0; 3],
    };
    // Candidates by increasing size, then increasing mask: the first pure
    // set found for an entry is the winner.
    let mut consider = |mask: u8| {
        let tau = mask_torque(p, mask, cg_x).to_array();
        for axis in 0..3 {
            if !pure_on(tau, axis) {
                continue;
            }
            let slot = if tau[axis] > 0.0 {
                &mut map.pos[axis]
            } else {
                &mut map.neg[axis]
            };
            if *slot == 0 {
                *slot = mask;
            }
        }
    };
    for i in 0..n {
        consider(1u8 << i);
    }
    // Pairs by increasing mask value: the higher bit varies slowest.
    for hi in 1..n {
        for lo in 0..hi {
            consider((1u8 << hi) | (1u8 << lo));
        }
    }
    map
}

/// Rotation vector, in body axes, that turns the current body x axis onto
/// `x_cmd_enu` (any length; `q_nb` rotates body vectors into ENU). Its roll
/// (x) component is 0 and its magnitude is the angle between the two, in
/// `[0, pi]`. Antiparallel directions give a rotation of pi about body z. A
/// null or non-finite command, or a non-finite attitude, gives NaN
/// components (which the RCS law turns into no firing).
pub fn pointing_error_b(q_nb: Quat, x_cmd_enu: Vec3) -> Vec3 {
    let c = q_nb.conj().rotate(x_cmd_enu);
    let n = c.norm();
    if !(n > 0.0 && n.is_finite()) {
        return Vec3::new(f64::NAN, f64::NAN, f64::NAN);
    }
    let c = c.scale(1.0 / n);
    // x_b x c = (0, -c.z, c.y): its norm is sin(angle), and x_b . c = c.x
    // is cos(angle).
    let axis = Vec3::new(0.0, -c.z, c.y);
    let s = axis.norm();
    let angle = libm::atan2(s, c.x);
    if s > 0.0 {
        axis.scale(angle / s)
    } else if c.x < 0.0 {
        Vec3::new(0.0, 0.0, angle)
    } else {
        Vec3::ZERO
    }
}

/// Limits of the phase-plane law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RcsLimits {
    /// Rate limit of the rate command, rad/s.
    pub omega_max: f64,
    /// Attitude deadband of each axis, rad.
    pub deadband_rad: f64,
    /// Angular acceleration of one firing about each body axis, rad/s^2.
    pub alpha_b: Vec3,
}

/// Firing state of one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AxisState {
    /// -1 firing negative, 0 off, +1 firing positive.
    firing: i8,
    /// Cycles already spent in the current state (saturating).
    cycles: u32,
}

impl AxisState {
    /// Off, and free to fire at once.
    const IDLE: AxisState = AxisState {
        firing: 0,
        cycles: MIN_OFF_CYCLES,
    };

    /// Off from this cycle on (a new off gap starts).
    const STOPPED: AxisState = AxisState {
        firing: 0,
        cycles: 1,
    };

    /// Advances one cycle with the rate error `eps` (finite) and returns the
    /// firing direction of this cycle.
    fn step(&mut self, eps: f64) -> i8 {
        let s = self.firing;
        if s != 0 {
            // Stop once the error on the fired side is below EPS_OFF (inside
            // the band, or past it), after the minimum on time.
            if self.cycles >= MIN_ON_CYCLES && f64::from(s) * eps < EPS_OFF {
                *self = AxisState::STOPPED;
            } else {
                self.cycles = self.cycles.saturating_add(1);
            }
        } else if self.cycles >= MIN_OFF_CYCLES && eps.abs() > EPS_ON {
            *self = AxisState {
                firing: if eps > 0.0 { 1 } else { -1 },
                cycles: 1,
            };
        } else {
            self.cycles = self.cycles.saturating_add(1);
        }
        self.firing
    }
}

/// Phase-plane RCS controller: per-axis firing state and cycle counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcsController {
    axes: [AxisState; 3],
}

impl Default for RcsController {
    fn default() -> Self {
        Self::new()
    }
}

impl RcsController {
    /// Every axis off and free to fire.
    pub const fn new() -> Self {
        RcsController {
            axes: [AxisState::IDLE; 3],
        }
    }

    /// Valve mask of one FSW cycle.
    ///
    /// Per axis `k`: if `|e_k| > deadband`, `w_cmd = sign(e_k)
    /// min(sqrt(alpha_k |e_k|), omega_max)`, else 0; `eps = w_cmd - omega_k`.
    /// An idle axis starts firing in the sign of `eps` when `|eps| > EPS_ON`
    /// and it has been off for at least `MIN_OFF_CYCLES`; a firing axis
    /// stops when `sign * eps < EPS_OFF` (the error is inside `EPS_OFF` or
    /// has crossed it) and it has fired for at least `MIN_ON_CYCLES`. A
    /// reversal always passes through an off gap. The mask ORs the
    /// [`AxisMap`] entry of each firing axis. Any non-finite input fires
    /// nothing and stops every axis.
    pub fn command(&mut self, e_b: Vec3, omega_b: Vec3, lim: &RcsLimits, map: &AxisMap) -> u8 {
        let inputs = [
            e_b.x,
            e_b.y,
            e_b.z,
            omega_b.x,
            omega_b.y,
            omega_b.z,
            lim.omega_max,
            lim.deadband_rad,
            lim.alpha_b.x,
            lim.alpha_b.y,
            lim.alpha_b.z,
        ];
        if !inputs.iter().all(|v| v.is_finite()) {
            self.axes = [AxisState::STOPPED; 3];
            return 0;
        }
        let (e, w, alpha) = (e_b.to_array(), omega_b.to_array(), lim.alpha_b.to_array());
        let omega_max = lim.omega_max.max(0.0);
        let mut mask = 0u8;
        for (k, axis) in self.axes.iter_mut().enumerate() {
            let mag = e[k].abs();
            let w_cmd = if mag > lim.deadband_rad {
                let curve = libm::sqrt(alpha[k].max(0.0) * mag).min(omega_max);
                if e[k] > 0.0 { curve } else { -curve }
            } else {
                0.0
            };
            match axis.step(w_cmd - w[k]) {
                1 => mask |= map.pos[k],
                -1 => mask |= map.neg[k],
                _ => {}
            }
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster_rcs;
    use crate::rtls_consts::{
        EPS_ON, FLIP_OMEGA_MAX, HOLD_DEADBAND_RAD, HOLD_OMEGA_MAX, MIN_OFF_CYCLES, MIN_ON_CYCLES,
    };
    use core::f64::consts::{FRAC_PI_2, PI};

    const DEG: f64 = PI / 180.0;
    const DT: f64 = 0.01;
    /// `+x, -x, +y, -y, +z, -z` of the booster layout.
    const BOOSTER_MASKS: [u8; 6] = [0x30, 0xC0, 0x02, 0x08, 0x04, 0x01];

    fn entries(m: &AxisMap) -> [u8; 6] {
        [m.pos[0], m.neg[0], m.pos[1], m.neg[1], m.pos[2], m.neg[2]]
    }

    #[test]
    fn axis_map_from_layout() {
        let p = booster_rcs();
        for cg in [7.9, 14.5] {
            assert_eq!(entries(&axis_map(&p, cg)), BOOSTER_MASKS, "cg {cg}");
        }
    }

    #[test]
    fn axis_map_entries_are_single_axis() {
        let p = booster_rcs();
        for cg in [7.9, 14.5] {
            let m = axis_map(&p, cg);
            for (i, mask) in entries(&m).into_iter().enumerate() {
                let (axis, sign) = (i / 2, if i % 2 == 0 { 1.0 } else { -1.0 });
                let t = mask_torque(&p, mask, cg).to_array();
                assert!(sign * t[axis] > 0.0, "entry {i}: {t:?}");
                for k in 0..3 {
                    if k != axis {
                        assert!(t[k].abs() <= 1e-9 * t[axis].abs(), "entry {i}: {t:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn single_canted_thruster_is_not_roll() {
        let p = booster_rcs();
        let t = mask_torque(&p, 0x10, 7.9);
        let want = Vec3::new(1830.0, -31_100.0, 0.0);
        assert!((t - want).norm() <= 1e-9 * want.norm(), "{t:?}");
        let m = axis_map(&p, 7.9);
        assert!(!entries(&m).contains(&0x10), "{m:?}");
        // The pure roll pair of the plan table.
        let roll = mask_torque(&p, 0x30, 7.9);
        assert!((roll - Vec3::new(3660.0, 0.0, 0.0)).norm() <= 1e-9 * 3660.0);
    }

    #[test]
    fn axis_map_ignores_slots_beyond_count_and_reports_missing_axes() {
        let mut p = booster_rcs();
        p.count = 4; // the 2 kN pitch and yaw thrusters only: no roll
        let m = axis_map(&p, 7.9);
        assert_eq!(entries(&m), [0, 0, 0x02, 0x08, 0x04, 0x01]);
        assert_eq!(mask_torque(&p, 0xF0, 7.9), Vec3::ZERO);
    }

    #[test]
    fn pointing_error_is_a_body_rotation_vector() {
        let q = Quat::from_rotvec(Vec3::new(0.3, -0.7, 1.1));
        // Body y in ENU: 90 deg from body x about body z.
        let x_cmd = q.rotate(Vec3::new(0.0, 1.0, 0.0)).scale(7.0);
        let e = pointing_error_b(q, x_cmd);
        assert!((e - Vec3::new(0.0, 0.0, FRAC_PI_2)).norm() < 1e-12, "{e:?}");
        // A general direction: rotating body x by e lands on the command.
        let c_b = Vec3::new(0.2, -0.5, 0.8).normalized();
        let e = pointing_error_b(q, q.rotate(c_b));
        assert_eq!(e.x, 0.0);
        let got = Quat::from_rotvec(e).rotate(Vec3::new(1.0, 0.0, 0.0));
        assert!((got - c_b).norm() < 1e-12, "{got:?}");
        // Antiparallel: magnitude pi about a finite axis.
        for q in [Quat::IDENTITY, q] {
            let e = pointing_error_b(q, q.rotate(Vec3::new(-1.0, 0.0, 0.0)));
            assert!(
                e.x.is_finite() && e.y.is_finite() && e.z.is_finite(),
                "{e:?}"
            );
            assert!((e.norm() - PI).abs() < 1e-12, "{e:?}");
            assert!(e.x.abs() < 1e-12, "{e:?}");
        }
        // Aligned: zero.
        assert_eq!(
            pointing_error_b(Quat::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
            Vec3::ZERO
        );
    }

    /// Direction fired on `axis` by `mask`, checking that the mask is exactly
    /// one map entry of that axis (or nothing).
    fn fired(mask: u8, map: &AxisMap, axis: usize) -> i8 {
        if mask == 0 {
            0
        } else if mask == map.pos[axis] {
            1
        } else if mask == map.neg[axis] {
            -1
        } else {
            panic!("mask {mask:#04x} is not an entry of axis {axis}");
        }
    }

    /// Pitch-axis double integrator at 100 Hz: the controller output drives
    /// `omega' = u alpha` (exact for a constant acceleration over a cycle).
    struct Axis {
        e: f64,
        w: f64,
        alpha: f64,
    }

    impl Axis {
        fn advance(&mut self, u: i8) {
            let w1 = self.w + f64::from(u) * self.alpha * DT;
            self.e -= 0.5 * (self.w + w1) * DT;
            self.w = w1;
        }
    }

    /// Checks the on-pulse and off-gap lengths of one output stream.
    struct Pulses {
        prev: i8,
        run: u32,
        pulses: u32,
    }

    impl Pulses {
        fn new() -> Self {
            Pulses {
                prev: 0,
                run: 0,
                pulses: 0,
            }
        }

        fn push(&mut self, u: i8) {
            if u != self.prev {
                // No direct reversal: a firing always ends in an off gap.
                assert!(u == 0 || self.prev == 0, "reversal without a gap");
                if self.prev != 0 {
                    assert!(self.run >= MIN_ON_CYCLES, "on pulse of {}", self.run);
                } else if self.pulses > 0 {
                    assert!(self.run >= MIN_OFF_CYCLES, "off gap of {}", self.run);
                }
                if u != 0 {
                    self.pulses += 1;
                }
                self.prev = u;
                self.run = 0;
            }
            self.run += 1;
        }
    }

    #[test]
    fn rcs_slew_131deg_converges_without_overshoot() {
        let map = axis_map(&booster_rcs(), 7.9);
        let alpha = 0.0130;
        let lim = RcsLimits {
            omega_max: FLIP_OMEGA_MAX,
            deadband_rad: HOLD_DEADBAND_RAD,
            alpha_b: Vec3::new(alpha, alpha, alpha),
        };
        let mut c = RcsController::new();
        let mut ax = Axis {
            e: 131.0 * DEG,
            w: 0.0,
            alpha,
        };
        let mut pulses = Pulses::new();
        let (mut overshoot, mut settled_at, mut w_peak) = (0.0f64, None, 0.0f64);
        for n in 1..=6000u32 {
            let mask = c.command(
                Vec3::new(0.0, ax.e, 0.0),
                Vec3::new(0.0, ax.w, 0.0),
                &lim,
                &map,
            );
            let u = fired(mask, &map, 1);
            pulses.push(u);
            ax.advance(u);
            overshoot = overshoot.max(-ax.e);
            w_peak = w_peak.max(ax.w.abs());
            let t = f64::from(n) * DT;
            if settled_at.is_none() && ax.e.abs() < DEG && ax.w.abs() < 0.1 * DEG {
                settled_at = Some(t);
            }
        }
        let t = settled_at.expect("never settled");
        assert!(t <= 40.0, "settled at {t} s");
        assert!(overshoot < 2.0 * DEG, "overshoot {} deg", overshoot / DEG);
        // The rate limit holds, with one firing threshold and one cycle of
        // acceleration of slack.
        assert!(w_peak <= FLIP_OMEGA_MAX + EPS_ON + alpha * DT, "{w_peak}");
        assert!(pulses.pulses >= 2, "{}", pulses.pulses);
    }

    #[test]
    fn rcs_hold_limit_cycle_is_slow() {
        let map = axis_map(&booster_rcs(), 7.9);
        let alpha = 0.0130;
        let lim = RcsLimits {
            omega_max: HOLD_OMEGA_MAX,
            deadband_rad: HOLD_DEADBAND_RAD,
            alpha_b: Vec3::new(alpha, alpha, alpha),
        };
        let mut c = RcsController::new();
        let mut ax = Axis {
            e: 0.5 * DEG,
            w: 2e-4,
            alpha,
        };
        let mut pulses = Pulses::new();
        let mut e_max = 0.0f64;
        for _ in 0..30_000 {
            let mask = c.command(
                Vec3::new(0.0, ax.e, 0.0),
                Vec3::new(0.0, ax.w, 0.0),
                &lim,
                &map,
            );
            let u = fired(mask, &map, 1);
            pulses.push(u);
            ax.advance(u);
            e_max = e_max.max(ax.e.abs());
        }
        assert!(pulses.pulses <= 5, "{} firings", pulses.pulses);
        assert!(e_max < 1.5 * DEG, "{} deg", e_max / DEG);
    }

    #[test]
    fn rcs_nan_inputs_fire_nothing() {
        let map = axis_map(&booster_rcs(), 7.9);
        let lim = RcsLimits {
            omega_max: FLIP_OMEGA_MAX,
            deadband_rad: HOLD_DEADBAND_RAD,
            alpha_b: Vec3::new(0.013, 0.013, 0.013),
        };
        let big = Vec3::new(0.5, -0.5, 0.5);
        // The same large error fires with finite inputs ...
        assert_ne!(RcsController::new().command(big, Vec3::ZERO, &lim, &map), 0);
        let nan = f64::NAN;
        let cases = [
            (Vec3::new(nan, -0.5, 0.5), Vec3::ZERO, lim),
            (big, Vec3::new(0.0, nan, 0.0), lim),
            (big, Vec3::new(0.0, 0.0, f64::INFINITY), lim),
            (
                big,
                Vec3::ZERO,
                RcsLimits {
                    omega_max: nan,
                    ..lim
                },
            ),
            (
                big,
                Vec3::ZERO,
                RcsLimits {
                    deadband_rad: nan,
                    ..lim
                },
            ),
            (
                big,
                Vec3::ZERO,
                RcsLimits {
                    alpha_b: Vec3::new(0.013, nan, 0.013),
                    ..lim
                },
            ),
        ];
        for (i, (e, w, l)) in cases.into_iter().enumerate() {
            assert_eq!(RcsController::new().command(e, w, &l, &map), 0, "case {i}");
        }
        // ... and a NaN in the middle of a firing closes every valve at once.
        let mut c = RcsController::new();
        assert_ne!(c.command(big, Vec3::ZERO, &lim, &map), 0);
        assert_eq!(
            c.command(Vec3::new(nan, 0.0, 0.0), Vec3::ZERO, &lim, &map),
            0
        );
        // A NaN attitude or a null command gives a NaN pointing error, which
        // fires nothing.
        let q_nan = Quat::from_array([nan, 0.0, 0.0, 0.0]);
        let e = pointing_error_b(q_nan, Vec3::new(0.0, 0.0, 1.0));
        assert!(e.x.is_nan() && e.y.is_nan() && e.z.is_nan(), "{e:?}");
        let e = pointing_error_b(Quat::IDENTITY, Vec3::ZERO);
        assert!(e.x.is_nan(), "{e:?}");
        assert_eq!(c.command(e, Vec3::ZERO, &lim, &map), 0);
    }
}
