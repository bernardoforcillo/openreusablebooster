//! Sampling a `Flight` at any instant of the timeline.

use crate::fins::FINS;
use crate::flight::Flight;
use crate::gear::LEGS;
use glam::{DQuat, DVec3};

/// Flight state at an instant: continuous quantities interpolated, discrete ones
/// held from the previous row (zero-order hold).
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub t: f64,
    /// Index of the row preceding (or equal to) the instant.
    pub index: usize,
    pub pos: DVec3,
    pub vel: DVec3,
    pub att: DQuat,
    pub throttle: f64,
    pub thrust: f64,
    /// Plume level in [0, 1].
    pub plume: f64,
    pub altitude: f64,
    pub mach: f64,
    pub prop_mass: f64,
    /// `[pitch, yaw]`: `gimbal_act` if present, otherwise the command.
    pub gimbal: [f64; 2],
    pub engine_on: bool,
    pub mode: u32,
    pub fault_code: u32,
    pub fault_active: Option<u32>,
    pub est_pos: Option<DVec3>,
    /// Distance from the CG to the nozzle exit plane along the body axis, m
    /// (`Flight::cg_to_base`, interpolated).
    pub cg_to_base: f64,
    /// Gear position in [0, 1], interpolated; 1.0 (deployed) when absent.
    pub gear_pos: f64,
    /// Leg normal loads, N, interpolated; 0 when absent.
    pub leg_load: [f64; LEGS],
    /// Leg strokes, m, interpolated; 0 when absent.
    pub leg_stroke: [f64; LEGS],
    /// Leg failed flags, held; false when absent.
    pub leg_failed: [bool; LEGS],
    /// End reason code (`Flight::end_reason`).
    pub end_reason: Option<u32>,
    /// Grid-fin deploy position in [0, 1], interpolated; `None` without
    /// grid-fin columns (no fins drawn).
    pub fins_deploy: Option<f64>,
    /// Grid-fin deflections, rad, interpolated; 0 when absent.
    pub fin_act: [f64; FINS],
    /// RCS valve mask, held; 0 when absent.
    pub rcs_cmd: u32,
}

/// Plume level (Decision 5): 0 without thrust; otherwise the
/// engine response if known, or the command with the engine on.
pub fn plume_level(thrust: f64, engine_on: bool, throttle: f64, throttle_act: Option<f64>) -> f64 {
    if !thrust.is_finite() || thrust <= 0.0 {
        return 0.0;
    }
    let level = match throttle_act {
        Some(a) => a,
        None if engine_on => throttle,
        None => 0.0,
    };
    if level.is_nan() {
        0.0
    } else {
        level.clamp(0.0, 1.0)
    }
}

fn lerp(a: f64, b: f64, w: f64) -> f64 {
    a + (b - a) * w
}

fn lerp_legs(a: [f64; LEGS], b: [f64; LEGS], w: f64) -> [f64; LEGS] {
    std::array::from_fn(|k| lerp(a[k], b[k], w))
}

fn lerp2(a: [f64; 2], b: [f64; 2], w: f64) -> [f64; 2] {
    [lerp(a[0], b[0], w), lerp(a[1], b[1], w)]
}

impl Flight {
    /// Last `i` with `t[i] <= t`, clamped to `[0, len - 1]`.
    pub fn index_at(&self, t: f64) -> usize {
        let n = self.t.partition_point(|&x| x <= t);
        n.saturating_sub(1).min(self.t.len() - 1)
    }

    /// State interpolated at instant `t` (clamped to `t_range()`).
    pub fn sample(&self, t: f64) -> Sample {
        let (t0, t1) = self.t_range();
        let t = if t.is_nan() { t0 } else { t.clamp(t0, t1) };
        let i = self.index_at(t);
        let (j, w) = if i + 1 < self.len() {
            let dt = self.t[i + 1] - self.t[i];
            (i + 1, if dt > 0.0 { (t - self.t[i]) / dt } else { 0.0 })
        } else {
            (i, 0.0)
        };
        let throttle = lerp(self.throttle[i], self.throttle[j], w);
        let throttle_act = self.throttle_act.as_ref().map(|v| lerp(v[i], v[j], w));
        let thrust = lerp(self.thrust[i], self.thrust[j], w);
        let gimbal = match &self.gimbal_act {
            Some(g) => lerp2(g[i], g[j], w),
            None => lerp2(self.gimbal[i], self.gimbal[j], w),
        };
        Sample {
            t,
            index: i,
            pos: self.pos[i].lerp(self.pos[j], w),
            vel: self.vel[i].lerp(self.vel[j], w),
            att: self.att[i].slerp(self.att[j], w),
            throttle,
            thrust,
            plume: plume_level(thrust, self.engine_on[i], throttle, throttle_act),
            altitude: lerp(self.altitude[i], self.altitude[j], w),
            mach: lerp(self.mach[i], self.mach[j], w),
            prop_mass: lerp(self.prop_mass[i], self.prop_mass[j], w),
            gimbal,
            engine_on: self.engine_on[i],
            mode: self.mode[i],
            fault_code: self.fault_code[i],
            fault_active: self.fault_active.as_ref().map(|v| v[i]),
            est_pos: self.est_pos.as_ref().and_then(|v| v[i]),
            cg_to_base: lerp(self.cg_to_base[i], self.cg_to_base[j], w),
            gear_pos: self.gear_pos.as_ref().map_or(1.0, |v| lerp(v[i], v[j], w)),
            leg_load: self
                .leg_load
                .as_ref()
                .map_or([0.0; LEGS], |v| lerp_legs(v[i], v[j], w)),
            leg_stroke: self
                .leg_stroke
                .as_ref()
                .map_or([0.0; LEGS], |v| lerp_legs(v[i], v[j], w)),
            leg_failed: self.leg_failed.as_ref().map_or([false; LEGS], |v| v[i]),
            end_reason: self.end_reason,
            fins_deploy: self.fins_deploy.as_ref().map(|v| lerp(v[i], v[j], w)),
            fin_act: self
                .fin_act
                .as_ref()
                .map_or([0.0; FINS], |v| lerp_legs(v[i], v[j], w)),
            rcs_cmd: self.rcs_cmd.as_ref().map_or(0, |v| v[i]),
        }
    }

    /// AABB of the finite positions and of the estimates present.
    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        let est = self.est_pos.iter().flatten().flatten().copied();
        self.pos
            .iter()
            .copied()
            .chain(est)
            .filter(|p| p.is_finite())
            .fold(None, |acc, p| match acc {
                None => Some((p, p)),
                Some((lo, hi)) => Some((lo.min(p), hi.max(p))),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{Col, SynthFlight};
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn index_at_clamps_and_finds_row() {
        let f = SynthFlight::descent(101).flight();
        assert_eq!(f.index_at(-1.0), 0);
        assert_eq!(f.index_at(0.0), 0);
        assert_eq!(f.index_at(0.05), 0);
        assert_eq!(f.index_at(0.1), 1);
        assert_eq!(f.index_at(99.0), 100);
    }

    #[test]
    fn sample_interpolates_position_linearly() {
        let f = SynthFlight::descent(101).flight();
        assert!((f.sample(0.05).pos.z - 997.5).abs() < 1e-9);
        assert_eq!(f.sample(20.0).pos, f.pos[100]);
        assert_eq!(f.sample(-3.0).t, 0.0);
    }

    #[test]
    fn sample_holds_discrete_fields() {
        let mut s = SynthFlight::descent(101);
        let mode: Vec<u32> = (0..101).map(|i| if i < 50 { 2 } else { 4 }).collect();
        s.set("mode", Col::U32(mode));
        let f = s.flight();
        assert_eq!(f.sample(4.99).mode, 2);
        assert_eq!(f.sample(5.0).mode, 4);
        assert_eq!(f.sample(5.05).mode, 4);
    }

    #[test]
    fn attitude_slerp_midpoint() {
        let c = FRAC_PI_4.cos();
        let sn = FRAC_PI_4.sin();
        let mut s = SynthFlight::descent(3);
        s.set("q_w", Col::F64(vec![1.0, c, c]))
            .set("q_x", Col::F64(vec![0.0; 3]))
            .set("q_y", Col::F64(vec![0.0; 3]))
            .set("q_z", Col::F64(vec![0.0, sn, sn]));
        let f = s.flight();
        let a = f.sample(0.05).att;
        let b = DQuat::from_rotation_z(FRAC_PI_4);
        assert!(1.0 - a.dot(b).abs() < 1e-15);

        let mut s = SynthFlight::descent(3);
        s.set("q_w", Col::F64(vec![1.0, -1.0, -1.0]))
            .set("q_x", Col::F64(vec![0.0; 3]))
            .set("q_y", Col::F64(vec![0.0; 3]))
            .set("q_z", Col::F64(vec![0.0; 3]));
        let a = s.flight().sample(0.05).att;
        assert!(1.0 - a.dot(DQuat::IDENTITY).abs() < 1e-15);
    }

    #[test]
    fn duplicate_timestamps_do_not_produce_nan() {
        let mut s = SynthFlight::descent(5);
        s.set("t", Col::F64(vec![0.0, 0.0, 0.1, 0.2, 0.3]));
        let f = s.flight();
        let a = f.sample(0.0);
        assert!(a.pos.is_finite() && a.att.is_finite());
        let b = f.sample(0.3);
        assert!(b.pos.is_finite() && b.att.is_finite());
    }

    #[test]
    fn single_row_flight() {
        let f = SynthFlight::descent(1).flight();
        assert_eq!(f.t_range(), (0.0, 0.0));
        assert_eq!(f.sample(5.0).pos, f.pos[0]);
    }

    #[test]
    fn plume_level_table() {
        assert_eq!(plume_level(6e5, true, 0.7, None), 0.7);
        assert_eq!(plume_level(6e5, false, 0.7, None), 0.0);
        assert_eq!(plume_level(0.0, true, 1.0, None), 0.0);
        assert_eq!(plume_level(6e5, true, 0.7, Some(0.5)), 0.5);
        assert_eq!(plume_level(f64::NAN, true, 0.7, None), 0.0);
        assert_eq!(plume_level(6e5, true, 1.7, None), 1.0);
        assert_eq!(plume_level(6e5, true, f64::NAN, None), 0.0);
    }

    #[test]
    fn bounds_ignore_non_finite() {
        let mut s = SynthFlight::descent(101);
        s.remove("est_valid")
            .remove("est_pos_e")
            .remove("est_pos_n")
            .remove("est_pos_u");
        let mut f = s.flight();
        f.pos[3].z = f64::NAN;
        assert_eq!(
            f.bounds(),
            Some((DVec3::new(0.0, 0.0, 500.0), DVec3::new(0.0, 0.0, 1000.0)))
        );
        let mut f = SynthFlight::descent(101).flight();
        f.pos[3].z = f64::NAN;
        assert_eq!(f.bounds().unwrap().1.x, 3.0);
        let mut f = s.flight();
        for p in &mut f.pos {
            p.z = f64::NAN;
        }
        assert_eq!(f.bounds(), None);
    }

    #[test]
    fn cg_to_base_is_interpolated() {
        let mut s = SynthFlight::descent(2);
        s.set("base_altitude", Col::F64(vec![1000.0 - 14.0, 995.0 - 15.0]));
        let f = s.flight();
        assert!((f.sample(0.05).cg_to_base - 14.5).abs() < 1e-9);
    }

    #[test]
    fn gear_and_leg_values_interpolate_and_hold() {
        let mut s = SynthFlight::descent(2);
        s.set("gear_pos", Col::F64(vec![0.0, 0.5]))
            .set("leg_failed_1", Col::Bool(vec![false, true]));
        for k in 1..=4 {
            let load = if k == 2 { vec![0.0, 1e5] } else { vec![0.0; 2] };
            s.set(&format!("leg_load_n_{k}"), Col::F64(load))
                .set(&format!("leg_stroke_m_{k}"), Col::F64(vec![0.0, 0.1]));
            if k > 1 {
                s.set(&format!("leg_failed_{k}"), Col::Bool(vec![false; 2]));
            }
        }
        let a = s.flight().sample(0.05);
        assert!((a.gear_pos - 0.25).abs() < 1e-12);
        assert!((a.leg_load[1] - 5e4).abs() < 1e-6);
        assert!((a.leg_stroke[3] - 0.05).abs() < 1e-12);
        assert_eq!(a.leg_failed, [false; LEGS]);
        assert_eq!(
            s.flight().sample(0.1).leg_failed,
            [true, false, false, false]
        );
    }

    #[test]
    fn missing_gear_columns_default_to_deployed_unloaded() {
        let a = SynthFlight::descent(2).flight().sample(0.05);
        assert_eq!(a.gear_pos, 1.0);
        assert_eq!(a.leg_load, [0.0; LEGS]);
        assert_eq!(a.leg_stroke, [0.0; LEGS]);
        assert_eq!(a.leg_failed, [false; LEGS]);
        assert_eq!(a.end_reason, None);
    }

    #[test]
    fn estimate_sample_is_held() {
        let mut s = SynthFlight::descent(2);
        s.set("est_pos_e", Col::F64(vec![3.0, 13.0]));
        let f = s.flight();
        assert_eq!(f.sample(0.05).est_pos.unwrap().x, 3.0);
    }
}
