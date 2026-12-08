//! Scripted (heuristic PD) landing baseline.
//!
//! A stateless controller that reads only the newest observation frame,
//! unscaling each term by its `TermSlot::scale`:
//!
//! - **Vertical.** With `h = foot_alt`, the current mass `m = dry + prop`,
//!   `a_max = thrust_vac/m − g0` and `a_design = a_design_frac·a_max`, the
//!   reference descent speed `−vz_ref` follows two constant-deceleration
//!   arcs that meet at the gate `h = term_alt_m`: `sqrt(v_td² + 2·a_term·h)`
//!   below it (`a_term = term_accel_mps2`, reaching `v_td` at `h = 0`), and
//!   `sqrt(v_gate² + 2·a_design·(h − term_alt_m))` above it. The throttle is
//!   `(m·(g0 + a_ff + k_vz·(vz_ref − vz)) + P0·exit_area)/thrust_vac` clamped
//!   to `[0, 1]`, with `a_ff` the deceleration of the current arc and
//!   `P0·exit_area` the sea-level nozzle back-pressure loss.
//! - **Engine.** On while that throttle is above `engine.min_throttle·0.5`,
//!   `h > cutoff_alt_m` and no leg touches the ground (seen through
//!   `leg_load` or `time_since_contact` when observed); the throttle channel
//!   is `2·thr − 1`, or `−1` when off.
//! - **Lateral.** The desired horizontal acceleration is the PD
//!   `a_h = −k_pos·offset − k_vh·v_h`, written as `k_vh·(v_cmd − v_h)` with
//!   the velocity command `v_cmd = −(k_pos/k_vh)·offset` saturated at
//!   `min(25, sqrt(2·3·|offset|), max(0.1·(h − 40) + 1, 1))` m/s. It gives a
//!   desired nose direction tilted towards `a_h` by
//!   `atan(|a_h|/(f_up·max(eff, 0.2)))`, with `f_up` the commanded vertical
//!   specific force (at least `g0`). The tilt is limited to
//!   `max_tilt_rad·ramp(eff)`, where `eff = 1 − 2·q·S/T` (`q` from an
//!   exponential atmosphere) fades the tilt out where the aerodynamic normal
//!   force would reverse its effect, to the tilt that keeps `f_up`, and to
//!   5 deg below 40 m. These limits follow the M1 FSW cascade law
//!   (`fsw::guidance::lateral`). The gimbal is a PD on the body attitude and
//!   rate towards that direction, `−(k_att·e − k_rate·ω)` (a positive
//!   deflection gives a negative torque), scaled to `[−1, 1]` by the
//!   gimbal's `max_angle`.
//! - **Gear.** `+1` below `gear_alt_m`, or once the gear has left its
//!   stowed position when `gear_pos` is observed (so it is never reversed);
//!   otherwise `−1`.

use crate::LabError;
use crate::action::POLICY_ACT_DIM;
use crate::config::ObsTerm;
use crate::obs::{ObsLayout, TermSlot};
use crate::policy::Policy;
use orb_lab_gpu::EnvParams;
use rayon::prelude::*;
use sim_models::vehicle::VehicleConfig;

/// Standard gravity, m/s².
const G0: f64 = 9.80665;
/// Sea-level pressure, Pa.
const P0: f64 = 101_325.0;
/// Sea-level air density, kg/m³, and the scale height of the exponential
/// density the controller assumes, m.
const RHO0: f64 = 1.225;
const H_RHO: f64 = 8500.0;
/// Largest commanded horizontal velocity, m/s.
const V_LAT_MAX: f64 = 25.0;
/// Horizontal deceleration the approach velocity command plans with, m/s².
const A_LAT_APPROACH: f64 = 3.0;
/// Foot altitude of the lateral terminal phase, m.
const H_LAT_TERM: f64 = 40.0;
/// Largest tilt in the lateral terminal phase, rad (5 deg).
const TILT_TERM_RAD: f64 = 0.087_266_462_599_716_48;

/// Gains of the scripted controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeuristicGains {
    /// Fraction of the full-throttle deceleration the braking arc plans
    /// with (equals the tasks' `a_ref_frac`, Decision 13).
    pub a_design_frac: f32,
    /// Descent speed of the reference at `foot_alt = 0`, m/s.
    pub v_td_mps: f32,
    /// Vertical speed gain, 1/s.
    pub k_vz: f32,
    /// Horizontal position gain, 1/s².
    pub k_pos: f32,
    /// Horizontal velocity gain, 1/s.
    pub k_vh: f32,
    /// Largest commanded tilt, rad.
    pub max_tilt_rad: f32,
    /// Attitude gain, gimbal rad per rad of attitude error.
    pub k_att: f32,
    /// Rate gain, gimbal rad per rad/s of body rate.
    pub k_rate: f32,
    /// Foot altitude below which the gear is deployed, m.
    pub gear_alt_m: f32,
    /// Foot altitude at or below which the engine is cut, m. Negative by
    /// default: `foot_alt` is noisy (radar, 0.5 m), so the cut normally comes
    /// from the contact terms and this only backs them up.
    pub cutoff_alt_m: f32,
    /// Foot altitude of the gate between the braking and the terminal arc, m.
    pub term_alt_m: f32,
    /// Deceleration of the terminal arc, m/s².
    pub term_accel_mps2: f32,
}

impl Default for HeuristicGains {
    fn default() -> Self {
        HeuristicGains {
            a_design_frac: 0.7,
            v_td_mps: 1.0,
            k_vz: 3.0,
            k_pos: 0.24,
            k_vh: 0.8,
            max_tilt_rad: 0.35,
            k_att: 1.0,
            k_rate: 2.0,
            gear_alt_m: 1500.0,
            cutoff_alt_m: -1.0,
            term_alt_m: 60.0,
            term_accel_mps2: 4.0,
        }
    }
}

/// Slots of the terms the controller reads.
#[derive(Debug, Clone, Copy)]
struct Slots {
    pos: TermSlot,
    vel: TermSlot,
    quat: TermSlot,
    omega: TermSlot,
    prop: TermSlot,
    foot_alt: TermSlot,
    gear_pos: Option<TermSlot>,
    leg_load: Option<TermSlot>,
    since_contact: Option<TermSlot>,
}

/// Vehicle constants of the controller.
#[derive(Debug, Clone, Copy)]
struct Plant {
    dry_mass: f64,
    thrust_vac: f64,
    min_throttle: f64,
    max_gimbal_rad: f64,
    /// Sea-level nozzle back-pressure force `P0·exit_area`, N.
    back_force: f64,
    /// Aerodynamic reference area, m².
    ref_area: f64,
}

/// The scripted PD landing policy. See the module documentation.
#[derive(Debug, Clone)]
pub struct HeuristicPolicy {
    n_envs: usize,
    obs_dim: usize,
    slots: Slots,
    plant: Plant,
    gains: HeuristicGains,
}

fn term_name(t: ObsTerm) -> &'static str {
    match t {
        ObsTerm::Pos => "pos",
        ObsTerm::Vel => "vel",
        ObsTerm::Quat => "quat",
        ObsTerm::Omega => "omega",
        ObsTerm::Prop => "prop",
        ObsTerm::FootAlt => "foot_alt",
        _ => "other",
    }
}

/// `true` when a term can be unscaled.
fn usable(s: &TermSlot) -> bool {
    s.scale != 0.0 && s.scale.is_finite()
}

/// The slot of a required term.
fn need(layout: &ObsLayout, t: ObsTerm) -> Result<TermSlot, LabError> {
    match layout.slot(t) {
        Some(s) if usable(&s) => Ok(s),
        Some(_) => Err(LabError::Policy(format!(
            "heuristic needs a finite non-zero scale for obs term {}",
            term_name(t)
        ))),
        None => Err(LabError::Policy(format!(
            "heuristic needs obs term {}",
            term_name(t)
        ))),
    }
}

/// The slot of an optional term, when present with a usable scale.
fn optional(layout: &ObsLayout, t: ObsTerm) -> Option<TermSlot> {
    layout.slot(t).filter(usable)
}

impl HeuristicPolicy {
    /// Builds the controller for observations laid out as `layout`. Fails
    /// with `LabError::Policy("heuristic needs obs term <name>")` when `pos`,
    /// `vel`, `quat`, `omega`, `prop` or `foot_alt` is missing.
    pub fn new(
        layout: &ObsLayout,
        n_envs: usize,
        vehicle: &VehicleConfig,
        gains: HeuristicGains,
    ) -> Result<Self, LabError> {
        let slots = Slots {
            pos: need(layout, ObsTerm::Pos)?,
            vel: need(layout, ObsTerm::Vel)?,
            quat: need(layout, ObsTerm::Quat)?,
            omega: need(layout, ObsTerm::Omega)?,
            prop: need(layout, ObsTerm::Prop)?,
            foot_alt: need(layout, ObsTerm::FootAlt)?,
            gear_pos: optional(layout, ObsTerm::GearPos),
            leg_load: optional(layout, ObsTerm::LegLoad),
            since_contact: optional(layout, ObsTerm::TimeSinceContact),
        };
        let nominal = EnvParams::nominal(vehicle);
        let plant = Plant {
            dry_mass: nominal.dry_mass_kg,
            thrust_vac: nominal.thrust_vac_n,
            min_throttle: vehicle.engine.min_throttle,
            max_gimbal_rad: vehicle.gimbal.max_angle_deg.to_radians(),
            back_force: P0 * vehicle.engine.exit_area,
            ref_area: vehicle.geometry.ref_area,
        };
        Ok(HeuristicPolicy {
            n_envs,
            obs_dim: layout.obs_dim(),
            slots,
            plant,
            gains,
        })
    }

    pub fn gains(&self) -> HeuristicGains {
        self.gains
    }
}

/// Reads the `L` unscaled floats of slot `s` from the newest frame `row`.
fn read<const L: usize>(row: &[f32], s: TermSlot) -> [f64; L] {
    let mut v = [0.0; L];
    for (k, x) in v.iter_mut().enumerate() {
        *x = f64::from(row[s.offset + k]) / f64::from(s.scale);
    }
    v
}

/// Rotates `v` by the inverse of the quaternion `q = [w, x, y, z]`
/// (normalized first).
fn rotate_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let n = (w * w + x * x + y * y + z * z).sqrt();
    // The conjugate, normalized.
    let (w, x, y, z) = if n > 0.0 {
        (w / n, -x / n, -y / n, -z / n)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    // t = 2 u × v; v' = v + w t + u × t, with u = (x, y, z).
    let t = [
        2.0 * (y * v[2] - z * v[1]),
        2.0 * (z * v[0] - x * v[2]),
        2.0 * (x * v[1] - y * v[0]),
    ];
    [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ]
}

/// The action of one env from its newest frame.
fn control(s: &Slots, p: &Plant, g: &HeuristicGains, row: &[f32]) -> [f32; POLICY_ACT_DIM] {
    let [px, py, _] = read::<3>(row, s.pos);
    let [vx, vy, vz] = read::<3>(row, s.vel);
    let q = read::<4>(row, s.quat);
    let [_, wy, wz] = read::<3>(row, s.omega);
    let [prop] = read::<1>(row, s.prop);
    let [h] = read::<1>(row, s.foot_alt);
    let gear_moving = s.gear_pos.is_some_and(|gs| read::<1>(row, gs)[0] > 0.0);
    let leg_contact = s
        .leg_load
        .is_some_and(|ls| read::<4>(row, ls).iter().any(|&l| l > 0.0));
    let contact = leg_contact
        || s.since_contact
            .is_some_and(|cs| read::<1>(row, cs)[0] > 0.0);

    // Vertical: two-arc reference descent and throttle.
    let m = p.dry_mass + prop.max(0.0);
    let a_max = (p.thrust_vac / m - G0).max(0.0);
    let a_design = f64::from(g.a_design_frac) * a_max;
    let v_td = f64::from(g.v_td_mps);
    let a_term = f64::from(g.term_accel_mps2);
    let h_gate = f64::from(g.term_alt_m);
    let h_b = h.max(0.0);
    let (v_ref_sq, a_ff) = if h_b > h_gate {
        let v_gate_sq = v_td * v_td + 2.0 * a_term * h_gate;
        (v_gate_sq + 2.0 * a_design * (h_b - h_gate), a_design)
    } else {
        (v_td * v_td + 2.0 * a_term * h_b, a_term)
    };
    let vz_ref = -v_ref_sq.max(0.0).sqrt();
    let f_up = G0 + a_ff + f64::from(g.k_vz) * (vz_ref - vz);
    let thr = ((m * f_up + p.back_force) / p.thrust_vac).clamp(0.0, 1.0);
    let on = thr > 0.5 * p.min_throttle && h > f64::from(g.cutoff_alt_m) && !contact;
    let c_thr = if on { 2.0 * thr - 1.0 } else { -1.0 };

    // Lateral: desired horizontal acceleration. Same as the PD
    // `−k_pos·r − k_vh·v`, written as `k_vh·(v_cmd − v)` with the commanded
    // velocity `v_cmd = −(k_pos/k_vh)·r` saturated at `v_lat_max(h, |r|)`.
    let (k_pos, k_vh) = (f64::from(g.k_pos), f64::from(g.k_vh));
    let r = px.hypot(py);
    let v_lat_max = V_LAT_MAX
        .min((2.0 * A_LAT_APPROACH * r).sqrt())
        .min((0.1 * (h - H_LAT_TERM) + 1.0).max(1.0));
    let (mut cx, mut cy) = if k_vh > 0.0 {
        (-k_pos / k_vh * px, -k_pos / k_vh * py)
    } else {
        (0.0, 0.0)
    };
    let c = cx.hypot(cy);
    if c > v_lat_max {
        (cx, cy) = (cx * v_lat_max / c, cy * v_lat_max / c);
    }
    let (ax, ay) = (k_vh * (cx - vx), k_vh * (cy - vy));
    let a_h = ax.hypot(ay);
    // Desired tilt, limited by the aerodynamic reversal at high dynamic
    // pressure (the tilt ramps in as the thrust dominates the normal force),
    // by the vertical thrust it must keep, and to `TILT_TERM_RAD` near the
    // ground.
    let t_avail = (p.thrust_vac - p.back_force).max(1.0);
    let speed = vx.hypot(vy).hypot(vz);
    let q_dyn = 0.5 * RHO0 * (-h.max(0.0) / H_RHO).exp() * speed * speed;
    let eff = (1.0 - 2.0 * q_dyn * p.ref_area / t_avail).max(0.0);
    let ramp = ((eff - 0.2) / 0.4).clamp(0.0, 1.0);
    let f_vert = f_up.max(G0);
    let tilt_vert = (f_vert * m / (0.95 * t_avail)).min(1.0).acos();
    let mut tilt_lim = (f64::from(g.max_tilt_rad) * ramp).min(tilt_vert);
    if h <= H_LAT_TERM {
        tilt_lim = tilt_lim.min(TILT_TERM_RAD);
    }
    let tilt = (a_h / (f_vert * eff.max(0.2)))
        .atan()
        .min(tilt_lim)
        .max(0.0);
    let (st, ct) = tilt.sin_cos();
    let d_enu = if a_h > 1e-9 {
        [st * ax / a_h, st * ay / a_h, ct]
    } else {
        [0.0, 0.0, 1.0]
    };
    // Attitude error: the rotation vector x_b × d_b that turns the nose
    // (body x) towards the desired direction, in body axes.
    let d_b = rotate_inv(q, d_enu);
    let (ey, ez) = (-d_b[2], d_b[1]);
    // Desired torque k_att·e − k_rate·ω. A gimbal deflection gives the
    // torque τ_y = −cg_x·T·pitch, τ_z = −cg_x·T·yaw (`thrust_loads`), so the
    // command is its negative.
    let (k_att, k_rate) = (f64::from(g.k_att), f64::from(g.k_rate));
    let pitch = -(k_att * ey - k_rate * wy);
    let yaw = -(k_att * ez - k_rate * wz);
    let c_pitch = (pitch / p.max_gimbal_rad).clamp(-1.0, 1.0);
    let c_yaw = (yaw / p.max_gimbal_rad).clamp(-1.0, 1.0);

    let gear = if h < f64::from(g.gear_alt_m) || gear_moving {
        1.0
    } else {
        -1.0
    };
    [c_thr as f32, c_pitch as f32, c_yaw as f32, gear]
}

impl Policy for HeuristicPolicy {
    fn act(&mut self, obs: &[f32], actions: &mut [f32]) -> Result<(), LabError> {
        let expected = self.n_envs * self.obs_dim;
        if obs.len() != expected {
            return Err(LabError::LengthMismatch {
                what: "obs",
                expected,
                got: obs.len(),
            });
        }
        let expected = self.n_envs * POLICY_ACT_DIM;
        if actions.len() != expected {
            return Err(LabError::LengthMismatch {
                what: "actions",
                expected,
                got: actions.len(),
            });
        }
        if self.n_envs == 0 {
            return Ok(());
        }
        let (s, p, g) = (&self.slots, &self.plant, &self.gains);
        obs.par_chunks_exact(self.obs_dim)
            .zip(actions.par_chunks_exact_mut(POLICY_ACT_DIM))
            .for_each(|(row, a)| a.copy_from_slice(&control(s, p, g, row)));
        Ok(())
    }
}
