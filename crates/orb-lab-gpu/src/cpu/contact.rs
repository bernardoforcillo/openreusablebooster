//! CPU twin: landing-gear contact in pad ENU (Decision 7).
//!
//! The gear model (leg kinematics, foot force law, probes, actuator) is
//! Piano 4's `sim_models::vehicle`; only the pad-ENU point kinematics and the
//! per-tick event rules are local. `contact.wgsl` mirrors every function here.
//! The gear position itself is a `sim_models::vehicle::GearActuator` held by
//! the per-env state (Decision 9).

use crate::config::BatchConfig;
use crate::frame::PadFrame;
use crate::layout::{
    FLAG_CONTACT, FLAG_GROUND, FLAG_LEG_FAILED_0, FLAG_STRUCTURAL, FLAG_UNLOCKED_TOUCH,
};
use nalgebra::{UnitQuaternion, Vector3};
use sim_models::vehicle::{
    ContactParams, FootForce, LEGS, LandingGear, foot_force, structural_probes,
};

/// Altitude reported when no point qualifies (no `inf` anywhere).
pub const NO_FOOT_ALT: f64 = 1.0e9;

/// Gear geometry, foot force parameters and structural probes of a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactModel {
    pub gear: LandingGear,
    pub params: ContactParams,
    /// Structural probes, body axes (origin at the nozzle exit centre).
    pub probes: Vec<Vector3<f64>>,
    /// `round(structural_contact_max_s * physics_hz)`.
    pub contact_max_ticks: u32,
    /// Body-x interval `[lo, hi]` holding every CG the batch can take: the
    /// whole body `[0, length]`, widened to the nominal dry CG, the tank
    /// bottom and the propellant centroid of the envelope's largest load.
    /// The CG is a mass-weighted mean of the dry CG and the propellant
    /// centroid, so it stays inside for any propellant load that fits in the
    /// body and any dry CG inside the body.
    pub cg_x_range: [f64; 2],
}

impl ContactModel {
    pub fn new(cfg: &BatchConfig) -> ContactModel {
        let g = &cfg.vehicle.landing_gear;
        let gear = LandingGear::new(g.clone());
        let params = gear.contact_params();
        let probes = structural_probes(&cfg.vehicle.geometry, g.probe_spacing_m);
        // `as` saturates; a validated config gives a small positive value.
        let contact_max_ticks =
            (g.structural_contact_max_s * f64::from(cfg.physics_hz)).round() as u32;
        let mass = &cfg.vehicle.mass;
        let area = mass.prop_density * std::f64::consts::PI * mass.tank_radius * mass.tank_radius;
        let xp_env = mass.tank_bottom_x + 0.5 * cfg.envelope.prop_kg[1].max(0.0) / area;
        let lo = 0f64.min(mass.dry_cg_x).min(mass.tank_bottom_x);
        let hi = cfg.vehicle.geometry.length.max(mass.dry_cg_x).max(xp_env);
        ContactModel {
            gear,
            params,
            probes,
            contact_max_ticks,
            cg_x_range: [lo, hi],
        }
    }
}

/// Slack added to the foot lever bound, m.
const FOOT_LEVER_SLACK_M: f64 = 0.5;

/// An upper bound on the distance from the CG to any foot, m: the largest
/// distance from a CG in `m.cg_x_range` (every CG from dry to full
/// propellant) to a foot at any gear position, plus 0.5 m. A foot lies on
/// the sphere of radius `leg_length_m` around its hinge, so
/// `|hinge - cg| + leg_length_m` bounds it for every gear position; the
/// distance to a segment's point is convex, so the two CG end points give
/// its maximum. The stage contact gate and the split classifier use it as
/// the lever of the spin term `|ω|·L`.
pub fn foot_lever_max_m(m: &ContactModel) -> f64 {
    let len = m.gear.leg_length_m();
    let mut lever = 0.0f64;
    for k in 0..LEGS {
        let h = m.gear.hinge_body(k);
        for x in m.cg_x_range {
            lever = lever.max((h - Vector3::new(x, 0.0, 0.0)).norm() + len);
        }
    }
    lever + FOOT_LEVER_SLACK_M
}

/// Total gear loads of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactLoads {
    /// Total foot force, pad ENU, N.
    pub f_enu: Vector3<f64>,
    /// Total foot torque about the CG, body axes, N m.
    pub t_b: Vector3<f64>,
    /// Normal load per leg, N (0 for unlocked, failed or unloaded legs).
    pub leg_load_n: [f64; LEGS],
    /// Number of legs with a normal load > 0.
    pub n_contact: u32,
}

impl ContactLoads {
    pub const ZERO: ContactLoads = ContactLoads {
        f_enu: Vector3::new(0.0, 0.0, 0.0),
        t_b: Vector3::new(0.0, 0.0, 0.0),
        leg_load_n: [0.0; LEGS],
        n_contact: 0,
    };
}

/// Foot force in pad ENU from the foot altitude, the local up and the
/// Earth-relative foot velocity (Piano 4 `feet_loads`, S7): `d = -alt`,
/// `d_dot = -v.up`, `v_t = v - (v.up) up`. Zero above the ground and for
/// non-finite input (as `foot_force` defines it).
pub fn foot_force_enu(
    p: &ContactParams,
    alt: f64,
    up: &Vector3<f64>,
    v_foot: &Vector3<f64>,
) -> FootForce {
    let vn = v_foot.dot(up);
    let v_t = v_foot - up * vn;
    foot_force(p, up, -alt, -vn, &v_t)
}

/// Rigid-body state seen by the contact model.
#[derive(Debug, Clone, Copy)]
pub struct BodyState<'a> {
    pub pad: &'a PadFrame,
    /// CG position, pad ENU.
    pub pos: Vector3<f64>,
    /// Earth-relative CG velocity, pad ENU.
    pub vel: Vector3<f64>,
    /// Body -> pad ENU.
    pub q_eb: UnitQuaternion<f64>,
    /// Angular rate relative to the Earth (pad frame), body axes.
    pub omega_rel_b: Vector3<f64>,
    /// CG position along body x, m from the nozzle exit.
    pub cg_x: f64,
}

/// `(alt, up, v)` of the body point `p_body` (body axes, origin at the nozzle
/// exit): `r_b = p_body - (cg_x, 0, 0)`, `p = pos + q r_b`,
/// `v = vel + q (omega_rel x r_b)`.
pub fn point_kinematics(s: &BodyState, p_body: &Vector3<f64>) -> (f64, Vector3<f64>, Vector3<f64>) {
    let r_b = p_body - Vector3::new(s.cg_x, 0.0, 0.0);
    let p = s.pos + s.q_eb * r_b;
    let v = s.vel + s.q_eb * s.omega_rel_b.cross(&r_b);
    (s.pad.alt_sphere(&p), s.pad.local_up(&p), v)
}

fn leg_failed(failed_flags: u32, k: usize) -> bool {
    failed_flags & (FLAG_LEG_FAILED_0 << k) != 0
}

/// Gear loads: only a locked gear (`gear_pos == 1.0`) pushes, and only
/// through its intact legs (`failed_flags` holds `FLAG_LEG_FAILED_0 << k`).
/// `t_b = sum r_b x (q^-1 F)`.
pub fn gear_contact(
    m: &ContactModel,
    s: &BodyState,
    gear_pos: f64,
    failed_flags: u32,
) -> ContactLoads {
    gear_contact_locked(m, s, gear_pos == 1.0, failed_flags)
}

/// [`gear_contact`] with the lock state given explicitly: a gear at position
/// 1 whose lock failed (`GearActuator::set_lock_failure`) does not push.
pub fn gear_contact_locked(
    m: &ContactModel,
    s: &BodyState,
    locked: bool,
    failed_flags: u32,
) -> ContactLoads {
    let mut out = ContactLoads::ZERO;
    if !locked {
        return out;
    }
    for k in 0..LEGS {
        if leg_failed(failed_flags, k) {
            continue;
        }
        let foot = m.gear.foot_body(k, 1.0);
        let (alt, up, v) = point_kinematics(s, &foot);
        let f = foot_force_enu(&m.params, alt, &up, &v);
        if f.normal_n <= 0.0 {
            continue;
        }
        let r_b = foot - Vector3::new(s.cg_x, 0.0, 0.0);
        let f_b = s.q_eb.inverse_transform_vector(&f.force);
        out.f_enu += f.force;
        out.t_b += r_b.cross(&f_b);
        out.leg_load_n[k] = f.normal_n;
        out.n_contact += 1;
    }
    out
}

/// Altitudes of the four feet at `gear_pos`.
pub fn foot_altitudes(m: &ContactModel, s: &BodyState, gear_pos: f64) -> [f64; LEGS] {
    std::array::from_fn(|k| point_kinematics(s, &m.gear.foot_body(k, gear_pos)).0)
}

/// Lowest altitude of the intact feet at `gear_pos` ([`NO_FOOT_ALT`] when
/// every leg failed): the contact sub-step gate.
pub fn lowest_intact_foot_alt(
    m: &ContactModel,
    s: &BodyState,
    gear_pos: f64,
    failed_flags: u32,
) -> f64 {
    let alts = foot_altitudes(m, s, gear_pos);
    (0..LEGS)
        .filter(|&k| !leg_failed(failed_flags, k))
        .map(|k| alts[k])
        .fold(NO_FOOT_ALT, f64::min)
}

/// Lowest altitude over the four feet at `gear_pos` and every structural
/// probe (Piano 4's first-contact point).
pub fn lowest_point_alt(m: &ContactModel, s: &BodyState, gear_pos: f64) -> f64 {
    let feet = foot_altitudes(m, s, gear_pos);
    m.probes
        .iter()
        .map(|p| point_kinematics(s, p).0)
        .chain(feet)
        .fold(NO_FOOT_ALT, f64::min)
}

/// Latched contact flags and the start tick of the current probe contact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventState {
    pub flags: u32,
    /// Tick of the first post-step state of the current uninterrupted probe
    /// contact (`PROBE_NONE` on the GPU when `None`).
    pub probe_since: Option<u32>,
}

/// Updates the latched flags from the post-step state `s` (tick number
/// `tick_next`) and its loads (Decision 7):
/// - `FLAG_CONTACT` when a leg carries load;
/// - leg `k` fails when its load is strictly above `leg_max_load_n`;
/// - an unlocked gear (`gear_pos < 1`) with a foot at or below the ground sets
///   `FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL`;
/// - a probe at or below the ground closing faster than
///   `structural_impact_speed_mps`, or probe contact lasting more than
///   `contact_max_ticks` (`tick_next - since > contact_max_ticks`), sets
///   `FLAG_STRUCTURAL`;
/// - `FLAG_GROUND` when any foot or probe is at or below the ground.
pub fn contact_events(
    m: &ContactModel,
    s: &BodyState,
    gear_pos: f64,
    loads: &ContactLoads,
    tick_next: u32,
    ev: &mut EventState,
) {
    // Unlocked exactly when `gear_pos < 1.0` (a NaN position counts as locked).
    let locked = gear_pos >= 1.0 || gear_pos.is_nan();
    contact_events_locked(m, s, gear_pos, locked, loads, tick_next, ev);
}

/// [`contact_events`] with the lock state given explicitly: an unlocked gear
/// (including one at position 1 whose lock failed) with a foot at or below
/// the ground sets `FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL`.
pub fn contact_events_locked(
    m: &ContactModel,
    s: &BodyState,
    gear_pos: f64,
    locked: bool,
    loads: &ContactLoads,
    tick_next: u32,
    ev: &mut EventState,
) {
    let g = &m.gear.config;
    if loads.n_contact > 0 {
        ev.flags |= FLAG_CONTACT;
    }
    for k in 0..LEGS {
        if loads.leg_load_n[k] > g.leg_max_load_n {
            ev.flags |= FLAG_LEG_FAILED_0 << k;
        }
    }

    let foot_touch = foot_altitudes(m, s, gear_pos).iter().any(|&a| a <= 0.0);
    if !locked && foot_touch {
        ev.flags |= FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL;
    }

    let mut in_contact = false;
    let mut closing = 0.0f64;
    for p in &m.probes {
        let (alt, up, v) = point_kinematics(s, p);
        if alt <= 0.0 {
            in_contact = true;
            closing = closing.max(-v.dot(&up));
        }
    }
    if closing > g.structural_impact_speed_mps {
        ev.flags |= FLAG_STRUCTURAL;
    }
    if in_contact {
        let since = *ev.probe_since.get_or_insert(tick_next);
        if tick_next.wrapping_sub(since) > m.contact_max_ticks {
            ev.flags |= FLAG_STRUCTURAL;
        }
    } else {
        ev.probe_since = None;
    }

    if foot_touch || in_contact {
        ev.flags |= FLAG_GROUND;
    }
}
