//! Ground contact: foot loads of the landing legs, structural probes, the
//! contact sub-step count and the end-of-run monitor.
//!
//! Point kinematics (every function here): a body point `p_body` (origin at
//! the nozzle exit centre) is `r = p_body - (cg_x, 0, 0)` from the CG; in ECI it
//! is `p = pos + R r` and moves at `v_i = vel + R (omega x r)`. Its velocity
//! relative to the ground is `v = v_i - Omega_E x p`, the local up is
//! `p / |p|` and its altitude is `|p| - RE` (flat ground on the sphere).

use crate::sim::EndReason;
use crate::state::RigidBodyState;
use nalgebra::Vector3;
use sim_models::env::earth::{OMEGA_EARTH, RE};
use sim_models::vehicle::{LEGS, LandingGear, LandingGearConfig, foot_force};

/// Settled: ground-relative CG speed below this value, m/s.
pub const SETTLE_SPEED_MPS: f64 = 0.05;
/// Settled: body rate relative to the Earth below this value, deg/s.
pub const SETTLE_RATE_DEG_S: f64 = 0.5;
/// Settled: speed, rate and engine-off conditions held for this long, s.
pub const SETTLE_HOLD_S: f64 = 1.0;
/// Tipped over: tilt from the local vertical above this value, deg.
pub const TIP_OVER_DEG: f64 = 30.0;
/// Hard cap after the first contact (end as not settled), s.
pub const SETTLE_TIMEOUT_S: f64 = 15.0;

/// Target `dt_sub * lambda_max` for the friction roll mode (RK4 real-axis
/// limit 2.785).
///
/// Rationale ("Derived physical parameters", tangential mode). The spec's
/// "stable at 1 kHz" covers the normal spring-damper only. In its linear range
/// (`|v_t| << v_eps`) the regularized Coulomb law is a tangential damper
/// `c_t = mu N / v_eps` per foot: 6.5e5 N*s/m at 22.2 t static (N = 54.4 kN),
/// 7.4e5 N*s/m at 25 t. Through the 9 m foot radius it damps roll about body
/// x, whose inertia is small (`Ixx = 60 000 kg m^2` dry; the propellant adds
/// only `0.5 m_p r^2` = 4 700 kg m^2 at 2 800 kg). Roll eigenvalue
/// `lambda_roll = LEGS * c_t * r^2 / Ixx`: 3.53e3 /s dry, 3.69e3 /s at 25 t,
/// so `dt * lambda = 3.53` / `3.69` at 1 kHz, beyond RK4's real-axis stability
/// limit 2.785. A scalar roll model (RK4, dt 1e-3) started at `omega_x = 1e-6
/// rad/s` does not decay: it converges to a spurious steady spin of 1.26e-3
/// rad/s (0.07 deg/s) that friction never stops; at 4x static load (impact) it
/// reaches 1.6e-2 rad/s (0.9 deg/s) and at `leg_max_load_n` on all legs
/// 2.5e-2 rad/s. Every standing vehicle is excited at once, because an
/// inertial `omega_b = 0` is ~3.5e-5 rad/s of roll relative to the ground at
/// latitude 28.5 deg. The other tangential modes are slower: lateral
/// translation coupled with pitch about the CG (15.5 m above the feet),
/// `lambda = LEGS * c_t / m_eff = 330 /s` at static load and 2.0e3 /s at
/// `leg_max_load_n`; the normal damper gives `4c/m = 11 /s` (vertical) and
/// `4 c r_perp^2 / Iyy = 3 /s` (rocking). The binding bound is therefore the
/// roll mode at the largest load an intact leg can carry:
/// `lambda_max = LEGS * mu * leg_max_load_n * foot_radius_m^2 / (v_eps *
/// Ixx_dry) = 4 * 0.6 * 3.4e5 * 81 / (0.05 * 6.0e4) = 2.20e4 /s`.
///
/// Remedy (Claude's call): sub-step the RK4 during contact, keep the spec
/// force law and the tick. When the gear is locked and the lowest intact foot
/// at the start of the tick is below [`CONTACT_SUBSTEP_GATE_M`] (a foot cannot
/// cross 1 m in one 1 ms tick below 1 000 m/s), the tick's state propagation
/// runs `n` RK4 sub-steps of `dt / n` with the same derivative closure (thrust
/// held for the tick, aero, gravity and foot loads per sub-stage); otherwise
/// one RK4 step of `dt`. `n = max(1, ceil(dt * lambda_max / CONTACT_RK4_Z))`
/// with `CONTACT_RK4_Z = 1.25` (45 % of the 2.785 limit, so the bound
/// survives stage loads slightly above `leg_max_load_n` within the failing
/// tick), computed once per run: `ceil(22.03 / 1.25) = 18` at 1 kHz,
/// `dt_sub * lambda_max = 1.22`. Sensors, FSW, actuators and telemetry stay at
/// the 1 kHz tick. Rejected alternatives: (a) raising `v_eps` changes a
/// verbatim spec value and is not enough (0.1 m/s fixes static load only;
/// peak impact load needs ~0.4 m/s, where friction at the 0.05 m/s settle
/// speed drops to 12 % of `mu N`); (b) capping the friction impulse per stage
/// needs a direction-dependent effective mass (185 kg per foot in roll,
/// ~8 000 kg in the lateral-pitch mode), so any single cap either leaves the
/// roll mode unstable or weakens lateral friction, and it makes the force law
/// non-smooth inside RK4.
pub const CONTACT_RK4_Z: f64 = 1.25;

/// A tick is sub-stepped when the gear is locked and the lowest intact foot at
/// the start of the tick is below this altitude, m.
pub const CONTACT_SUBSTEP_GATE_M: f64 = 1.0;

/// Stiffest tangential eigenvalue of the contact, 1/s: the roll mode with
/// every leg at `leg_max_load_n` and the dry roll inertia (the smallest):
/// `LEGS * mu * leg_max_load_n * foot_radius_m^2 / (v_eps * ixx_dry)`.
pub fn friction_roll_lambda_max(gear: &LandingGearConfig, ixx_dry: f64) -> f64 {
    let r = gear.foot_radius_m;
    LEGS as f64 * gear.friction_mu * gear.leg_max_load_n * r * r
        / (gear.friction_v_eps_mps * ixx_dry)
}

/// RK4 sub-steps per contact tick: `max(1, ceil(dt * lambda_max /
/// CONTACT_RK4_Z))`, 1 for non-finite or non-positive inputs. 18 for the
/// booster at `dt = 1e-3`.
pub fn contact_substeps(dt: f64, lambda_max: f64) -> u32 {
    let ok = dt.is_finite() && dt > 0.0 && lambda_max.is_finite() && lambda_max > 0.0;
    if !ok {
        return 1;
    }
    // `as` saturates: an absurd product gives u32::MAX, never a wrap.
    ((dt * lambda_max / CONTACT_RK4_Z).ceil() as u32).max(1)
}

/// Gear state seen by the contact model during a tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearSnapshot {
    pub pos: f64,
    pub locked: bool,
    /// Leg `i` failed (it carries no load for the rest of the run).
    pub failed: [bool; LEGS],
}

/// Loads of the four feet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeetLoads {
    /// Total foot force, body axes, N.
    pub force_b: Vector3<f64>,
    /// Total foot torque about the CG, body axes, N m.
    pub torque_b: Vector3<f64>,
    /// Normal load of each leg, N (0 for unlocked or failed legs).
    pub normal_n: [f64; LEGS],
    /// Stroke (penetration) of each pushing leg, m (0 for unlocked or failed legs).
    pub stroke_m: [f64; LEGS],
    /// Altitude of each foot above the sphere, m.
    pub altitude_m: [f64; LEGS],
}

/// Position (ECI), ground-relative velocity, local up and altitude of a body
/// point.
struct PointKin {
    v: Vector3<f64>,
    up: Vector3<f64>,
    altitude: f64,
}

fn point_kin(s: &RigidBodyState, cg_x: f64, p_body: &Vector3<f64>) -> PointKin {
    let r = p_body - Vector3::new(cg_x, 0.0, 0.0);
    let p = s.pos_i + s.att_ib.transform_vector(&r);
    let v_i = s.vel_i + s.att_ib.transform_vector(&s.omega_b.cross(&r));
    let v = v_i - Vector3::new(0.0, 0.0, OMEGA_EARTH).cross(&p);
    let n = p.norm();
    PointKin {
        v,
        up: p / n,
        altitude: n - RE,
    }
}

/// Foot forces in body axes (torque about the CG). Only locked, intact legs
/// push. Point kinematics: `r = p_body - (cg_x, 0, 0)`; `p_i = pos_i + R r`;
/// `v_i = vel_i + R (omega x r)`; ground-relative `v = v_i - Omega_E x p_i`;
/// `up = p_i / |p_i|`; `altitude = |p_i| - RE`; `d = -altitude`; `d_dot = -(v .
/// up)`; `v_t = v - (v . up) up`.
pub fn feet_loads(
    s: &RigidBodyState,
    cg_x: f64,
    gear: &LandingGear,
    snap: &GearSnapshot,
) -> FeetLoads {
    let params = gear.contact_params();
    let mut out = FeetLoads {
        force_b: Vector3::zeros(),
        torque_b: Vector3::zeros(),
        normal_n: [0.0; LEGS],
        stroke_m: [0.0; LEGS],
        altitude_m: [0.0; LEGS],
    };
    for i in 0..LEGS {
        let foot = gear.foot_body(i, snap.pos);
        let k = point_kin(s, cg_x, &foot);
        out.altitude_m[i] = k.altitude;
        if !snap.locked || snap.failed[i] {
            continue;
        }
        let d = -k.altitude;
        if d.is_nan() || d <= 0.0 {
            continue;
        }
        let vn = k.v.dot(&k.up);
        let v_t = k.v - k.up * vn;
        let f = foot_force(&params, &k.up, d, -vn, &v_t);
        if f.normal_n <= 0.0 {
            continue;
        }
        let f_b = s.att_ib.inverse_transform_vector(&f.force);
        let r = foot - Vector3::new(cg_x, 0.0, 0.0);
        out.force_b += f_b;
        out.torque_b += r.cross(&f_b);
        out.normal_n[i] = f.normal_n;
        out.stroke_m[i] = d;
    }
    out
}

/// Structural probe summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeCheck {
    /// Lowest probe altitude above the sphere, m (`+inf` without probes).
    pub min_altitude_m: f64,
    /// A probe is at or below the ground.
    pub in_contact: bool,
    /// Largest closing speed (towards the ground) among the probes in
    /// contact, m/s (0 without contact).
    pub max_closing_speed_mps: f64,
}

/// Probes (body points from the nozzle exit) at or below the ground: no force.
pub fn probe_check(s: &RigidBodyState, cg_x: f64, probes: &[Vector3<f64>]) -> ProbeCheck {
    let mut out = ProbeCheck {
        min_altitude_m: f64::INFINITY,
        in_contact: false,
        max_closing_speed_mps: 0.0,
    };
    for p in probes {
        let k = point_kin(s, cg_x, p);
        out.min_altitude_m = out.min_altitude_m.min(k.altitude);
        // A NaN altitude counts as contact: a non-finite state never flies on.
        if k.altitude.is_nan() || k.altitude <= 0.0 {
            out.in_contact = true;
            let closing = -k.v.dot(&k.up);
            if closing.is_nan() || closing > out.max_closing_speed_mps {
                out.max_closing_speed_mps = closing;
            }
        }
    }
    out
}

/// Angle between body +x and the local vertical at the CG, deg (NaN for a
/// non-finite state).
pub fn tilt_deg(s: &RigidBodyState) -> f64 {
    let up = s.pos_i / s.pos_i.norm();
    let nose = s.att_ib.transform_vector(&Vector3::x());
    nose.dot(&up).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Ground-relative CG speed, m/s.
pub fn ground_speed(s: &RigidBodyState) -> f64 {
    (s.vel_i - Vector3::new(0.0, 0.0, OMEGA_EARTH).cross(&s.pos_i)).norm()
}

/// Body rate relative to the Earth, deg/s.
pub fn ground_rate_deg_s(s: &RigidBodyState) -> f64 {
    let earth_b = s
        .att_ib
        .inverse_transform_vector(&Vector3::new(0.0, 0.0, OMEGA_EARTH));
    (s.omega_b - earth_b).norm().to_degrees()
}

/// What the monitor sees at the end of a tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactObs {
    pub t: f64,
    /// Any foot load > 0, any probe or unlocked foot in contact.
    pub contact: bool,
    pub leg_overload: bool,
    /// Unlocked foot in contact, or a probe in contact closing faster than the
    /// impact speed.
    pub structural_impact: bool,
    /// A probe in contact (any speed).
    pub probe_contact: bool,
    pub tilt_deg: f64,
    pub speed_mps: f64,
    pub rate_deg_s: f64,
    pub engine_off: bool,
}

/// Decides the end of the run after the first contact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactMonitor {
    first_contact_t: Option<f64>,
    still_since: Option<f64>,
    probe_since: Option<f64>,
    structural_contact_max_s: f64,
}

/// Tolerance of the time comparisons against the rounding of `tick / hz`, s.
const T_EPS: f64 = 1e-9;

impl ContactMonitor {
    pub fn new(structural_contact_max_s: f64) -> Self {
        Self {
            first_contact_t: None,
            still_since: None,
            probe_since: None,
            structural_contact_max_s,
        }
    }

    /// None before the first contact. Then, in priority order: LegFailure,
    /// StructuralImpact (impact, or probe contact lasting >
    /// structural_contact_max_s), TippedOver (tilt > 30 or NaN), Settled (speed
    /// < 0.05, rate < 0.5 and engine off continuously for >= 1.0 s - 1e-9),
    /// SettleTimeout (t - first_contact_t >= 15.0 - 1e-9).
    pub fn update(&mut self, o: &ContactObs) -> Option<EndReason> {
        let first = match self.first_contact_t {
            Some(t) => t,
            None if o.contact => {
                self.first_contact_t = Some(o.t);
                o.t
            }
            None => return None,
        };
        let long_probe = if o.probe_contact {
            let since = *self.probe_since.get_or_insert(o.t);
            o.t - since > self.structural_contact_max_s + T_EPS
        } else {
            self.probe_since = None;
            false
        };
        let still =
            o.speed_mps < SETTLE_SPEED_MPS && o.rate_deg_s < SETTLE_RATE_DEG_S && o.engine_off;
        let settled = if still {
            let since = *self.still_since.get_or_insert(o.t);
            o.t - since >= SETTLE_HOLD_S - T_EPS
        } else {
            self.still_since = None;
            false
        };
        if o.leg_overload {
            Some(EndReason::LegFailure)
        } else if o.structural_impact || long_probe {
            Some(EndReason::StructuralImpact)
        } else if o.tilt_deg.is_nan() || o.tilt_deg > TIP_OVER_DEG {
            Some(EndReason::TippedOver)
        } else if settled {
            Some(EndReason::Settled)
        } else if o.t - first >= SETTLE_TIMEOUT_S - T_EPS {
            Some(EndReason::SettleTimeout)
        } else {
            None
        }
    }

    pub fn first_contact_t(&self) -> Option<f64> {
        self.first_contact_t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;
    use sim_models::vehicle::VehicleConfig;
    use std::path::Path;

    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vehicles/booster.toml");

    fn vehicle() -> VehicleConfig {
        VehicleConfig::load(Path::new(PATH)).unwrap()
    }

    fn obs(t: f64) -> ContactObs {
        ContactObs {
            t,
            contact: true,
            leg_overload: false,
            structural_impact: false,
            probe_contact: false,
            tilt_deg: 1.0,
            speed_mps: 0.0,
            rate_deg_s: 0.0,
            engine_off: true,
        }
    }

    fn monitor() -> ContactMonitor {
        ContactMonitor::new(0.1)
    }

    #[test]
    fn no_end_before_first_contact() {
        let mut m = monitor();
        for k in 0..=5 {
            let o = ContactObs {
                contact: false,
                tilt_deg: 80.0,
                ..obs(f64::from(k))
            };
            assert_eq!(m.update(&o), None, "t = {k}");
        }
        assert_eq!(m.first_contact_t(), None);
    }

    #[test]
    fn settles_only_after_one_second_still() {
        let mut m = monitor();
        assert_eq!(m.update(&obs(10.0)), None);
        assert_eq!(m.first_contact_t(), Some(10.0));
        assert_eq!(m.update(&obs(10.5)), None);
        assert_eq!(m.update(&obs(10.999)), None);
        assert_eq!(m.update(&obs(11.0)), Some(EndReason::Settled));
    }

    #[test]
    fn motion_restarts_the_settle_clock() {
        // 1 kHz samples: still from 10.0 to 10.499, moving at 10.5, still
        // again from 10.501: settled one second after the restart (11.501),
        // not one second after the first still sample (11.0).
        let mut m = monitor();
        let at = |k: u32| 10.0 + f64::from(k) * 1e-3;
        for k in 0..500 {
            assert_eq!(m.update(&obs(at(k))), None, "t = {}", at(k));
        }
        let moving = ContactObs {
            speed_mps: 0.06,
            ..obs(at(500))
        };
        assert_eq!(m.update(&moving), None);
        for k in 501..1501 {
            assert_eq!(m.update(&obs(at(k))), None, "t = {}", at(k));
        }
        assert_eq!(m.update(&obs(at(1501))), Some(EndReason::Settled));
        // A rate at the threshold restarts it too.
        let mut m = monitor();
        assert_eq!(m.update(&obs(10.0)), None);
        let spinning = ContactObs {
            rate_deg_s: 0.5,
            ..obs(10.5)
        };
        assert_eq!(m.update(&spinning), None);
        assert_eq!(m.update(&obs(10.6)), None);
        assert_eq!(m.update(&obs(11.5)), None);
        assert_eq!(m.update(&obs(11.6)), Some(EndReason::Settled));
    }

    #[test]
    fn engine_on_never_settles() {
        let mut m = monitor();
        let on = |t| ContactObs {
            engine_off: false,
            ..obs(t)
        };
        for k in 0..=1400 {
            let t = 10.0 + f64::from(k) * 0.01;
            assert_eq!(m.update(&on(t)), None, "t = {t}");
        }
        assert_eq!(m.update(&on(24.999)), None);
        assert_eq!(m.update(&on(25.0)), Some(EndReason::SettleTimeout));
    }

    #[test]
    fn priorities() {
        let all = ContactObs {
            leg_overload: true,
            structural_impact: true,
            tilt_deg: 40.0,
            ..obs(1.0)
        };
        assert_eq!(monitor().update(&all), Some(EndReason::LegFailure));
        let impact = ContactObs {
            structural_impact: true,
            tilt_deg: 40.0,
            ..obs(1.0)
        };
        assert_eq!(monitor().update(&impact), Some(EndReason::StructuralImpact));
        let tipped = ContactObs {
            tilt_deg: 30.01,
            ..obs(1.0)
        };
        assert_eq!(monitor().update(&tipped), Some(EndReason::TippedOver));
        let edge = ContactObs {
            tilt_deg: 30.0,
            ..obs(1.0)
        };
        assert_eq!(monitor().update(&edge), None);
        // Tipping beats settling in the same sample.
        let mut m = monitor();
        assert_eq!(m.update(&obs(1.0)), None);
        assert_eq!(m.update(&tipped_at(2.0)), Some(EndReason::TippedOver));
    }

    fn tipped_at(t: f64) -> ContactObs {
        ContactObs {
            tilt_deg: 31.0,
            ..obs(t)
        }
    }

    #[test]
    fn nan_tilt_is_tipped_over() {
        let o = ContactObs {
            tilt_deg: f64::NAN,
            ..obs(1.0)
        };
        assert_eq!(monitor().update(&o), Some(EndReason::TippedOver));
    }

    #[test]
    fn long_probe_contact_is_structural() {
        let mut m = monitor();
        let probe = |t| ContactObs {
            probe_contact: true,
            ..obs(t)
        };
        assert_eq!(m.update(&probe(10.0)), None);
        assert_eq!(m.update(&probe(10.05)), None);
        assert_eq!(m.update(&probe(10.1)), None);
        assert_eq!(m.update(&probe(10.101)), Some(EndReason::StructuralImpact));
        // A break in the probe contact restarts the clock.
        let mut m = monitor();
        assert_eq!(m.update(&probe(10.0)), None);
        assert_eq!(m.update(&obs(10.05)), None);
        assert_eq!(m.update(&probe(10.06)), None);
        assert_eq!(m.update(&probe(10.101)), None);
    }

    /// Upright state at latitude 0, longitude 0 with the CG `h` above the
    /// sphere, moving with the Earth (ground-relative rest) plus `v_up` along
    /// the local vertical.
    fn upright(h: f64, v_up: f64) -> RigidBodyState {
        let pos = Vector3::new(RE + h, 0.0, 0.0);
        let omega = Vector3::new(0.0, 0.0, OMEGA_EARTH);
        RigidBodyState {
            pos_i: pos,
            vel_i: omega.cross(&pos) + Vector3::x() * v_up,
            // Body +x along the local vertical (ECI +x).
            att_ib: UnitQuaternion::identity(),
            // Identity attitude: body axes = ECI axes, rotating with the Earth.
            omega_b: omega,
            prop_mass: 0.0,
        }
    }

    /// CG altitude that puts every deployed foot `depth` m below the ground.
    fn h_for_feet_depth(gear: &LandingGear, cg_x: f64, depth: f64) -> f64 {
        let f = gear.foot_body(0, 1.0);
        let below_cg = cg_x - f.x;
        let lateral2 = f.y * f.y + f.z * f.z;
        below_cg + ((RE - depth).powi(2) - lateral2).sqrt() - RE
    }

    fn locked() -> GearSnapshot {
        GearSnapshot {
            pos: 1.0,
            locked: true,
            failed: [false; LEGS],
        }
    }

    #[test]
    fn upright_symmetric_feet_give_vertical_force_and_no_torque() {
        let v = vehicle();
        let gear = v.landing_gear();
        let cg_x = v.mass_model().properties(0.0).cg_x;
        let s = upright(h_for_feet_depth(&gear, cg_x, 0.05), 0.0);
        let f = feet_loads(&s, cg_x, &gear, &locked());
        let want = 4.0 * 6.0e5 * 0.05;
        assert!(((f.force_b.x - want) / want).abs() < 1e-6, "{}", f.force_b);
        assert!(
            f.force_b.y.abs() < 1e-6 && f.force_b.z.abs() < 1e-6,
            "{}",
            f.force_b
        );
        assert!(f.torque_b.norm() < 1e-3, "{}", f.torque_b);
        for i in 0..LEGS {
            assert!(
                (f.normal_n[i] - 3.0e4).abs() < 3.0e4 * 1e-6,
                "{:?}",
                f.normal_n
            );
            assert!((f.stroke_m[i] - 0.05).abs() < 1e-7, "{:?}", f.stroke_m);
            assert!((f.altitude_m[i] + 0.05).abs() < 1e-7, "{:?}", f.altitude_m);
        }
    }

    #[test]
    fn unlocked_or_failed_legs_do_not_push() {
        let v = vehicle();
        let gear = v.landing_gear();
        let cg_x = v.mass_model().properties(0.0).cg_x;
        let s = upright(h_for_feet_depth(&gear, cg_x, 0.05), 0.0);
        let unlocked = GearSnapshot {
            locked: false,
            ..locked()
        };
        let f = feet_loads(&s, cg_x, &gear, &unlocked);
        assert_eq!(f.force_b, Vector3::zeros());
        assert_eq!(f.torque_b, Vector3::zeros());
        assert_eq!((f.normal_n, f.stroke_m), ([0.0; LEGS], [0.0; LEGS]));
        // The feet are still reported where they are.
        assert!(f.altitude_m.iter().all(|a| (a + 0.05).abs() < 1e-7));
        let mut failed = locked();
        failed.failed[0] = true;
        let f = feet_loads(&s, cg_x, &gear, &failed);
        assert_eq!(f.normal_n[0], 0.0);
        assert_eq!(f.stroke_m[0], 0.0);
        assert!(f.normal_n[1..].iter().all(|&n| n > 2.9e4));
    }

    #[test]
    fn probe_check_reports_closing_speed() {
        let v = vehicle();
        let cg_x = v.mass_model().properties(0.0).cg_x;
        let s = upright(cg_x - 0.01, -2.0);
        let p = probe_check(&s, cg_x, &[Vector3::zeros()]);
        assert!(p.in_contact);
        assert!((p.max_closing_speed_mps - 2.0).abs() < 1e-9, "{p:?}");
        assert!((p.min_altitude_m + 0.01).abs() < 1e-7, "{p:?}");
        // Above the ground: no contact, closing speed 0.
        let s = upright(cg_x + 0.01, -2.0);
        let p = probe_check(&s, cg_x, &[Vector3::zeros()]);
        assert!(!p.in_contact && p.max_closing_speed_mps == 0.0, "{p:?}");
        assert!((p.min_altitude_m - 0.01).abs() < 1e-7);
    }

    #[test]
    fn tilt_and_ground_rates_of_an_upright_vehicle_at_rest() {
        let s = upright(20.0, 0.0);
        assert!(tilt_deg(&s) < 1e-9);
        assert!(ground_speed(&s) < 1e-9);
        assert!(ground_rate_deg_s(&s) < 1e-12);
        let mut nan = s;
        nan.pos_i.x = f64::NAN;
        assert!(tilt_deg(&nan).is_nan());
    }

    #[test]
    fn substeps_bound_the_friction_roll_mode() {
        let v = vehicle();
        let lambda = friction_roll_lambda_max(&v.landing_gear, v.mass.dry_inertia[0]);
        let want = 4.0 * 0.6 * 3.4e5 * 81.0 / (0.05 * 6.0e4);
        assert!(((lambda - want) / want).abs() < 1e-9, "{lambda} vs {want}");
        assert!((lambda - 2.2032e4).abs() < 1e-6, "{lambda}");
        assert_eq!(contact_substeps(1e-3, lambda), 18);
        assert!(1e-3 / 18.0 * lambda <= CONTACT_RK4_Z);
        assert_eq!(contact_substeps(1e-4, lambda), 2);
        assert_eq!(contact_substeps(1e-3, 0.0), 1);
        assert_eq!(contact_substeps(1e-3, f64::NAN), 1);
        assert_eq!(contact_substeps(f64::NAN, lambda), 1);
        assert_eq!(contact_substeps(-1e-3, lambda), 1);
        // The reason: without sub-stepping the static-load roll mode is
        // already beyond the RK4 real-axis limit at 1 kHz.
        let c_t = 0.6 * 22_200.0 * 9.81 / 4.0 / 0.05;
        assert!(1e-3 * 4.0 * c_t * 81.0 / 6.0e4 > 2.785);
    }
}
