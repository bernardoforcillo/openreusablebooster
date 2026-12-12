//! RTLS arc predictor in pad ENU (steered entry burn, glide) and reach.
//!
//! A fixed-step RK4 integration of the point-mass arc from the current state to
//! the ground, with the models the FSW flies by: gravity with J2 and the
//! centrifugal term, Coriolis, the US76 atmosphere with its tail, the axial
//! drag `ca0(M)` plus the grid-fin drag, an optional entry burn (the flown
//! rule, optionally steered towards a direction) and an optional glide. Fixed
//! step sizes and iteration caps keep it deterministic and bounded.

use crate::config::VehicleParams;
use crate::env::{Atmo, PadFrame, RE, atmosphere};
use crate::guidance::drag::fin_drag_area;
use crate::guidance::entry::heat_proxy;
use crate::guidance::{normal_to, tilt_lift_coeff};
use crate::math::Vec3;
use crate::rtls_consts::{
    ENTRY_START_ALT_M, ENTRY_THROTTLE, ENTRY_V_FLOOR_MPS, GLIDE_COEFF_MIN, LAND_LAT_REACH_M,
    PRED_DT_HIGH_S, PRED_DT_LOW_S, PRED_DT_MID_S, PRED_HIGH_ALT_M, PRED_LOW_ALT_M, Q_AERO_PA,
    REACH_MARGIN,
};
pub use crate::rtls_consts::{MAX_PRED_STEPS, T_PRED_MAX_S};

/// Number of engines of the flown entry burn (`ENGINES_THREE`).
const ENTRY_ENGINES: u32 = 3;

/// State the arc starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcState {
    /// Position in pad ENU, m.
    pub pos: Vec3,
    /// Ground-relative velocity in pad ENU, m/s.
    pub vel: Vec3,
    /// Mass, kg (the propellant is `mass − dry_mass`).
    pub mass: f64,
}

/// Entry-burn model of the prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryModel {
    /// The burn starts once descending at or below this altitude, m.
    pub start_alt_m: f64,
    /// The burn stops when the speed drops to this, m/s.
    pub stop_speed_mps: f64,
    /// Lit engines.
    pub n_engines: u32,
    /// Throttle of the lit engines.
    pub throttle: f64,
    /// Steering of the thrust away from `−v̂`, rad.
    pub steer_rad: f64,
    /// Horizontal direction (E, N) the thrust is steered towards.
    pub steer_dir_en: [f64; 2],
}

impl EntryModel {
    /// Exactly the flown rule: `ENTRY_START_ALT_M`, `ENTRY_V_FLOOR_MPS`, 3
    /// engines, `ENTRY_THROTTLE`, no steer.
    pub const fn flown() -> Self {
        EntryModel {
            start_alt_m: ENTRY_START_ALT_M,
            stop_speed_mps: ENTRY_V_FLOOR_MPS,
            n_engines: ENTRY_ENGINES,
            throttle: ENTRY_THROTTLE,
            steer_rad: 0.0,
            steer_dir_en: [0.0, 0.0],
        }
    }

    /// The same burn with the thrust steered by `steer_rad` towards `dir_en`.
    pub fn steered(self, steer_rad: f64, dir_en: [f64; 2]) -> Self {
        EntryModel {
            steer_rad,
            steer_dir_en: dir_en,
            ..self
        }
    }
}

/// Glide model of the prediction (engines off).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlideModel {
    /// Glide angle (body tilt away from `−v̂`), rad.
    pub delta_rad: f64,
    /// Horizontal direction (E, N) of the glide.
    pub dir_en: [f64; 2],
    /// The glide stops at this altitude, m.
    pub min_alt_m: f64,
}

/// Options of the prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcOptions {
    /// With the atmosphere (drag, lift, ambient pressure); vacuum otherwise.
    pub atmosphere: bool,
    /// Drag factor, applied to the total drag model.
    pub k_cal: f64,
    /// Grid-fin deploy fraction (fin drag area `fin_deploy·4·A_fin`).
    pub fin_deploy: f64,
    /// Entry burn ahead, if any.
    pub entry: Option<EntryModel>,
    /// Glide, if any.
    pub glide: Option<GlideModel>,
}

/// Outcome of the prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcPrediction {
    /// The prediction reached the ground with finite values within the caps.
    pub ok: bool,
    /// Impact point (E, N) in pad ENU, m; NaN when `!ok`.
    pub impact_en: [f64; 2],
    /// Time to impact, s; NaN when `!ok`.
    pub t_impact: f64,
    /// Highest altitude of the arc, m.
    pub apogee_m: f64,
    /// Peak dynamic pressure, Pa.
    pub q_peak_pa: f64,
    /// Peak heating proxy (`heat_proxy`), W/m^2.
    pub heat_peak_w_m2: f64,
    /// Propellant of the entry burn, kg.
    pub entry_prop_kg: f64,
    /// Velocity change of the entry burn (thrust only), m/s.
    pub entry_dv_mps: f64,
    /// RK4 steps taken.
    pub steps: u32,
}

/// `REACH_MARGIN·(shift_m + LAND_LAT_REACH_M)`: the reach counted from the
/// impact shift of a reach prediction, m.
pub fn reach_m(shift_m: f64) -> f64 {
    REACH_MARGIN * (shift_m + LAND_LAT_REACH_M)
}

/// Iteration caps of one prediction.
#[derive(Clone, Copy, Debug)]
struct Limits {
    max_steps: u32,
    t_max: f64,
}

const LIMITS: Limits = Limits {
    max_steps: MAX_PRED_STEPS,
    t_max: T_PRED_MAX_S,
};

/// One point of the predicted arc (start of each step, and the impact).
#[derive(Clone, Copy, Debug)]
struct ArcSample {
    /// Altitude, m.
    h: f64,
    /// Speed, m/s.
    speed: f64,
}

/// Integrated state: position, velocity, mass and the entry-burn velocity
/// change.
#[derive(Clone, Copy, Debug)]
struct Y {
    pos: Vec3,
    vel: Vec3,
    mass: f64,
    dv: f64,
}

impl Y {
    fn add(self, d: Y, k: f64) -> Y {
        Y {
            pos: self.pos + d.pos.scale(k),
            vel: self.vel + d.vel.scale(k),
            mass: self.mass + k * d.mass,
            dv: self.dv + k * d.dv,
        }
    }

    /// `self + (other − self)·f`.
    fn lerp(self, other: Y, f: f64) -> Y {
        Y {
            pos: self.pos + (other.pos - self.pos).scale(f),
            vel: self.vel + (other.vel - self.vel).scale(f),
            mass: self.mass + f * (other.mass - self.mass),
            dv: self.dv + f * (other.dv - self.dv),
        }
    }

    fn finite(&self) -> bool {
        let f = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        f(self.pos) && f(self.vel) && self.mass.is_finite() && self.dv.is_finite()
    }
}

/// Entry-burn phase within the prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Burn {
    Ahead,
    Burning,
    Done,
}

/// Fixed context of one prediction.
struct Ctx<'a> {
    p: &'a VehicleParams,
    pad: &'a PadFrame,
    o: &'a ArcOptions,
    /// Earth rate in ENU.
    w: Vec3,
    /// Fin drag area at the options' deploy fraction, m^2.
    fin_area: f64,
}

impl Ctx<'_> {
    fn atmo(&self, h: f64) -> Option<Atmo> {
        if self.o.atmosphere {
            Some(atmosphere(h))
        } else {
            None
        }
    }

    /// Derivative of the state; `burning` is fixed over a step.
    fn deriv(&self, y: &Y, burning: bool) -> Y {
        let (p, o) = (self.p, self.o);
        let h = self.pad.altitude(y.pos);
        let m = y.mass;
        let mut acc = self.pad.gravity_enu(y.pos) - self.w.cross(y.vel).scale(2.0);
        let speed = y.vel.norm();
        let v_hat = if speed > 0.0 {
            y.vel.scale(1.0 / speed)
        } else {
            Vec3::ZERO
        };
        let atmo = self.atmo(h);
        // Dynamic pressure, and the lateral acceleration per radian of body
        // tilt away from −v̂, away from the tilt (body normal force net of
        // the fin trim, minus the axial force tilted with the body); it is
        // negative where the axial force wins.
        let (mut q, mut coeff, mut lift_per_rad) = (0.0, 0.0, 0.0);
        if let Some(a) = &atmo
            && speed > 0.0
        {
            q = 0.5 * a.density * speed * speed;
            let mach = speed / a.speed_of_sound;
            let ca_total = o.k_cal * (p.ca0_at(mach) + self.fin_area / p.ref_area);
            acc = acc - v_hat.scale(ca_total * q * p.ref_area / m);
            let eta = p.fin_trim_eta(p.mass_props(m - p.dry_mass).cg_x);
            coeff = tilt_lift_coeff(p.cn_slope_180, ca_total, eta);
            lift_per_rad = q * p.ref_area * coeff / m;
        }
        let mut d = Y {
            pos: y.vel,
            vel: Vec3::ZERO,
            mass: 0.0,
            dv: 0.0,
        };
        if burning && let Some(e) = &o.entry {
            let p_amb = atmo.map_or(0.0, |a| a.pressure);
            let thrust = p.thrust_set(e.throttle, p_amb, e.n_engines);
            let l = normal_to(v_hat, e.steer_dir_en);
            let eps = if l == Vec3::ZERO { 0.0 } else { e.steer_rad };
            // Thrust along −v̂ rotated by eps towards l; the body tilts the same
            // way and the net aero force pushes the other way (towards l when
            // the axial force wins).
            let dir = (-v_hat).scale(libm::cos(eps)) + l.scale(libm::sin(eps));
            acc = acc + dir.scale(thrust / m) - l.scale(lift_per_rad * eps);
            d.mass = -p.mdot_set(e.throttle, e.n_engines);
            d.dv = thrust / m;
        } else if let Some(g) = &o.glide
            && q >= Q_AERO_PA
            && h > g.min_alt_m
            && libm::fabs(coeff) > GLIDE_COEFF_MIN
        {
            // The glide tilts whichever way pushes along dir_en.
            let l = normal_to(v_hat, g.dir_en);
            acc = acc + l.scale(libm::fabs(lift_per_rad) * g.delta_rad);
        }
        d.vel = acc;
        d
    }

    fn rk4(&self, y: &Y, dt: f64, burning: bool) -> Y {
        let k1 = self.deriv(y, burning);
        let k2 = self.deriv(&y.add(k1, 0.5 * dt), burning);
        let k3 = self.deriv(&y.add(k2, 0.5 * dt), burning);
        let k4 = self.deriv(&y.add(k3, dt), burning);
        let sum = k1.add(k2, 2.0).add(k3, 2.0).add(k4, 1.0);
        y.add(sum, dt / 6.0)
    }
}

/// Step size by altitude band.
fn step_for(h: f64) -> f64 {
    if h > PRED_HIGH_ALT_M {
        PRED_DT_HIGH_S
    } else if h > PRED_LOW_ALT_M {
        PRED_DT_MID_S
    } else {
        PRED_DT_LOW_S
    }
}

/// Radial (local up) velocity of an ENU state on the sphere of radius `RE`,
/// m/s: the pad origin is at `RE` along `U`.
fn radial_speed(y: &Y) -> f64 {
    let r = y.pos + Vec3::new(0.0, 0.0, RE);
    y.vel.dot(r.normalized())
}

/// Predicts the arc from `s` to the ground.
///
/// RK4 in pad ENU: `gravity_enu` (J2 and the centrifugal term
/// `−W×(W×r)`), Coriolis `−2W×v`, drag `k_cal·(ca0(M)·S + fin_deploy·4·A_fin)·q`
/// along `−v`; entry burn (if any) once descending at or below `start_alt`
/// until `|v| <= stop_speed` (mass from `mdot_set`), thrust along `−v` rotated
/// by `steer_rad` towards `steer_dir_en`, with the opposing aero force
/// `q·S·(eta·cn_slope_180 − ca_total)·steer_rad` ([`tilt_lift_coeff`]);
/// glide (if any, engines off, `q >= Q_AERO_PA`, `h > min_alt_m`): lateral
/// aero acceleration `q·S·|eta·cn_slope_180 − ca_total|·delta/m` along
/// `dir_en` (projected normal to `v`; the glide law picks the tilt side),
/// `eta = fin_trim_eta(cg)`. A glide whose coefficient is not above
/// `GLIDE_COEFF_MIN` in magnitude is not flown (as `glide_attitude`). Step 2.0 / 0.5 / 0.25 s by
/// altitude band (at the start of each step); the last step is cut at
/// `h = 0` by linear interpolation. The burn phase is fixed over a step: it
/// starts and stops at step boundaries, and it stops when the propellant
/// left is less than one step's flow.
///
/// `ok = false` (with a NaN impact and time) on a non-finite value, after
/// `MAX_PRED_STEPS` steps or at `T_PRED_MAX_S`. The peaks and the apogee are
/// taken at the start of every step and at the impact.
pub fn predict_arc(
    p: &VehicleParams,
    pad: &PadFrame,
    s: &ArcState,
    o: &ArcOptions,
) -> ArcPrediction {
    predict_arc_with(p, pad, s, o, LIMITS, &mut |_| {})
}

/// [`predict_arc`] with explicit caps, calling `observe` at every sample.
fn predict_arc_with<F: FnMut(&ArcSample)>(
    p: &VehicleParams,
    pad: &PadFrame,
    s: &ArcState,
    o: &ArcOptions,
    lim: Limits,
    observe: &mut F,
) -> ArcPrediction {
    let ctx = Ctx {
        p,
        pad,
        o,
        w: pad.earth_rate_enu(),
        fin_area: fin_drag_area(p, o.fin_deploy),
    };
    let mut out = ArcPrediction {
        ok: false,
        impact_en: [f64::NAN, f64::NAN],
        t_impact: f64::NAN,
        apogee_m: f64::NAN,
        q_peak_pa: 0.0,
        heat_peak_w_m2: 0.0,
        entry_prop_kg: 0.0,
        entry_dv_mps: 0.0,
        steps: 0,
    };
    // Records a sample (apogee and peaks) and returns its altitude.
    let mut track = |y: &Y, out: &mut ArcPrediction| {
        let smp = ArcSample {
            h: pad.altitude(y.pos),
            speed: y.vel.norm(),
        };
        observe(&smp);
        if out.apogee_m.is_nan() || smp.h > out.apogee_m {
            out.apogee_m = smp.h;
        }
        if let Some(a) = ctx.atmo(smp.h) {
            let q = 0.5 * a.density * smp.speed * smp.speed;
            if q > out.q_peak_pa {
                out.q_peak_pa = q;
            }
            let heat = heat_proxy(a.density, smp.speed);
            if heat > out.heat_peak_w_m2 {
                out.heat_peak_w_m2 = heat;
            }
        }
        smp.h
    };
    let mut y = Y {
        pos: s.pos,
        vel: s.vel,
        mass: s.mass,
        dv: 0.0,
    };
    if !y.finite() {
        return out;
    }
    let mut h = track(&y, &mut out);
    if h <= 0.0 {
        out.ok = true;
        out.impact_en = [y.pos.x, y.pos.y];
        out.t_impact = 0.0;
        return out;
    }
    let mut burn = if o.entry.is_some() {
        Burn::Ahead
    } else {
        Burn::Done
    };
    let mut t = 0.0;
    while out.steps < lim.max_steps && t < lim.t_max {
        let dt = step_for(h);
        if let Some(e) = &o.entry {
            if burn == Burn::Ahead && radial_speed(&y) < 0.0 && h <= e.start_alt_m {
                burn = Burn::Burning;
            }
            // NaN-safe: a comparison with NaN stops the burn.
            let fast = y.vel.norm() > e.stop_speed_mps;
            let fuelled = y.mass - p.dry_mass >= p.mdot_set(e.throttle, e.n_engines) * dt;
            if burn == Burn::Burning && (!fast || !fuelled) {
                burn = Burn::Done;
            }
        }
        let next = ctx.rk4(&y, dt, burn == Burn::Burning);
        out.steps += 1;
        let h_next = pad.altitude(next.pos);
        if !next.finite() || !h_next.is_finite() {
            return out;
        }
        if h_next <= 0.0 {
            // Cut the last step at the ground.
            let f = h / (h - h_next);
            let hit = y.lerp(next, f);
            track(&hit, &mut out);
            out.ok = true;
            out.impact_en = [hit.pos.x, hit.pos.y];
            out.t_impact = t + f * dt;
            out.entry_prop_kg = s.mass - hit.mass;
            out.entry_dv_mps = hit.dv;
            return out;
        }
        y = next;
        t += dt;
        out.entry_prop_kg = s.mass - y.mass;
        out.entry_dv_mps = y.dv;
        h = track(&y, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;
    use crate::rtls_consts::{ENTRY_STEER_MAX_RAD, GLIDE_DELTA_MAX_RAD, REACH_GLIDE_MIN_ALT_M};

    const DEG: f64 = core::f64::consts::PI / 180.0;

    fn pad() -> PadFrame {
        PadFrame::new(28.5 * DEG, -80.6 * DEG)
    }

    fn vacuum() -> ArcOptions {
        ArcOptions {
            atmosphere: false,
            k_cal: 1.0,
            fin_deploy: 0.0,
            entry: None,
            glide: None,
        }
    }

    fn air() -> ArcOptions {
        ArcOptions {
            atmosphere: true,
            k_cal: 1.0,
            fin_deploy: 1.0,
            entry: None,
            glide: None,
        }
    }

    fn state(pos: [f64; 3], vel: [f64; 3], mass: f64) -> ArcState {
        ArcState {
            pos: Vec3::from_array(pos),
            vel: Vec3::from_array(vel),
            mass,
        }
    }

    /// Fine-step RK4 reference of the vacuum dynamics (gravity_enu and
    /// Coriolis), cut at h = 0 by linear interpolation: (impact E, N, time).
    fn reference(pad: &PadFrame, s: &ArcState, dt: f64) -> (f64, f64, f64) {
        let w = pad.earth_rate_enu();
        let f = |v: Vec3, r: Vec3| pad.gravity_enu(r) - w.cross(v).scale(2.0);
        let (mut r, mut v, mut t) = (s.pos, s.vel, 0.0);
        let mut h = pad.altitude(r);
        loop {
            let k1v = f(v, r);
            let k1r = v;
            let k2v = f(v + k1v.scale(0.5 * dt), r + k1r.scale(0.5 * dt));
            let k2r = v + k1v.scale(0.5 * dt);
            let k3v = f(v + k2v.scale(0.5 * dt), r + k2r.scale(0.5 * dt));
            let k3r = v + k2v.scale(0.5 * dt);
            let k4v = f(v + k3v.scale(dt), r + k3r.scale(dt));
            let k4r = v + k3v.scale(dt);
            let rn = r + (k1r + k2r.scale(2.0) + k3r.scale(2.0) + k4r).scale(dt / 6.0);
            let vn = v + (k1v + k2v.scale(2.0) + k3v.scale(2.0) + k4v).scale(dt / 6.0);
            let hn = pad.altitude(rn);
            if hn <= 0.0 {
                let k = h / (h - hn);
                let hit = r + (rn - r).scale(k);
                return (hit.x, hit.y, t + k * dt);
            }
            (r, v, t, h) = (rn, vn, t + dt, hn);
        }
    }

    #[test]
    fn predictor_matches_fine_step_reference() {
        let p = booster();
        let pad = pad();
        for s in [
            state([0.0, 0.0, 1000.0], [0.0, 0.0, 0.0], 30e3),
            state([0.0, 0.0, 10_000.0], [100.0, 0.0, 0.0], 30e3),
        ] {
            let r = predict_arc(&p, &pad, &s, &vacuum());
            let (e, n, t) = reference(&pad, &s, 1e-3);
            assert!(r.ok);
            let miss = libm::hypot(r.impact_en[0] - e, r.impact_en[1] - n);
            assert!(miss <= 0.05, "{miss} m");
            assert!((r.t_impact - t).abs() <= 1e-3, "{} vs {t}", r.t_impact);
            assert_eq!((r.q_peak_pa, r.heat_peak_w_m2), (0.0, 0.0));
        }
    }

    #[test]
    fn vacuum_drop_shows_coriolis_east_shift() {
        let p = booster();
        let s = state([0.0, 0.0, 1000.0], [0.0; 3], 30e3);
        let r = predict_arc(&p, &pad(), &s, &vacuum());
        assert!(r.ok);
        assert!((r.t_impact - 14.29).abs() < 0.05, "{}", r.t_impact);
        assert!((r.impact_en[0] - 0.61).abs() < 0.1, "{}", r.impact_en[0]);
        // On the sphere the apparent gravity is not radial: the J2 term and
        // the centrifugal term both pull towards the equator, about
        // 0.0276 m/s^2 at 28.5 deg, so 0.5·0.0276·14.29^2 = 2.82 m south
        // (the simulator has the same models).
        let south = 0.5 * 0.0276 * r.t_impact * r.t_impact;
        assert!((r.impact_en[1] + south).abs() < 0.1, "{}", r.impact_en[1]);
        assert!((r.apogee_m - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn flown_entry_model_matches_the_flown_rule() {
        let f = EntryModel::flown();
        assert_eq!(f.stop_speed_mps, ENTRY_V_FLOOR_MPS);
        assert_eq!(f.throttle, ENTRY_THROTTLE);
        assert_eq!(f.n_engines, 3);
        assert_eq!(f.start_alt_m, ENTRY_START_ALT_M);
        assert_eq!(f.steer_rad, 0.0);
        let s = f.steered(0.1, [0.0, 1.0]);
        assert_eq!((s.steer_rad, s.steer_dir_en), (0.1, [0.0, 1.0]));
        let back = EntryModel {
            steer_rad: 0.0,
            steer_dir_en: [0.0, 0.0],
            ..s
        };
        assert_eq!(back, f);
    }

    #[test]
    fn entry_model_cuts_speed_and_q() {
        let p = booster();
        let pad = pad();
        let s = state([0.0, 0.0, 100_000.0], [0.0, 0.0, -1300.0], 40.2e3);
        let free = predict_arc(&p, &pad, &s, &air());
        let entry = ArcOptions {
            entry: Some(EntryModel::flown()),
            ..air()
        };
        let burn = predict_arc(&p, &pad, &s, &entry);
        assert!(free.ok && burn.ok);
        assert!(burn.entry_dv_mps > 400.0, "{}", burn.entry_dv_mps);
        assert!(burn.entry_prop_kg > 0.0, "{}", burn.entry_prop_kg);
        assert!(
            burn.q_peak_pa < free.q_peak_pa,
            "{} vs {}",
            burn.q_peak_pa,
            free.q_peak_pa
        );
        assert!(burn.heat_peak_w_m2 < free.heat_peak_w_m2);
        assert_eq!((free.entry_dv_mps, free.entry_prop_kg), (0.0, 0.0));
    }

    #[test]
    fn steered_entry_shifts_the_impact() {
        let p = booster();
        let pad = pad();
        let s = state([0.0, 0.0, 60_000.0], [-300.0, 0.0, -1250.0], 40.2e3);
        let run = |steer: f64| {
            let o = ArcOptions {
                entry: Some(EntryModel::flown().steered(steer, [0.0, 1.0])),
                ..air()
            };
            let r = predict_arc(&p, &pad, &s, &o);
            assert!(r.ok);
            r.impact_en
        };
        let base = run(0.0);
        let six = run(ENTRY_STEER_MAX_RAD);
        let three = run(3.0 * DEG);
        let shift6 = six[1] - base[1];
        let shift3 = three[1] - base[1];
        assert!((2000.0..=3200.0).contains(&shift6), "{shift6}");
        let ratio = shift3 / shift6;
        assert!((0.45..=0.55).contains(&ratio), "{ratio}");
        let along = six[0] - base[0];
        assert!(along.abs() < 0.1 * shift6, "{along}");
    }

    #[test]
    fn glide_shift_from_10km_is_small() {
        let p = booster();
        let pad = pad();
        let s = state([0.0, 0.0, 10_000.0], [0.0, 0.0, -300.0], 29e3);
        let free = predict_arc(&p, &pad, &s, &air());
        let o = ArcOptions {
            glide: Some(GlideModel {
                delta_rad: GLIDE_DELTA_MAX_RAD,
                dir_en: [0.0, 1.0],
                min_alt_m: 1800.0,
            }),
            ..air()
        };
        let glide = predict_arc(&p, &pad, &s, &o);
        assert!(free.ok && glide.ok);
        let shift = glide.impact_en[1] - free.impact_en[1];
        // With the axial force tilted along the body
        // (`q S (eta cn - ca)`, about +0.4/rad subsonic and -0.5/rad
        // transonic) the glide moves the impact by about 105 m; the earlier
        // `eta q S (cn - ca)` model gave the 245-417 m of probe glide2.rs.
        assert!((60.0..=160.0).contains(&shift), "{shift}");
        assert!((glide.impact_en[0] - free.impact_en[0]).abs() < 0.1 * shift);
    }

    #[test]
    fn reach_formula() {
        assert_eq!(reach_m(2000.0), 0.5 * (2000.0 + 300.0));
        assert_eq!(reach_m(2000.0), 1150.0);
    }

    #[test]
    fn q_and_heat_peaks_are_tracked() {
        let p = booster();
        let pad = pad();
        let s = state([0.0, 0.0, 70_000.0], [-200.0, 50.0, -1400.0], 38e3);
        let o = ArcOptions {
            entry: Some(EntryModel::flown()),
            ..air()
        };
        let (mut q_max, mut heat_max, mut h_max, mut n) = (0.0f64, 0.0f64, f64::NEG_INFINITY, 0u32);
        let r = predict_arc_with(&p, &pad, &s, &o, LIMITS, &mut |smp: &ArcSample| {
            let a = atmosphere(smp.h);
            q_max = q_max.max(0.5 * a.density * smp.speed * smp.speed);
            heat_max = heat_max.max(heat_proxy(a.density, smp.speed));
            h_max = h_max.max(smp.h);
            n += 1;
        });
        assert!(r.ok);
        // One sample at the start of every step, plus the impact.
        assert_eq!(n, r.steps + 1);
        assert_eq!(r.q_peak_pa, q_max);
        assert_eq!(r.heat_peak_w_m2, heat_max);
        assert_eq!(r.apogee_m, h_max);
        assert!(r.q_peak_pa > 1e4 && r.heat_peak_w_m2 > 1e4);
        assert_eq!(r, predict_arc(&p, &pad, &s, &o));
    }

    #[test]
    fn prediction_failure_is_flagged() {
        let p = booster();
        let pad = pad();
        let nan = state([f64::NAN, 0.0, 5000.0], [0.0; 3], 30e3);
        let r = predict_arc(&p, &pad, &nan, &air());
        assert!(!r.ok && r.impact_en[0].is_nan() && r.t_impact.is_nan());
        let nan_v = state([0.0, 0.0, 5000.0], [0.0, f64::NAN, 0.0], 30e3);
        assert!(!predict_arc(&p, &pad, &nan_v, &air()).ok);
        let nan_m = state([0.0, 0.0, 5000.0], [0.0; 3], f64::NAN);
        assert!(!predict_arc(&p, &pad, &nan_m, &air()).ok);

        // The step cap: a fall forced past the cap stops at the cap.
        let s = state([0.0, 0.0, 50_000.0], [0.0; 3], 30e3);
        let capped = Limits {
            max_steps: 20,
            t_max: 1e9,
        };
        let r = predict_arc_with(&p, &pad, &s, &air(), capped, &mut |_| {});
        assert!(!r.ok && r.steps == 20 && r.impact_en[1].is_nan());
        // The time cap: a tiny horizon (two 0.5 s steps).
        let short = Limits {
            max_steps: MAX_PRED_STEPS,
            t_max: 1.0,
        };
        let r = predict_arc_with(&p, &pad, &s, &air(), short, &mut |_| {});
        assert!(!r.ok && r.steps == 2, "{}", r.steps);
        // The real caps: an escape trajectory never comes down.
        let up = state([0.0, 0.0, 200_000.0], [0.0, 0.0, 12_000.0], 30e3);
        let r = predict_arc(&p, &pad, &up, &air());
        assert!(!r.ok && r.steps <= MAX_PRED_STEPS, "{}", r.steps);
        // A state below the ground is an impact at once.
        let below = state([10.0, 20.0, -1.0], [0.0; 3], 30e3);
        let ground = predict_arc(&p, &pad, &below, &air());
        assert!(ground.ok && ground.impact_en == [10.0, 20.0] && ground.t_impact == 0.0);
    }

    #[test]
    fn step_budget_for_rtls_arc() {
        let p = booster();
        let pad = pad();
        // rtls_nominal-like: separation at 62 km, climbing to about 120 km.
        let s = state([50_000.0, 0.0, 62_000.0], [-150.0, 0.0, 1060.0], 40.2e3);
        let plain = predict_arc(&p, &pad, &s, &air());
        assert!(plain.ok);
        assert!(
            (plain.apogee_m - 120_000.0).abs() < 5_000.0,
            "{}",
            plain.apogee_m
        );
        assert!(plain.steps <= 600, "{}", plain.steps);
        let reach = ArcOptions {
            entry: Some(EntryModel::flown().steered(ENTRY_STEER_MAX_RAD, [-1.0, 0.0])),
            glide: Some(GlideModel {
                delta_rad: GLIDE_DELTA_MAX_RAD,
                dir_en: [-1.0, 0.0],
                min_alt_m: REACH_GLIDE_MIN_ALT_M,
            }),
            ..air()
        };
        let r = predict_arc(&p, &pad, &s, &reach);
        assert!(r.ok && r.entry_dv_mps > 0.0);
        assert!(r.steps <= 600, "{}", r.steps);
    }
}
