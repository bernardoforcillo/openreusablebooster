//! RTLS grid-fin attitude law and torque allocation.
//!
//! Fin `i` sits at azimuth `i * 90 deg` (from body +y towards +z). With the
//! simulator's force law (`GridFins::loads`), deflections `d` and the fin
//! gain `k = q A CN_delta eff(M) sigma` (N/rad, `sigma = +1` engine-first)
//! give, with the hinge arm `l = hinge_x - cg_x` and the span radius `R`:
//!
//! - roll `tau_x = R k (d0 + d1 + d2 + d3)`;
//! - pitch `tau_y = l k (d2 - d0)` (the pitch pair is fins 0 and 2);
//! - yaw `tau_z = l k (d3 - d1)` (the yaw pair is fins 1 and 3).
//!
//! [`allocate`] inverts this with the least-norm solution.

use crate::config::{FinParams, MAX_FIN_EFF_POINTS, interp_sat};
use crate::math::Vec3;
use crate::rtls_consts::{KD_FIN, KP_FIN};

/// Below this fin gain the fins have no usable authority, N/rad.
const K_MIN_N_PER_RAD: f64 = 1.0;

/// No deflection.
const NONE: [f64; 4] = [0.0; 4];

/// Least-norm fin deflections (rad) for the body torque `tau_b` (N m) with
/// the fin gain `k_n_per_rad` (`q A CN_delta eff sigma`), the hinge arm
/// `arm_x_m` (`hinge_x - cg_x`) and the span radius `span_r_m`:
///
/// - `d0 = tx/(4R) - ty/(2l)`, `d2 = tx/(4R) + ty/(2l)`;
/// - `d1 = tx/(4R) - tz/(2l)`, `d3 = tx/(4R) + tz/(2l)`;
///
/// all divided by `k`. If the largest `|d|` exceeds `max_rad`, every
/// deflection is scaled down by the same factor, so the realised torque
/// keeps the commanded direction. `[0; 4]` if `|k| < 1` N/rad, or if `k`,
/// `max_rad` or any deflection is not finite.
pub fn allocate(
    tau_b: Vec3,
    k_n_per_rad: f64,
    arm_x_m: f64,
    span_r_m: f64,
    max_rad: f64,
) -> [f64; 4] {
    let k = k_n_per_rad;
    if !(k.is_finite() && k.abs() >= K_MIN_N_PER_RAD && max_rad.is_finite()) {
        return NONE;
    }
    let roll = tau_b.x / (4.0 * span_r_m);
    let pitch = tau_b.y / (2.0 * arm_x_m);
    let yaw = tau_b.z / (2.0 * arm_x_m);
    let mut d = [
        (roll - pitch) / k,
        (roll - yaw) / k,
        (roll + pitch) / k,
        (roll + yaw) / k,
    ];
    if !d.iter().all(|x| x.is_finite()) {
        return NONE;
    }
    let limit = max_rad.max(0.0);
    let largest = d.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    if largest > limit {
        let s = limit / largest;
        for x in &mut d {
            *x *= s;
        }
    }
    d
}

/// Inputs of the fin attitude law (SI units, body axes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinLawInputs {
    /// Attitude error (rotation vector from the current to the commanded
    /// attitude), rad.
    pub e_b: Vec3,
    /// Body rate, rad/s.
    pub omega_b: Vec3,
    /// Moments of inertia about the body axes through the CG, kg m^2.
    pub inertia: Vec3,
    /// Feed-forward aerodynamic moment to cancel, N m.
    pub m_aero_ff_b: Vec3,
    /// Dynamic pressure, Pa.
    pub q_pa: f64,
    pub mach: f64,
    /// Flow sense along the body axis: `-v_rel.x / |v_rel|` (+1 engine-first,
    /// -1 nose-first).
    pub sigma: f64,
    /// Centre of gravity from the nozzle, m.
    pub cg_x: f64,
}

/// Fin effectiveness of `p` at `mach` (the simulator's interpolation; NaN
/// gives the first node).
fn effectiveness(p: &FinParams, mach: f64) -> f64 {
    let n = p.eff_len.min(MAX_FIN_EFF_POINTS);
    interp_sat(&p.eff_mach[..n], &p.eff[..n], mach)
}

/// Fin attitude law for deployed fins: the torque `tau = I (KP_FIN e -
/// KD_FIN omega) - M_ff` per axis, allocated with [`allocate`] at
/// `k = q A CN_delta eff(M) sigma`, the arm `hinge_x - cg_x` and the fin
/// limit. A negative `sigma` (nose-first flow) reverses `k`, and with it
/// every deflection, so the realised torque keeps the commanded sign;
/// `sigma = 0` (no axial flow) gives `[0; 4]`.
pub fn fin_command(p: &FinParams, i: &FinLawInputs) -> [f64; 4] {
    let axis = |inertia: f64, e: f64, w: f64, m_ff: f64| inertia * (KP_FIN * e - KD_FIN * w) - m_ff;
    let tau = Vec3::new(
        axis(i.inertia.x, i.e_b.x, i.omega_b.x, i.m_aero_ff_b.x),
        axis(i.inertia.y, i.e_b.y, i.omega_b.y, i.m_aero_ff_b.y),
        axis(i.inertia.z, i.e_b.z, i.omega_b.z, i.m_aero_ff_b.z),
    );
    let k = i.q_pa * p.area_m2 * p.cn_delta_per_rad * effectiveness(p, i.mach) * i.sigma;
    allocate(tau, k, p.hinge_x_m - i.cg_x, p.span_radius_m, p.max_rad)
}

/// Open-loop abort trim for an engine-first glide along `away_b` (body
/// axes; only its y and z components count).
///
/// The pitch pair (fins 0, 2) takes the z share and the yaw pair (fins 1, 3)
/// the y share, the larger one at `max_rad`: `d = a (-z, y, z, -y)` with
/// `a = max_rad / max(|y|, |z|)`. Engine-first, the fins then push along
/// `-away_b` at the hinge: as in the glide law, this force holds the body
/// tilted (nose towards `-away_b`) so that the body normal force carries the
/// vehicle along `away_b`. `[0; 4]` if `away_b` or `max_rad` is not finite,
/// `max_rad <= 0`, or `away_b` has no y-z component.
pub fn abort_trim(away_b: Vec3, max_rad: f64) -> [f64; 4] {
    let finite = away_b.x.is_finite() && away_b.y.is_finite() && away_b.z.is_finite();
    let largest = away_b.y.abs().max(away_b.z.abs());
    if !(finite && max_rad.is_finite() && max_rad > 0.0 && largest > 0.0) {
        return NONE;
    }
    let a = max_rad / largest;
    [-a * away_b.z, a * away_b.y, a * away_b.z, -a * away_b.y]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{booster, booster_fins};
    use crate::rtls_consts::{KD_FIN, KP_FIN};
    use core::f64::consts::{FRAC_PI_2, PI};

    const DEG: f64 = PI / 180.0;

    /// Force and torque about the CG of the deflections `d`, written as the
    /// simulator's per-fin law (`GridFins::loads` with deploy 1): fin `i` at
    /// azimuth `i * 90 deg` pushes `k d_i (0, -sin phi, cos phi)` at
    /// `(arm, R cos phi, R sin phi)` from the CG.
    fn loads(d: [f64; 4], k: f64, arm: f64, r: f64) -> (Vec3, Vec3) {
        let (mut f, mut t) = (Vec3::ZERO, Vec3::ZERO);
        for (i, di) in d.into_iter().enumerate() {
            let phi = i as f64 * FRAC_PI_2;
            let (s, c) = (libm::sin(phi), libm::cos(phi));
            let fi = Vec3::new(0.0, -s, c).scale(k * di);
            f = f + fi;
            t = t + Vec3::new(arm, r * c, r * s).cross(fi);
        }
        (f, t)
    }

    fn close4(got: [f64; 4], want: [f64; 4], tol: f64) {
        for i in 0..4 {
            assert!((got[i] - want[i]).abs() <= tol, "{got:?} vs {want:?}");
        }
    }

    fn close3(got: Vec3, want: Vec3, rel: f64) {
        assert!(
            (got - want).norm() <= rel * want.norm(),
            "{got:?} vs {want:?}"
        );
    }

    const K: f64 = 1e5;
    const L: f64 = 24.0;
    const R: f64 = 2.6;
    const MAX: f64 = 20.0 * DEG;

    #[test]
    fn allocation_matches_layout() {
        let cases = [
            (Vec3::new(0.0, 2.4e5, 0.0), [-0.05, 0.0, 0.05, 0.0]),
            (Vec3::new(1.04e4, 0.0, 0.0), [0.01; 4]),
            (Vec3::new(0.0, 0.0, -2.4e5), [0.0, 0.05, 0.0, -0.05]),
        ];
        for (tau, want) in cases {
            let d = allocate(tau, K, L, R, MAX);
            close4(d, want, 1e-12);
            // The simulator's force law realises the commanded torque.
            close3(loads(d, K, L, R).1, tau, 1e-12);
        }
        // A combined command is the sum of the three.
        let tau = Vec3::new(1.04e4, 2.4e5, -2.4e5);
        let d = allocate(tau, K, L, R, MAX);
        close4(d, [-0.04, 0.06, 0.06, -0.04], 1e-12);
        close3(loads(d, K, L, R).1, tau, 1e-12);
    }

    #[test]
    fn allocation_saturates_uniformly() {
        let tau = Vec3::new(0.0, 1e8, 1e7);
        let d = allocate(tau, K, L, R, MAX);
        let m = d.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!((m - MAX).abs() < 1e-15, "{d:?}");
        let raw = [-1e8 / (2.0 * L * K), -1e7 / (2.0 * L * K)];
        assert!((d[0] / d[1] - raw[0] / raw[1]).abs() < 1e-12, "{d:?}");
        // The realised torque keeps the commanded direction.
        let t = loads(d, K, L, R).1;
        close3(t.normalized(), tau.normalized(), 1e-12);
        // Below the limit nothing is scaled.
        let d = allocate(Vec3::new(0.0, 2.4e5, 0.0), K, L, R, 0.05);
        close4(d, [-0.05, 0.0, 0.05, 0.0], 1e-12);
    }

    fn law_inputs() -> FinLawInputs {
        // Engine-first at q = 40 kPa, Mach 0.5 (eff 1): k = 150 000 N/rad.
        let i_t = booster().mass_props(5830.0).inertia_t;
        FinLawInputs {
            e_b: Vec3::ZERO,
            omega_b: Vec3::new(0.0, 0.1, 0.0),
            inertia: Vec3::new(4.0e4, i_t, i_t),
            m_aero_ff_b: Vec3::ZERO,
            q_pa: 40_000.0,
            mach: 0.5,
            sigma: 1.0,
            cg_x: 14.5,
        }
    }

    /// `k` of `law_inputs` with the booster fins (eff(0.5) = 1).
    fn law_k(i: &FinLawInputs) -> f64 {
        let p = booster_fins();
        i.q_pa * p.area_m2 * p.cn_delta_per_rad * 1.0 * i.sigma
    }

    #[test]
    fn no_authority_below_k_min() {
        let tau = Vec3::new(1e3, 2.4e5, -2.4e5);
        assert_eq!(allocate(tau, 0.5, L, R, MAX), [0.0; 4]);
        assert_eq!(allocate(tau, -0.5, L, R, MAX), [0.0; 4]);
        assert_eq!(allocate(tau, f64::NAN, L, R, MAX), [0.0; 4]);
        assert_eq!(allocate(tau, f64::INFINITY, L, R, MAX), [0.0; 4]);
        // Non-finite torque, arm or limit: no command either.
        assert_eq!(
            allocate(Vec3::new(f64::NAN, 0.0, 0.0), K, L, R, MAX),
            [0.0; 4]
        );
        assert_eq!(allocate(tau, K, 0.0, R, MAX), [0.0; 4]);
        assert_eq!(allocate(tau, K, L, R, f64::NAN), [0.0; 4]);
        // Exactly at k = 1 the allocation works.
        assert_ne!(allocate(Vec3::new(0.0, 1.0, 0.0), 1.0, L, R, MAX), [0.0; 4]);
        // Through the law: no flow, no command.
        let p = booster_fins();
        let i = FinLawInputs {
            sigma: 0.0,
            ..law_inputs()
        };
        assert_eq!(fin_command(&p, &i), [0.0; 4]);
        let i = FinLawInputs {
            q_pa: f64::NAN,
            ..law_inputs()
        };
        assert_eq!(fin_command(&p, &i), [0.0; 4]);
    }

    #[test]
    fn fin_law_damps_rate() {
        let p = booster_fins();
        let i = law_inputs();
        let d = fin_command(&p, &i);
        let want = Vec3::new(0.0, -i.inertia.y * KD_FIN * 0.1, 0.0);
        assert!(d.iter().all(|x| x.abs() < p.max_rad), "{d:?}");
        let (_, t) = loads(d, law_k(&i), p.hinge_x_m - i.cg_x, p.span_radius_m);
        close3(t, want, 1e-9);
        // Proportional term and feed-forward: tau = I KP e - M_ff.
        let i2 = FinLawInputs {
            e_b: Vec3::new(0.0, 0.0, 0.1),
            omega_b: Vec3::ZERO,
            m_aero_ff_b: Vec3::new(500.0, 1.0e5, 0.0),
            ..law_inputs()
        };
        let d = fin_command(&p, &i2);
        let want = Vec3::new(-500.0, -1.0e5, i2.inertia.z * KP_FIN * 0.1);
        let (_, t) = loads(d, law_k(&i2), p.hinge_x_m - i2.cg_x, p.span_radius_m);
        close3(t, want, 1e-9);
    }

    #[test]
    fn fin_law_keeps_sign_in_nose_first_flow() {
        let p = booster_fins();
        let i = FinLawInputs {
            e_b: Vec3::new(0.02, -0.05, 0.03),
            ..law_inputs()
        };
        let nose = FinLawInputs { sigma: -1.0, ..i };
        let (d, dn) = (fin_command(&p, &i), fin_command(&p, &nose));
        for j in 0..4 {
            assert!(d[j] != 0.0 && (dn[j] + d[j]).abs() < 1e-15, "{d:?} {dn:?}");
        }
        let arm = p.hinge_x_m - i.cg_x;
        let (_, t) = loads(d, law_k(&i), arm, p.span_radius_m);
        let (_, tn) = loads(dn, law_k(&nose), arm, p.span_radius_m);
        close3(tn, t, 1e-12);
    }

    #[test]
    fn abort_trim_points_away() {
        // Glide along body +y: the yaw pair (fins 1, 3) at the limit, the
        // pitch pair (fins 0, 2) free. As the pitch pair [-d, 0, d, 0] of
        // `fin_pitch_pair_gives_pure_torque` pushes along -z, the yaw pair
        // [0, d, 0, -d] pushes along -y: the fin force is opposite to the
        // body normal force that carries the glide along +y.
        let d = abort_trim(Vec3::new(0.0, 1.0, 0.0), MAX);
        assert_eq!(d, [0.0, MAX, 0.0, -MAX]);
        let (f, t) = loads(d, K, L, R);
        close3(f, Vec3::new(0.0, -2.0 * K * MAX, 0.0), 1e-12);
        assert!(t.z < 0.0 && t.x.abs() < 1e-6 && t.y.abs() < 1e-6, "{t:?}");
        // Glide along +z: the pitch pair, with the signs of the sim test.
        assert_eq!(
            abort_trim(Vec3::new(0.0, 0.0, 1.0), MAX),
            [-MAX, 0.0, MAX, 0.0]
        );
        // Oblique: the larger pair at the limit, the force along -away_b.
        let away = Vec3::new(0.0, 0.6, 0.8);
        let d = abort_trim(away, MAX);
        let m = d.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!((m - MAX).abs() < 1e-15, "{d:?}");
        let (f, _) = loads(d, K, L, R);
        close3(f.normalized(), -away, 1e-12);
        // Not finite, or no direction: zeros.
        assert_eq!(abort_trim(Vec3::new(0.0, f64::NAN, 0.0), MAX), [0.0; 4]);
        assert_eq!(abort_trim(Vec3::new(f64::NAN, 1.0, 0.0), MAX), [0.0; 4]);
        assert_eq!(abort_trim(Vec3::new(1.0, 0.0, 0.0), MAX), [0.0; 4]);
        assert_eq!(abort_trim(Vec3::new(0.0, 1.0, 0.0), f64::NAN), [0.0; 4]);
    }
}
