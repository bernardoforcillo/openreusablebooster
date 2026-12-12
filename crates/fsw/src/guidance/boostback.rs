//! Boostback guidance: vacuum predictor-corrector and aero-branch retro burn.

use crate::config::{ENGINES_CENTRE, ENGINES_THREE};
use crate::math::Vec3;
use crate::rtls_consts::{BB_CUTOFF_MISS_M, BB_DV_SWITCH_MPS, BB_GAMMA_RAD, BB_THROTTLE};

/// Boostback command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoostbackCmd {
    /// Thrust direction in ENU (unit).
    pub dir_enu: Vec3,
    /// Engine set (`ENGINES_*`).
    pub engine_mask: u16,
    /// Throttle command.
    pub throttle: f64,
    /// The burn must stop (engines off).
    pub cutoff: bool,
    /// Velocity change still needed, m/s (0 in the aero branch).
    pub dv_go_mps: f64,
}

/// Cutoff rule shared by both branches: the miss is below
/// `BB_CUTOFF_MISS_M`, or its along-track component changed sign
/// (`miss·along0 <= 0`, with `along0` the direction of the first miss of the
/// burn). Non-finite values cut off.
fn miss_cutoff(miss_en: [f64; 2], along0: [f64; 2]) -> bool {
    let n = libm::hypot(miss_en[0], miss_en[1]);
    let along = miss_en[0] * along0[0] + miss_en[1] * along0[1];
    let far = n >= BB_CUTOFF_MISS_M;
    let ahead = along > 0.0;
    !far || !ahead
}

/// Vacuum-branch boostback. `miss = impact − target` (horizontal, m),
/// `along0` the first miss direction of the burn, `t_impact` the predicted
/// time to impact (s):
///
/// ```text
/// dir = normalize(−misŝ·cos γ + U·sin γ)       γ = BB_GAMMA
/// dv_go = |miss|/t_impact
/// dv_go > BB_DV_SWITCH: ENGINES_THREE at BB_THROTTLE, else ENGINES_CENTRE at min_throttle
/// cutoff: |miss| < BB_CUTOFF_MISS_M or miss·along0 <= 0
/// ```
///
/// A non-finite input or `t_impact <= 0` cuts off.
pub fn boostback_command(
    miss_en: [f64; 2],
    along0: [f64; 2],
    t_impact: f64,
    min_throttle: f64,
) -> BoostbackCmd {
    let n = libm::hypot(miss_en[0], miss_en[1]);
    let dv_go = n / t_impact;
    let t_ok = t_impact > 0.0;
    let bad = !n.is_finite() || !t_ok || !dv_go.is_finite();
    let (engine_mask, throttle) = if dv_go > BB_DV_SWITCH_MPS {
        (ENGINES_THREE, BB_THROTTLE)
    } else {
        (ENGINES_CENTRE, min_throttle)
    };
    let (sg, cg) = (libm::sin(BB_GAMMA_RAD), libm::cos(BB_GAMMA_RAD));
    let dir_enu = if n > 0.0 && n.is_finite() {
        Vec3::new(-miss_en[0] / n * cg, -miss_en[1] / n * cg, sg).normalized()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    BoostbackCmd {
        dir_enu,
        engine_mask,
        throttle,
        cutoff: bad || miss_cutoff(miss_en, along0),
        dv_go_mps: if dv_go.is_finite() { dv_go } else { 0.0 },
    }
}

/// Aero-branch retrograde boostback: thrust along `−v̂_air`, `ENGINES_CENTRE`
/// at `BB_THROTTLE`; cutoff on the vacuum-branch miss rule or when the
/// vehicle no longer climbs (`v_up <= 0`). A null or non-finite air velocity
/// cuts off.
pub fn retro_boostback_command(
    v_air_enu: Vec3,
    miss_en: [f64; 2],
    along0: [f64; 2],
) -> BoostbackCmd {
    let speed = v_air_enu.norm();
    let ok = speed.is_finite() && speed > 0.0;
    let climbing = v_air_enu.z > 0.0;
    let dir_enu = if ok {
        -v_air_enu.scale(1.0 / speed)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    BoostbackCmd {
        dir_enu,
        engine_mask: ENGINES_CENTRE,
        throttle: BB_THROTTLE,
        cutoff: !ok || !climbing || miss_cutoff(miss_en, along0),
        dv_go_mps: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_opposes_miss_with_loft() {
        let c = boostback_command([1000.0, 0.0], [1.0, 0.0], 200.0, 0.4);
        let g = 10f64.to_radians();
        assert!((c.dir_enu.x + libm::cos(g)).abs() < 1e-12);
        assert_eq!(c.dir_enu.y, 0.0);
        assert!((c.dir_enu.z - libm::sin(g)).abs() < 1e-12);
        assert!(!c.cutoff);
        let c = boostback_command([0.0, -2000.0], [0.0, -1.0], 200.0, 0.4);
        assert!((c.dir_enu.y - libm::cos(g)).abs() < 1e-12 && c.dir_enu.x == 0.0);
    }

    #[test]
    fn engine_set_switches_at_dv_switch() {
        let c = boostback_command([4100.0, 0.0], [1.0, 0.0], 100.0, 0.4);
        assert!((c.dv_go_mps - 41.0).abs() < 1e-12);
        assert_eq!((c.engine_mask, c.throttle), (0x023, 1.0));
        let c = boostback_command([3900.0, 0.0], [1.0, 0.0], 100.0, 0.4);
        assert!((c.dv_go_mps - 39.0).abs() < 1e-12);
        assert_eq!((c.engine_mask, c.throttle), (0x001, 0.40));
        assert!(!c.cutoff);
    }

    #[test]
    fn cutoff_on_small_miss_or_sign_change() {
        assert!(boostback_command([49.0, 0.0], [1.0, 0.0], 100.0, 0.4).cutoff);
        assert!(!boostback_command([51.0, 0.0], [1.0, 0.0], 100.0, 0.4).cutoff);
        // Overshoot: the along-track miss changed sign, even if it is large.
        assert!(boostback_command([-500.0, 10.0], [1.0, 0.0], 100.0, 0.4).cutoff);
        // A cross-track miss alone (along-track zero) also cuts off.
        assert!(boostback_command([0.0, 500.0], [1.0, 0.0], 100.0, 0.4).cutoff);
        // Bad inputs cut off.
        assert!(boostback_command([f64::NAN, 0.0], [1.0, 0.0], 100.0, 0.4).cutoff);
        assert!(boostback_command([500.0, 0.0], [1.0, 0.0], 0.0, 0.4).cutoff);
        assert!(boostback_command([500.0, 0.0], [1.0, 0.0], f64::NAN, 0.4).cutoff);
        assert!(boostback_command([500.0, 0.0], [f64::NAN, 0.0], 100.0, 0.4).cutoff);
    }

    #[test]
    fn retro_boostback_thrusts_against_air_velocity() {
        let c = retro_boostback_command(Vec3::new(80.0, 0.0, 150.0), [800.0, 0.0], [1.0, 0.0]);
        let want = Vec3::new(-80.0 / 170.0, 0.0, -150.0 / 170.0);
        assert!((c.dir_enu - want).norm() < 1e-12);
        assert_eq!((c.engine_mask, c.throttle), (0x001, 1.0));
        assert!(!c.cutoff);
        assert!(
            retro_boostback_command(Vec3::new(80.0, 0.0, -1.0), [800.0, 0.0], [1.0, 0.0]).cutoff
        );
        assert!(
            retro_boostback_command(Vec3::new(80.0, 0.0, 150.0), [40.0, 0.0], [1.0, 0.0]).cutoff
        );
        assert!(
            retro_boostback_command(Vec3::new(80.0, 0.0, 150.0), [-300.0, 0.0], [1.0, 0.0]).cutoff
        );
        assert!(
            retro_boostback_command(Vec3::new(f64::NAN, 0.0, 150.0), [800.0, 0.0], [1.0, 0.0])
                .cutoff
        );
    }
}
