//! Landing guidance: polynomial vertical channel, stop prediction
//! (ignition logic), drag calibration and lateral channel
//! (cascade or ZEM/ZEV) with the thrust direction; RTLS arc prediction,
//! boostback, entry-burn steering and glide.

use crate::math::Vec3;

pub mod boostback;
pub mod drag;
pub mod entry;
pub mod glide;
pub mod impact;
pub mod lateral;
pub mod predictor;
pub mod vertical;

/// Unit vector of the part of the horizontal direction `dir_en` (E, N) that is
/// normal to the unit vector `v_hat`; `Vec3::ZERO` when `dir_en` is null,
/// non-finite or (nearly) parallel to `v_hat`.
///
/// The RTLS steering laws (entry burn, glide) and the arc predictor tilt the
/// thrust or the body by an angle away from `-v_hat` along this vector, so the
/// tilt angle is exactly the commanded one.
pub(crate) fn normal_to(v_hat: Vec3, dir_en: [f64; 2]) -> Vec3 {
    let d = Vec3::new(dir_en[0], dir_en[1], 0.0);
    let perp = d - v_hat.scale(d.dot(v_hat));
    let n = perp.norm();
    if n.is_finite() && n > 1e-9 * libm::hypot(dir_en[0], dir_en[1]) && n > 0.0 {
        perp.scale(1.0 / n)
    } else {
        Vec3::ZERO
    }
}
