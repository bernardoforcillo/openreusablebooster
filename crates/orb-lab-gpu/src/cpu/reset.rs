//! CPU twin of the sampled reset: the default event sampler of Decision 16.
//!
//! Every draw comes from Philox blocks `counter(env_id, episode_id, 0,
//! PURPOSE_RESET, b)`, so a reset depends only on the key, the env and the
//! episode. `reset.wgsl` (`reset_sample_kernel`) mirrors the table below in
//! f32.

use crate::config::{BatchConfig, EnvParams, InitialCondition};
use crate::layout::PURPOSE_RESET;
use crate::rng::{counter, uniforms4};
use std::f64::consts::TAU;

/// Number of Philox blocks one reset draws.
pub const RESET_BLOCKS: u32 = 5;

fn lerp(r: [f64; 2], u: f64) -> f64 {
    r[0] + (r[1] - r[0]) * u
}

/// Scale factor `1 + f·(2u − 1)`, in `[1 − f, 1 + f)`.
fn sc(f: f64, u: f64) -> f64 {
    1.0 + f * (2.0 * u - 1.0)
}

/// Samples the initial condition and parameters of one env for episode
/// `episode_id` (Task 9 table). With `u[b][j]` the j-th uniform of block b
/// (converted to f64):
///
/// | block | u0 | u1 | u2 | u3 |
/// |---|---|---|---|---|
/// | 0 | altitude | descent speed | offset radius `R·sqrt(u)` | offset angle `2πu` from N towards E |
/// | 1 | tilt `tilt_max·u` | tilt azimuth `360u` deg | `ω_y = ω_max·(2u − 1)` | `ω_z = ω_max·(2u − 1)` |
/// | 2 | propellant | horizontal speed `h_max·sqrt(u)` | its direction `2πu` | unused |
/// | 3 | dry mass | vacuum thrust | vacuum Isp | `ca_scale = cn_scale` |
/// | 4 | wind speed `w_max·sqrt(u)` | wind direction `2πu` | throttle tau | command delay `max·u` |
///
/// Ranges use `lerp(r, u) = r0 + (r1 − r0)·u`; scaled parameters are
/// `nominal·(1 + f·(2u − 1))`, except `ca_scale = cn_scale = 1 + f·(2u − 1)`.
/// `omega_b.x = 0`. The gear starts at `envelope.gear_pos`; every other
/// parameter is `cfg.nominal`.
pub fn sample_init(
    cfg: &BatchConfig,
    key: [u32; 2],
    env_id: u32,
    episode_id: u32,
) -> (InitialCondition, EnvParams) {
    let u: [[f64; 4]; RESET_BLOCKS as usize] = std::array::from_fn(|b| {
        uniforms4(key, counter(env_id, episode_id, 0, PURPOSE_RESET, b as u32)).map(f64::from)
    });
    let env = &cfg.envelope;
    let rnd = &cfg.randomization;
    let nom = &cfg.nominal;

    // Block 0: altitude, descent and the horizontal offset.
    let alt_m = lerp(env.alt_m, u[0][0]);
    let descent = lerp(env.descent_mps, u[0][1]);
    let r = env.offset_radius_m * u[0][2].sqrt();
    let theta = TAU * u[0][3];
    let offset_en_m = [r * theta.sin(), r * theta.cos()];

    // Block 1: attitude and body rates.
    let w_max = env.omega_max_deg_s.to_radians();
    let tilt_deg = env.tilt_max_deg * u[1][0];
    let tilt_azimuth_deg = 360.0 * u[1][1];
    let omega_b = [
        0.0,
        w_max * (2.0 * u[1][2] - 1.0),
        w_max * (2.0 * u[1][3] - 1.0),
    ];

    // Block 2: propellant and horizontal velocity.
    let prop_mass_kg = lerp(env.prop_kg, u[2][0]);
    let s = env.horiz_speed_max_mps * u[2][1].sqrt();
    let phi = TAU * u[2][2];
    let vel_enu_mps = [s * phi.sin(), s * phi.cos(), -descent];

    // Blocks 3 and 4: vehicle parameters, wind and delays.
    let aero = sc(rnd.aero_frac, u[3][3]);
    let w = rnd.wind_max_mps * u[4][0].sqrt();
    let psi = TAU * u[4][1];
    let params = EnvParams {
        dry_mass_kg: nom.dry_mass_kg * sc(rnd.dry_mass_frac, u[3][0]),
        thrust_vac_n: nom.thrust_vac_n * sc(rnd.thrust_frac, u[3][1]),
        isp_vac_s: nom.isp_vac_s * sc(rnd.isp_frac, u[3][2]),
        ca_scale: aero,
        cn_scale: aero,
        wind_enu_mps: [w * psi.sin(), w * psi.cos(), 0.0],
        throttle_tau_s: nom.throttle_tau_s * sc(rnd.throttle_tau_frac, u[4][2]),
        cmd_delay_s: rnd.cmd_delay_max_s * u[4][3],
        ..nom.clone()
    };

    let ic = InitialCondition {
        alt_m,
        offset_en_m,
        vel_enu_mps,
        tilt_deg,
        tilt_azimuth_deg,
        omega_b,
        prop_mass_kg,
        gear_pos: env.gear_pos,
    };
    (ic, params)
}
