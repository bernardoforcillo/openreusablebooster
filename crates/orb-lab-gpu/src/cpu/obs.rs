//! CPU twin of the observation kernel (`obs.wgsl`): the fixed 32-float
//! observation block of one env, with Philox measurement noise, and the
//! 24-float noise-free signal row written next to it.

use crate::cpu::contact::{foot_altitudes, lowest_intact_foot_alt};
use crate::cpu::dynamics::{CpuEnv, CpuModel, body_state, foot_plane_offset, rel_roll_rate, tilt};
use crate::layout::{
    OBS_ALT, OBS_CONTACT_COUNT, OBS_DIM, OBS_FLAGS, OBS_FOOT_ALT, OBS_GEAR_POS, OBS_GIMBAL,
    OBS_INVALID, OBS_LEG_LOAD, OBS_OMEGA, OBS_POS, OBS_PROP, OBS_Q, OBS_SPEC_FORCE, OBS_T,
    OBS_THROTTLE, OBS_TILT, OBS_VEL, PURPOSE_OBS, SIG_ALT, SIG_DIM, SIG_END_REASON, SIG_END_T,
    SIG_FIRST_CONTACT_T, SIG_FOOT_ALT, SIG_FOOT_OFFSET, SIG_MDOT, SIG_POS, SIG_PROP, SIG_RATE,
    SIG_RATE_T, SIG_T, SIG_TD_VZ, SIG_TILT, SIG_VEL, TICK_NONE,
};
use crate::rng::{counter, normals4};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};

/// Number of Philox blocks one observation draws (16 normals).
pub const OBS_BLOCKS: u32 = 4;

fn put(out: &mut [f32], at: u32, v: &[f64]) {
    for (k, x) in v.iter().enumerate() {
        out[at as usize + k] = *x as f32;
    }
}

/// Writes the observation of `env` (env index `env_id`) into `out`
/// (`out.len() == OBS_DIM`), following the `OBS_*` layout.
///
/// - Noise: `n[4b..4b+4] = normals4(key, counter(env_id, episode_id, tick,
///   PURPOSE_OBS, b))` for `b = 0..4`. Position gets `σ_pos·n[0..3]`,
///   velocity `σ_vel·n[3..6]`, the gyro (`omega_b`) `σ_gyro·n[9..12]`, the
///   specific force `σ_accel·n[12..15]` and the foot altitude `σ_alt·n[15]`.
///   The attitude is `normalize(q ⊗ (1, σ_att·n6/2, σ_att·n7/2, σ_att·n8/2))`.
/// - `OBS_FOOT_ALT` is the lowest of the four feet at the current `gear_pos`;
///   `OBS_ALT` the CG altitude above the sphere; `OBS_TILT` the angle between
///   body x and the local up at the CG, via `atan2(|x × up|, x·up)`.
/// - `OBS_T = tick / physics_hz`; flags and counts are converted to f32
///   (exact).
///
/// Everything is computed in f64 and rounded to f32 once.
pub fn observe(m: &CpuModel, env: &CpuEnv, env_id: u32, out: &mut [f32]) {
    assert_eq!(out.len(), OBS_DIM as usize, "observation length");
    let n: [f64; 16] = {
        let mut n = [0.0; 16];
        for b in 0..OBS_BLOCKS {
            let c = counter(env_id, env.episode_id, env.tick, PURPOSE_OBS, b);
            let blk = normals4(env.key, c);
            n[4 * b as usize..4 * b as usize + 4].copy_from_slice(&blk);
        }
        n
    };
    let sig = &env.params.noise;
    let k = &env.kin;
    let noisy = |v: &Vector3<f64>, s: f64, at: usize| -> [f64; 3] {
        [v.x + s * n[at], v.y + s * n[at + 1], v.z + s * n[at + 2]]
    };

    put(out, OBS_POS, &noisy(&k.pos, sig.pos_m, 0));
    put(out, OBS_VEL, &noisy(&k.vel, sig.vel_mps, 3));
    let half = 0.5 * sig.att_rad;
    let dq = Quaternion::new(1.0, half * n[6], half * n[7], half * n[8]);
    let q = UnitQuaternion::new_normalize(k.q_eb.into_inner() * dq).into_inner();
    put(out, OBS_Q, &[q.w, q.i, q.j, q.k]);
    put(out, OBS_OMEGA, &noisy(&k.omega_b, sig.gyro_rps, 9));
    put(
        out,
        OBS_SPEC_FORCE,
        &noisy(&env.spec_force_b, sig.accel_mps2, 12),
    );
    put(out, OBS_PROP, &[k.prop_mass]);
    put(out, OBS_THROTTLE, &[env.throttle.level()]);
    put(out, OBS_GIMBAL, &env.gimbal.angle());
    put(out, OBS_GEAR_POS, &[k.gear_pos]);

    let feet = foot_altitudes(&m.contact, &body_state(m, env), k.gear_pos);
    let foot_alt = feet.iter().copied().fold(f64::MAX, f64::min);
    put(out, OBS_FOOT_ALT, &[foot_alt + sig.alt_m * n[15]]);
    put(out, OBS_ALT, &[m.pad.alt_sphere(&k.pos)]);
    let bx = k.q_eb * Vector3::x();
    let up = m.pad.local_up(&k.pos);
    put(out, OBS_TILT, &[bx.cross(&up).norm().atan2(bx.dot(&up))]);

    put(out, OBS_LEG_LOAD, &env.leg_load_n);
    put(out, OBS_CONTACT_COUNT, &[f64::from(env.contact_count)]);
    put(out, OBS_FLAGS, &[f64::from(env.ev.flags)]);
    put(
        out,
        OBS_T,
        &[f64::from(env.tick) / f64::from(m.cfg.physics_hz)],
    );
    put(out, OBS_INVALID, &[f64::from(env.invalid_cmd_count)]);
}

/// `tick / hz`, or −1 for `TICK_NONE`.
fn tick_time(tick: u32, hz: u32) -> f64 {
    if tick == TICK_NONE {
        -1.0
    } else {
        f64::from(tick) / f64::from(hz)
    }
}

/// Writes the noise-free signal row of `env` into `out`
/// (`out.len() == SIG_DIM`), following the `SIG_*` layout:
/// - truth position and Earth-relative velocity; the tilt as `OBS_TILT`;
///   the norm and the transverse part `hypot(y, z)` of the Earth-relative
///   body rate; the CG altitude above the sphere;
/// - the lowest intact foot at the current `gear_pos` (`NO_FOOT_ALT` when
///   every leg failed) and the horizontal distance of the foot-plane centre;
/// - propellant, the mass flow of the last tick, the end reason, the end and
///   first-contact times (−1 for none), the touchdown snapshot and
///   `tick / hz`.
///
/// Everything is computed in f64 and rounded to f32 once.
pub fn signals(m: &CpuModel, env: &CpuEnv, out: &mut [f32]) {
    assert_eq!(out.len(), SIG_DIM as usize, "signal row length");
    let k = &env.kin;
    let hz = m.cfg.physics_hz;
    let w = rel_roll_rate(m, env);
    put(out, SIG_POS, k.pos.as_slice());
    put(out, SIG_VEL, k.vel.as_slice());
    put(out, SIG_TILT, &[tilt(m, k)]);
    put(out, SIG_RATE, &[w.norm()]);
    put(out, SIG_RATE_T, &[w.y.hypot(w.z)]);
    put(out, SIG_ALT, &[m.pad.alt_sphere(&k.pos)]);
    let foot = lowest_intact_foot_alt(&m.contact, &body_state(m, env), k.gear_pos, env.ev.flags);
    put(out, SIG_FOOT_ALT, &[foot]);
    put(out, SIG_FOOT_OFFSET, &[foot_plane_offset(m, env)]);
    put(out, SIG_PROP, &[k.prop_mass]);
    put(out, SIG_MDOT, &[env.mdot_last]);
    put(out, SIG_END_REASON, &[f64::from(env.mon.end_reason)]);
    put(out, SIG_END_T, &[tick_time(env.mon.end_tick, hz)]);
    put(
        out,
        SIG_FIRST_CONTACT_T,
        &[tick_time(env.mon.first_contact_tick, hz)],
    );
    put(out, SIG_TD_VZ, &env.td);
    put(out, SIG_T, &[f64::from(env.tick) / f64::from(hz)]);
}
