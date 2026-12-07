// reset: masked and indexed resets and parameter writes. The masked kernels
// touch only envs with `rin_u[RIN_MASK * N + i] != 0`; the indexed kernel
// touches only the envs named by its compact rows.
//
// - `reset_explicit_kernel`: the host fills the field-major `rin_f` (initial
//   state and params) and `rin_u` (mask, key, ignition, delay and
//   thrust-loss onset ticks, gear bit, gear lock failure).
// - `reset_sample_kernel`: the default event sampler (Decision 16). The host
//   fills only the mask, the key, `RIN_IGN_TICKS`, `RIN_LOSS_ONSET_TICK` and
//   `RIN_GEAR_LOCK_FAILS` (all three from the nominal params)
//   of `rin_u`; the envelope, the randomization and the nominal params come
//   from the `RS` uniform, and every draw from Philox blocks
//   `(env, episode, 0, PURPOSE_RESET << 24 | b)` as in `cpu::reset`.
// - `reset_indexed_kernel`: `reset_explicit_kernel` over `U.n_rows` compact
//   rows, field-major with stride `n_rows` (`rin_u[F * n_rows + r]`); row `r`
//   resets env `rin_u[RIN_ENV_ID * n_rows + r]`.

// Sampler constants, written once by the host (f64 values rounded to f32).
struct ResetSampler {
    // alt min, alt span, descent min, descent span.
    a: vec4<f32>,
    // offset radius, tilt max [rad], omega max [rad/s], horizontal speed max.
    b: vec4<f32>,
    // prop min, prop span, gear position (actuator-snapped), cmd delay max [s].
    c: vec4<f32>,
    // dry mass, thrust, isp and aero fractions.
    d: vec4<f32>,
    // wind max [m/s], throttle tau fraction, unused, unused.
    e: vec4<f32>,
    // Untilted attitude (body x = Up, y = East, z = North), (w, x, y, z).
    q0: vec4<f32>,
    // Nominal PF_* rows, row k at nominal[k / 4][k % 4].
    nominal: array<vec4<f32>, 5>,
}

@group(0) @binding(12) var<uniform> RS: ResetSampler;

fn rs_ix(f: u32, e: u32) -> u32 {
    return f * U.n_envs + e;
}

fn rs_masked(e: u32) -> bool {
    return e < U.n_envs && rin_u[rs_ix(RIN_MASK, e)] != 0u;
}

// Index of input field `f` of input row `r` in a field-major reset input of
// `stride` rows (`N` for the masked kernels, `n_rows` for the indexed one).
fn rin_ix(f: u32, r: u32, stride: u32) -> u32 {
    return f * stride + r;
}

// The PF_* rows, the integer timing parameters and the gear lock failure of
// env `e`, from input row `r` of a reset input of `stride` rows.
fn rs_write_params(e: u32, r: u32, stride: u32) {
    for (var k = 0u; k < PF_COUNT; k++) {
        pf[rs_ix(k, e)] = rin_f[rin_ix(RIN_PARAMS + k, r, stride)];
    }
    su[rs_ix(SU_IGN_TICKS, e)] = rin_u[rin_ix(RIN_IGN_TICKS, r, stride)];
    su[rs_ix(SU_DELAY_TICKS, e)] = rin_u[rin_ix(RIN_DELAY_TICKS, r, stride)];
    su[rs_ix(SU_LOSS_ONSET_TICK, e)] = rin_u[rin_ix(RIN_LOSS_ONSET_TICK, r, stride)];
    su[rs_ix(SU_GEAR_LOCK_FAILS, e)] = rin_u[rin_ix(RIN_GEAR_LOCK_FAILS, r, stride)];
}

// Initial kinematics of one reset.
struct ResetKin {
    p: vec3<f32>,
    v: vec3<f32>,
    q: vec4<f32>,
    w: vec3<f32>,
    prop: f32,
    gear_pos: f32,
}

// Decision 12: the given kinematics; tick 0, episode + 1; flags, counts, leg
// loads, specific force and the compensation residuals cleared; gimbal 0,
// throttle off; cmd = prev_cmd = SAFE with the gear bit, held from the first
// tick (since_action = delay_ticks); no probe contact; the episode monitor,
// the touchdown snapshot and the last mass flow cleared. The params are written
// by the caller.
fn rs_apply(e: u32, k: ResetKin, key: vec2<u32>, delay: u32, gear_deploy: bool) {
    for (var c = 0u; c < 3u; c++) {
        sf[rs_ix(SF_POS + c, e)] = k.p[c];
        sf[rs_ix(SF_VEL + c, e)] = k.v[c];
        sf[rs_ix(SF_OMEGA + c, e)] = k.w[c];
        sf[rs_ix(SF_SPEC_FORCE + c, e)] = 0.0;
        sf[rs_ix(SF_POS_LO + c, e)] = 0.0;
        sf[rs_ix(SF_VEL_LO + c, e)] = 0.0;
    }
    for (var c = 0u; c < 4u; c++) {
        sf[rs_ix(SF_Q + c, e)] = k.q[c];
        sf[rs_ix(SF_LEG_LOAD + c, e)] = 0.0;
    }
    for (var c = 0u; c < 2u; c++) {
        sf[rs_ix(SF_GIMBAL + c, e)] = 0.0;
        sf[rs_ix(SF_CMD_GIMBAL + c, e)] = 0.0;
        sf[rs_ix(SF_PREV_GIMBAL + c, e)] = 0.0;
    }
    sf[rs_ix(SF_PROP, e)] = k.prop;
    sf[rs_ix(SF_PROP_LO, e)] = 0.0;
    sf[rs_ix(SF_THR_LEVEL, e)] = 0.0;
    sf[rs_ix(SF_THR_LEVEL_LO, e)] = 0.0;
    sf[rs_ix(SF_GEAR_POS, e)] = k.gear_pos;
    sf[rs_ix(SF_CMD_THROTTLE, e)] = 0.0;
    sf[rs_ix(SF_PREV_THROTTLE, e)] = 0.0;

    let gear_bit = select(0u, CMD_BIT_GEAR, gear_deploy);
    su[rs_ix(SU_TICK, e)] = 0u;
    su[rs_ix(SU_EPISODE, e)] = su[rs_ix(SU_EPISODE, e)] + 1u;
    su[rs_ix(SU_ON_TICKS, e)] = 0u;
    su[rs_ix(SU_LIT, e)] = 0u;
    su[rs_ix(SU_FLAGS, e)] = 0u;
    su[rs_ix(SU_CONTACT_COUNT, e)] = 0u;
    su[rs_ix(SU_INVALID, e)] = 0u;
    su[rs_ix(SU_KEY0, e)] = key.x;
    su[rs_ix(SU_KEY1, e)] = key.y;
    su[rs_ix(SU_CMD_BITS, e)] = gear_bit;
    su[rs_ix(SU_PREV_CMD_BITS, e)] = gear_bit;
    su[rs_ix(SU_SINCE_ACTION, e)] = delay;
    su[rs_ix(SU_PROBE_SINCE, e)] = PROBE_NONE;
    su[rs_ix(SU_FIRST_CONTACT, e)] = TICK_NONE;
    su[rs_ix(SU_STILL_SINCE, e)] = TICK_NONE;
    su[rs_ix(SU_END_REASON, e)] = 0u;
    su[rs_ix(SU_END_TICK, e)] = TICK_NONE;
    for (var c = 0u; c < 6u; c++) {
        sf[rs_ix(SF_TD + c, e)] = 0.0;
    }
    sf[rs_ix(SF_MDOT_LAST, e)] = 0.0;
}

fn rs_key(e: u32) -> vec2<u32> {
    return vec2<u32>(rin_u[rs_ix(RIN_KEY0, e)], rin_u[rs_ix(RIN_KEY1, e)]);
}

// The explicit reset of env `e` from input row `r` of a reset input of
// `stride` rows: the given kinematics (Decision 12), then the params.
fn rs_explicit(e: u32, r: u32, stride: u32) {
    let k = ResetKin(
        vec3<f32>(
            rin_f[rin_ix(RIN_POS, r, stride)],
            rin_f[rin_ix(RIN_POS + 1u, r, stride)],
            rin_f[rin_ix(RIN_POS + 2u, r, stride)],
        ),
        vec3<f32>(
            rin_f[rin_ix(RIN_VEL, r, stride)],
            rin_f[rin_ix(RIN_VEL + 1u, r, stride)],
            rin_f[rin_ix(RIN_VEL + 2u, r, stride)],
        ),
        vec4<f32>(
            rin_f[rin_ix(RIN_Q, r, stride)],
            rin_f[rin_ix(RIN_Q + 1u, r, stride)],
            rin_f[rin_ix(RIN_Q + 2u, r, stride)],
            rin_f[rin_ix(RIN_Q + 3u, r, stride)],
        ),
        vec3<f32>(
            rin_f[rin_ix(RIN_OMEGA, r, stride)],
            rin_f[rin_ix(RIN_OMEGA + 1u, r, stride)],
            rin_f[rin_ix(RIN_OMEGA + 2u, r, stride)],
        ),
        rin_f[rin_ix(RIN_PROP, r, stride)],
        rin_f[rin_ix(RIN_GEAR_POS, r, stride)],
    );
    let key = vec2<u32>(rin_u[rin_ix(RIN_KEY0, r, stride)], rin_u[rin_ix(RIN_KEY1, r, stride)]);
    rs_apply(
        e,
        k,
        key,
        rin_u[rin_ix(RIN_DELAY_TICKS, r, stride)],
        rin_u[rin_ix(RIN_GEAR_DEPLOY, r, stride)] != 0u,
    );
    rs_write_params(e, r, stride);
}

@compute @workgroup_size(64)
fn reset_explicit_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    rs_explicit(e, e, U.n_envs);
}

// The env of compact row `r` of an indexed reset (`U.n_rows` rows).
fn rs_row_env(r: u32) -> u32 {
    return rin_u[rin_ix(RIN_ENV_ID, r, U.n_rows)];
}

// The indexed reset, one invocation per compact row `r < U.n_rows`: the
// explicit reset of env `rin_u[RIN_ENV_ID * n_rows + r]` from row `r`. The
// host checks that the env ids are distinct and below N.
@compute @workgroup_size(64)
fn reset_indexed_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= U.n_rows) {
        return;
    }
    let e = rs_row_env(r);
    if (e >= U.n_envs) {
        return;
    }
    rs_explicit(e, r, U.n_rows);
}

// Masked parameter write, effective at once: the PF_* rows, SU_IGN_TICKS,
// SU_DELAY_TICKS, SU_LOSS_ONSET_TICK and SU_GEAR_LOCK_FAILS only.
@compute @workgroup_size(64)
fn write_params_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    rs_write_params(e, e, U.n_envs);
}

// Four uniforms of reset block `b` of env `e` in episode `episode`.
fn rs_u4(key: vec2<u32>, e: u32, episode: u32, b: u32) -> vec4<f32> {
    let x = philox4x32_10(vec4<u32>(e, episode, 0u, (PURPOSE_RESET << 24u) | b), key);
    return vec4<f32>(u01(x.x), u01(x.y), u01(x.z), u01(x.w));
}

// (sin, cos) of 2πu for u in [0, 1). The turn is reduced exactly to the
// nearest quarter, t = u - q/4 with |t| <= 1/8 (u has 24 fractional bits),
// and x = 2πt in [-π/4, π/4] goes through Taylor polynomials (truncation
// below 2e-9). Unlike the builtins, whose WGSL error bound is absolute
// (2^-11), this keeps the result accurate relative to its size near the zero
// crossings, where a 500 m offset would otherwise lose ~1e-4 m.
fn rs_turn(u: f32) -> vec2<f32> {
    let qf = round(4.0 * u);
    let x = 6.283185307179586 * (u - 0.25 * qf);
    let x2 = x * x;
    let s = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0)))));
    let c = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0)))));
    switch (u32(qf) & 3u) {
        case 1u: {
            return vec2<f32>(c, -s);
        }
        case 2u: {
            return vec2<f32>(-s, -c);
        }
        case 3u: {
            return vec2<f32>(-c, s);
        }
        default: {
            return vec2<f32>(s, c);
        }
    }
}

// Scale factor 1 + f (2u - 1), in [1 - f, 1 + f).
fn rs_scale(f: f32, u: f32) -> f32 {
    return 1.0 + f * (2.0 * u - 1.0);
}

// The Task 9 sampling table (`cpu::reset::sample_init`) in f32. The position
// is the point `alt` above the sphere on the ray through the offset point:
// with s = sqrt(d_e^2 + d_n^2 + RE^2), p_e = d_e (RE + alt)/s,
// p_n = d_n (RE + alt)/s and p_u = RE (alt - (d_e^2 + d_n^2)/(RE + s))/s,
// which avoids the f32 cancellation of RE (RE + alt)/s - RE. The attitude is
// `q0` tilted by `tilt` about Up x h, h = N cos az + E sin az, as in
// `PadFrame::initial_state`.
@compute @workgroup_size(64)
fn reset_sample_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    let key = rs_key(e);
    let episode = su[rs_ix(SU_EPISODE, e)] + 1u;
    let u0 = rs_u4(key, e, episode, 0u);
    let u1 = rs_u4(key, e, episode, 1u);
    let u2 = rs_u4(key, e, episode, 2u);
    let u3 = rs_u4(key, e, episode, 3u);
    let u4 = rs_u4(key, e, episode, 4u);

    // Block 0: altitude, descent and the horizontal offset.
    let alt = RS.a.x + RS.a.y * u0.x;
    let descent = RS.a.z + RS.a.w * u0.y;
    let r = RS.b.x * sqrt(u0.z);
    let th = rs_turn(u0.w);
    let de = r * th.x;
    let dn = r * th.y;
    let d2 = de * de + dn * dn;
    let s = sqrt(d2 + RE * RE);
    let scale = (RE + alt) / s;

    // Block 1: attitude and body rates.
    let tilt = RS.b.y * u1.x;
    let az = rs_turn(u1.y);
    let axis = normalize(vec3<f32>(-az.y, az.x, 0.0));
    let half = 0.5 * tilt;
    let qt = vec4<f32>(cos(half), sin(half) * axis);
    let w_max = RS.b.z;

    // Block 2: propellant and horizontal velocity.
    let hs = RS.b.w * sqrt(u2.y);
    let phi = rs_turn(u2.z);

    let k = ResetKin(
        vec3<f32>(de * scale, dn * scale, RE * (alt - d2 / (RE + s)) / s),
        vec3<f32>(hs * phi.x, hs * phi.y, -descent),
        q_norm(q_mul(qt, RS.q0)),
        vec3<f32>(0.0, w_max * (2.0 * u1.z - 1.0), w_max * (2.0 * u1.w - 1.0)),
        RS.c.x + RS.c.y * u2.x,
        RS.c.z,
    );

    // Blocks 3 and 4: params (nominal unless sampled), wind and delays.
    for (var j = 0u; j < 5u; j++) {
        let v = RS.nominal[j];
        pf[rs_ix(4u * j, e)] = v.x;
        pf[rs_ix(4u * j + 1u, e)] = v.y;
        pf[rs_ix(4u * j + 2u, e)] = v.z;
        pf[rs_ix(4u * j + 3u, e)] = v.w;
    }
    let aero = rs_scale(RS.d.w, u3.w);
    let wind = RS.e.x * sqrt(u4.x);
    let psi = rs_turn(u4.y);
    let dry = RS.nominal[PF_DRY_MASS / 4u][PF_DRY_MASS % 4u];
    let thrust = RS.nominal[PF_THRUST_VAC / 4u][PF_THRUST_VAC % 4u];
    let isp = RS.nominal[PF_ISP_VAC / 4u][PF_ISP_VAC % 4u];
    let tau = RS.nominal[PF_THROTTLE_TAU / 4u][PF_THROTTLE_TAU % 4u];
    pf[rs_ix(PF_DRY_MASS, e)] = dry * rs_scale(RS.d.x, u3.x);
    pf[rs_ix(PF_THRUST_VAC, e)] = thrust * rs_scale(RS.d.y, u3.y);
    pf[rs_ix(PF_ISP_VAC, e)] = isp * rs_scale(RS.d.z, u3.z);
    pf[rs_ix(PF_CA_SCALE, e)] = aero;
    pf[rs_ix(PF_CN_SCALE, e)] = aero;
    pf[rs_ix(PF_WIND, e)] = wind * psi.x;
    pf[rs_ix(PF_WIND + 1u, e)] = wind * psi.y;
    pf[rs_ix(PF_WIND + 2u, e)] = 0.0;
    pf[rs_ix(PF_THROTTLE_TAU, e)] = tau * rs_scale(RS.e.y, u4.z);
    // delay_ticks = round(cmd_delay_s * hz), half away from zero as f64::round.
    let delay = u32(floor(RS.c.w * u4.w * U.hz + 0.5));
    su[rs_ix(SU_IGN_TICKS, e)] = rin_u[rs_ix(RIN_IGN_TICKS, e)];
    su[rs_ix(SU_DELAY_TICKS, e)] = delay;
    su[rs_ix(SU_LOSS_ONSET_TICK, e)] = rin_u[rs_ix(RIN_LOSS_ONSET_TICK, e)];
    su[rs_ix(SU_GEAR_LOCK_FAILS, e)] = rin_u[rs_ix(RIN_GEAR_LOCK_FAILS, e)];

    rs_apply(e, k, key, delay, k.gear_pos >= 0.5);
}
