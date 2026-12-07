// obs: the fixed 32-float observation block, with Philox measurement noise
// from blocks `(env, episode, tick, PURPOSE_OBS << 24 | b)`, b = 0..4, and
// the 24-float noise-free signal row, both in the row-major output rows
// `obs[env * OUT_DIM + k]` (observation in 0..OBS_DIM, signals after it).
// Mirrors `cpu::obs::observe` and `cpu::obs::signals` in f32.

fn ob_ix(f: u32, e: u32) -> u32 {
    return f * U.n_envs + e;
}

fn ob_sf3(f: u32, e: u32) -> vec3<f32> {
    return vec3<f32>(sf[ob_ix(f, e)], sf[ob_ix(f + 1u, e)], sf[ob_ix(f + 2u, e)]);
}

fn ob_put(e: u32, k: u32, x: f32) {
    obs[e * OUT_DIM + k] = x;
}

fn sig_put(e: u32, k: u32, x: f32) {
    obs[e * OUT_DIM + OBS_DIM + k] = x;
}

fn sig_put3(e: u32, k: u32, v: vec3<f32>) {
    sig_put(e, k, v.x);
    sig_put(e, k + 1u, v.y);
    sig_put(e, k + 2u, v.z);
}

fn ob_put3(e: u32, k: u32, v: vec3<f32>) {
    ob_put(e, k, v.x);
    ob_put(e, k + 1u, v.y);
    ob_put(e, k + 2u, v.z);
}

fn ob_normals(key: vec2<u32>, e: u32, episode: u32, tick: u32, b: u32) -> vec4<f32> {
    return normals4(key, vec4<u32>(e, episode, tick, (PURPOSE_OBS << 24u) | b));
}

// Normals n[0..16] = n0..n3: position n[0..3], velocity n[3..6], attitude
// n[6..9] (q ⊗ (1, σ n / 2), normalized), gyro n[9..12], specific force
// n[12..15] and the foot altitude n[15]. OBS_FOOT_ALT is the lowest of the
// four feet at the current gear position, OBS_TILT the angle between body x
// and the local up at the CG.
fn obs_write(e: u32) {
    let tick = su[ob_ix(SU_TICK, e)];
    let episode = su[ob_ix(SU_EPISODE, e)];
    let key = vec2<u32>(su[ob_ix(SU_KEY0, e)], su[ob_ix(SU_KEY1, e)]);
    let n0 = ob_normals(key, e, episode, tick, 0u);
    let n1 = ob_normals(key, e, episode, tick, 1u);
    let n2 = ob_normals(key, e, episode, tick, 2u);
    let n3 = ob_normals(key, e, episode, tick, 3u);

    let p = ob_sf3(SF_POS, e) + ob_sf3(SF_POS_LO, e);
    let v = ob_sf3(SF_VEL, e) + ob_sf3(SF_VEL_LO, e);
    let q = vec4<f32>(
        sf[ob_ix(SF_Q, e)],
        sf[ob_ix(SF_Q + 1u, e)],
        sf[ob_ix(SF_Q + 2u, e)],
        sf[ob_ix(SF_Q + 3u, e)],
    );
    let w = ob_sf3(SF_OMEGA, e);
    let prop = sf[ob_ix(SF_PROP, e)] + sf[ob_ix(SF_PROP_LO, e)];
    let gear_pos = sf[ob_ix(SF_GEAR_POS, e)];

    ob_put3(e, OBS_POS, p + pf[ob_ix(PF_SIGMA_POS, e)] * n0.xyz);
    ob_put3(e, OBS_VEL, v + pf[ob_ix(PF_SIGMA_VEL, e)] * vec3<f32>(n0.w, n1.x, n1.y));
    let h = 0.5 * pf[ob_ix(PF_SIGMA_ATT, e)];
    let qn = q_norm(q_mul(q, vec4<f32>(1.0, h * n1.z, h * n1.w, h * n2.x)));
    ob_put(e, OBS_Q, qn.x);
    ob_put(e, OBS_Q + 1u, qn.y);
    ob_put(e, OBS_Q + 2u, qn.z);
    ob_put(e, OBS_Q + 3u, qn.w);
    ob_put3(e, OBS_OMEGA, w + pf[ob_ix(PF_SIGMA_GYRO, e)] * n2.yzw);
    ob_put3(e, OBS_SPEC_FORCE, ob_sf3(SF_SPEC_FORCE, e) + pf[ob_ix(PF_SIGMA_ACCEL, e)] * n3.xyz);
    ob_put(e, OBS_PROP, prop);
    ob_put(e, OBS_THROTTLE, sf[ob_ix(SF_THR_LEVEL, e)]);
    ob_put(e, OBS_GIMBAL, sf[ob_ix(SF_GIMBAL, e)]);
    ob_put(e, OBS_GIMBAL + 1u, sf[ob_ix(SF_GIMBAL + 1u, e)]);
    ob_put(e, OBS_GEAR_POS, gear_pos);

    let mp = mass_props(
        prop,
        pf[ob_ix(PF_DRY_MASS, e)],
        pf[ob_ix(PF_DRY_CG_X, e)],
        pf[ob_ix(PF_INERTIA_SCALE, e)],
    );
    let b = BodyArgs(p, v, q, w - earth_rate_body(q), mp.cg_x);
    var foot = 1.0e9;
    for (var k = 0u; k < 4u; k++) {
        foot = min(foot, gear_point_alt(b, foot_body(k, gear_pos)));
    }
    ob_put(e, OBS_FOOT_ALT, foot + pf[ob_ix(PF_SIGMA_ALT, e)] * n3.w);
    ob_put(e, OBS_ALT, alt_sphere(p));
    let bx = q_rot(q, vec3<f32>(1.0, 0.0, 0.0));
    let up = local_up(p);
    ob_put(e, OBS_TILT, atan2(length(cross(bx, up)), dot(bx, up)));

    ob_put(e, OBS_LEG_LOAD, sf[ob_ix(SF_LEG_LOAD, e)]);
    ob_put(e, OBS_LEG_LOAD + 1u, sf[ob_ix(SF_LEG_LOAD + 1u, e)]);
    ob_put(e, OBS_LEG_LOAD + 2u, sf[ob_ix(SF_LEG_LOAD + 2u, e)]);
    ob_put(e, OBS_LEG_LOAD + 3u, sf[ob_ix(SF_LEG_LOAD + 3u, e)]);
    ob_put(e, OBS_CONTACT_COUNT, f32(su[ob_ix(SU_CONTACT_COUNT, e)]));
    ob_put(e, OBS_FLAGS, f32(su[ob_ix(SU_FLAGS, e)]));
    ob_put(e, OBS_T, ticks_to_seconds(tick));
    ob_put(e, OBS_INVALID, f32(su[ob_ix(SU_INVALID, e)]));

    // Signals: truth state, the tilt as OBS_TILT, the Earth-relative rate
    // and its transverse part, the lowest intact foot, the foot-plane
    // offset, propellant and the last mass flow, the monitor (times -1 for
    // none) and the touchdown snapshot.
    let flags = su[ob_ix(SU_FLAGS, e)];
    sig_put3(e, SIG_POS, p);
    sig_put3(e, SIG_VEL, v);
    sig_put(e, SIG_TILT, atan2(length(cross(bx, up)), dot(bx, up)));
    sig_put(e, SIG_RATE, length(b.w_rel_b));
    sig_put(e, SIG_RATE_T, length(b.w_rel_b.yz));
    sig_put(e, SIG_ALT, alt_sphere(p));
    sig_put(e, SIG_FOOT_ALT, lowest_intact_foot_alt(b, gear_pos, flags));
    sig_put(e, SIG_FOOT_OFFSET, foot_plane_offset(p, q, mp.cg_x));
    sig_put(e, SIG_PROP, prop);
    sig_put(e, SIG_MDOT, sf[ob_ix(SF_MDOT_LAST, e)]);
    sig_put(e, SIG_END_REASON, f32(su[ob_ix(SU_END_REASON, e)]));
    sig_put(e, SIG_END_T, tick_time(su[ob_ix(SU_END_TICK, e)]));
    sig_put(e, SIG_FIRST_CONTACT_T, tick_time(su[ob_ix(SU_FIRST_CONTACT, e)]));
    sig_put3(e, SIG_TD_VZ, ob_sf3(SF_TD, e));
    sig_put3(e, SIG_TD_VZ + 3u, ob_sf3(SF_TD + 3u, e));
    sig_put(e, SIG_T, ticks_to_seconds(tick));
}

// Every env (after a step).
@compute @workgroup_size(64)
fn obs_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= U.n_envs) {
        return;
    }
    obs_write(e);
}

// Only the envs of the reset mask in `rin_u` (after a reset), so the other
// envs keep their observation, as on the CPU backend.
@compute @workgroup_size(64)
fn obs_masked_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    obs_write(e);
}

// Only the envs of the compact rows of an indexed reset, one invocation per
// row `r < U.n_rows` (env `rin_u[RIN_ENV_ID * n_rows + r]`). The masked
// kernel above cannot serve a compact upload: it reads `rin_u[RIN_MASK * N + e]`.
@compute @workgroup_size(64)
fn obs_indexed_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= U.n_rows) {
        return;
    }
    let e = rs_row_env(r);
    if (e >= U.n_envs) {
        return;
    }
    obs_write(e);
}
