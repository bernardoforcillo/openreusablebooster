// reset: masked explicit reset and parameter writes. The host fills the
// field-major `rin_f` (initial state and params) and `rin_u` (mask, key,
// ignition and delay ticks, gear bit); only envs with
// `rin_u[RIN_MASK * N + i] != 0` are touched.

fn rs_ix(f: u32, e: u32) -> u32 {
    return f * U.n_envs + e;
}

fn rs_masked(e: u32) -> bool {
    return e < U.n_envs && rin_u[rs_ix(RIN_MASK, e)] != 0u;
}

// The PF_* rows and the integer timing parameters of env `e`.
fn rs_write_params(e: u32) {
    for (var k = 0u; k < PF_COUNT; k++) {
        pf[rs_ix(k, e)] = rin_f[rs_ix(RIN_PARAMS + k, e)];
    }
    su[rs_ix(SU_IGN_TICKS, e)] = rin_u[rs_ix(RIN_IGN_TICKS, e)];
    su[rs_ix(SU_DELAY_TICKS, e)] = rin_u[rs_ix(RIN_DELAY_TICKS, e)];
}

// Decision 12: the given kinematics and params; tick 0, episode + 1; flags,
// counts, leg loads, specific force and the compensation residuals cleared;
// gimbal 0, throttle off; cmd = prev_cmd = SAFE with the gear bit, held from
// the first tick (since_action = delay_ticks); no probe contact.
@compute @workgroup_size(64)
fn reset_explicit_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    for (var k = 0u; k < 3u; k++) {
        sf[rs_ix(SF_POS + k, e)] = rin_f[rs_ix(RIN_POS + k, e)];
        sf[rs_ix(SF_VEL + k, e)] = rin_f[rs_ix(RIN_VEL + k, e)];
        sf[rs_ix(SF_OMEGA + k, e)] = rin_f[rs_ix(RIN_OMEGA + k, e)];
        sf[rs_ix(SF_SPEC_FORCE + k, e)] = 0.0;
        sf[rs_ix(SF_POS_LO + k, e)] = 0.0;
        sf[rs_ix(SF_VEL_LO + k, e)] = 0.0;
    }
    for (var k = 0u; k < 4u; k++) {
        sf[rs_ix(SF_Q + k, e)] = rin_f[rs_ix(RIN_Q + k, e)];
        sf[rs_ix(SF_LEG_LOAD + k, e)] = 0.0;
    }
    for (var k = 0u; k < 2u; k++) {
        sf[rs_ix(SF_GIMBAL + k, e)] = 0.0;
        sf[rs_ix(SF_CMD_GIMBAL + k, e)] = 0.0;
        sf[rs_ix(SF_PREV_GIMBAL + k, e)] = 0.0;
    }
    sf[rs_ix(SF_PROP, e)] = rin_f[rs_ix(RIN_PROP, e)];
    sf[rs_ix(SF_PROP_LO, e)] = 0.0;
    sf[rs_ix(SF_THR_LEVEL, e)] = 0.0;
    sf[rs_ix(SF_GEAR_POS, e)] = rin_f[rs_ix(RIN_GEAR_POS, e)];
    sf[rs_ix(SF_CMD_THROTTLE, e)] = 0.0;
    sf[rs_ix(SF_PREV_THROTTLE, e)] = 0.0;

    let gear_bit = select(0u, CMD_BIT_GEAR, rin_u[rs_ix(RIN_GEAR_DEPLOY, e)] != 0u);
    su[rs_ix(SU_TICK, e)] = 0u;
    su[rs_ix(SU_EPISODE, e)] = su[rs_ix(SU_EPISODE, e)] + 1u;
    su[rs_ix(SU_ON_TICKS, e)] = 0u;
    su[rs_ix(SU_LIT, e)] = 0u;
    su[rs_ix(SU_FLAGS, e)] = 0u;
    su[rs_ix(SU_CONTACT_COUNT, e)] = 0u;
    su[rs_ix(SU_INVALID, e)] = 0u;
    su[rs_ix(SU_KEY0, e)] = rin_u[rs_ix(RIN_KEY0, e)];
    su[rs_ix(SU_KEY1, e)] = rin_u[rs_ix(RIN_KEY1, e)];
    su[rs_ix(SU_CMD_BITS, e)] = gear_bit;
    su[rs_ix(SU_PREV_CMD_BITS, e)] = gear_bit;
    su[rs_ix(SU_SINCE_ACTION, e)] = rin_u[rs_ix(RIN_DELAY_TICKS, e)];
    su[rs_ix(SU_PROBE_SINCE, e)] = PROBE_NONE;
    rs_write_params(e);
}

// Masked parameter write, effective at once: the PF_* rows, SU_IGN_TICKS and
// SU_DELAY_TICKS only.
@compute @workgroup_size(64)
fn write_params_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (!rs_masked(e)) {
        return;
    }
    rs_write_params(e);
}
