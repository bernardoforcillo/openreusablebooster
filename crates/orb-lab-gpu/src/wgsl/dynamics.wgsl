// dynamics: the step of one env (`step_env`). One invocation per env runs U.n_substeps ticks
// of the 11-point algorithm of `cpu::dynamics::substep` (Task 8), holding the
// sanitized command across them (Decision 11). Each tick integrates
// tick-local f32 increments with RK4 (n_sub sub-steps in contact ticks,
// Decision 17) and adds them to the state once, with compensated (TwoSum)
// sums for position, velocity and propellant (Decision 18).

// Rigid-body state of one stage.
struct Body {
    p: vec3<f32>,
    v: vec3<f32>,
    q: vec4<f32>,
    w: vec3<f32>,
    prop: f32,
}

// Tick-local increments: p = p0 + dp, v = v0 + dv, q = q0 ⊗ dq, w = w0 + dw,
// prop = prop0 + dprop. As a time derivative, `dq` is d(dq)/dt.
struct Delta {
    dp: vec3<f32>,
    dv: vec3<f32>,
    dq: vec4<f32>,
    dw: vec3<f32>,
    dprop: f32,
}

// Loads and constants held for one tick (`cpu::dynamics::StageConst`), plus
// the per-env parameters the derivative needs.
struct StageConst {
    mass: f32,
    cg_x: f32,
    inertia: vec3<f32>,
    thrust_f_b: vec3<f32>,
    thrust_t_b: vec3<f32>,
    mdot: f32,
    gear_pos: f32,
    // The gear is locked after this tick's actuator update.
    locked: bool,
    flags: u32,
    wind: vec3<f32>,
    ca_scale: f32,
    cn_scale: f32,
}

// One derivative evaluation and the specific force
// (thrust + aero + q⁻¹·contact)/mass (Decision 6).
struct StageEval {
    d: Delta,
    spec_f_b: vec3<f32>,
}

// The increments after one RK4 step and the specific force of its stage 1.
struct RkOut {
    d: Delta,
    spec_f_b: vec3<f32>,
}

// Derivative at the stage state `s` (`cpu::dynamics::stage_derivative`):
// aero on v - wind with the gear increment, gravity, frame terms and gear
// contact, all evaluated at `s`. Its `dq` is the rate quaternion
// (0, ω_rel/2), so that d(dq)/dt = dq ⊗ rate.
fn deriv(s: Body, k: StageConst) -> StageEval {
    let air = atmosphere(alt_sphere(s.p));
    let v_rel_b = q_rot_inv(s.q, s.v - k.wind);
    let aero = aero_loads(AeroArgs(v_rel_b, air.x, air.w, k.cg_x, k.ca_scale, k.cn_scale, k.gear_pos));
    let w_rel = s.w - earth_rate_body(s.q);
    let c = gear_contact_locked(BodyArgs(s.p, s.v, s.q, w_rel, k.cg_x), k.locked, k.flags);
    let f_b = k.thrust_f_b + aero.f_b;
    let force = q_rot(s.q, f_b) + c.f_enu;
    let torque = k.thrust_t_b + aero.t_b + c.t_b;
    let rhs = torque - cross(s.w, k.inertia * s.w);
    var d: Delta;
    d.dp = s.v;
    d.dv = force / k.mass + gravity_enu(s.p) + frame_accel(s.p, s.v);
    d.dq = vec4<f32>(0.0, 0.5 * w_rel);
    d.dw = rhs / k.inertia;
    d.dprop = -k.mdot;
    return StageEval(d, (f_b + q_rot_inv(s.q, c.f_enu)) / k.mass);
}

// The stage state of the increments `d` (whose `dq` is normalized).
fn dyn_stage(x0: Body, d: Delta) -> Body {
    return Body(x0.p + d.dp, x0.v + d.dv, q_norm(q_mul(x0.q, d.dq)), x0.w + d.dw, x0.prop + d.dprop);
}

// Time derivative of the increments at the stage increments `d`.
fn dyn_rate(d: Delta, x0: Body, k: StageConst) -> StageEval {
    var e = deriv(dyn_stage(x0, d), k);
    e.d.dq = q_mul(d.dq, e.d.dq);
    return e;
}

// d + h·r with the rotation increment renormalized (`rk4_step`'s `advance`
// and final sum).
fn dyn_add(d: Delta, r: Delta, h: f32) -> Delta {
    return Delta(d.dp + r.dp * h, d.dv + r.dv * h, q_norm(d.dq + r.dq * h), d.dw + r.dw * h, d.dprop + r.dprop * h);
}

// One classic RK4 step of length h on the increments, as `sim_core::rk4_step`
// does on the state.
fn rk4_delta(x0: Body, d: Delta, k: StageConst, h: f32) -> RkOut {
    let e1 = dyn_rate(d, x0, k);
    let k1 = e1.d;
    let k2 = dyn_rate(dyn_add(d, k1, 0.5 * h), x0, k).d;
    let k3 = dyn_rate(dyn_add(d, k2, 0.5 * h), x0, k).d;
    let k4 = dyn_rate(dyn_add(d, k3, h), x0, k).d;
    var sum: Delta;
    sum.dp = k1.dp + 2.0 * k2.dp + 2.0 * k3.dp + k4.dp;
    sum.dv = k1.dv + 2.0 * k2.dv + 2.0 * k3.dv + k4.dv;
    sum.dq = k1.dq + 2.0 * k2.dq + 2.0 * k3.dq + k4.dq;
    sum.dw = k1.dw + 2.0 * k2.dw + 2.0 * k3.dw + k4.dw;
    sum.dprop = k1.dprop + 2.0 * k2.dprop + 2.0 * k3.dprop + k4.dprop;
    return RkOut(dyn_add(d, sum, h / 6.0), e1.spec_f_b);
}

// Index of field `f` of env `e` in a field-major buffer.
fn dyn_ix(f: u32, e: u32) -> u32 {
    return f * U.n_envs + e;
}

fn dyn_ld3(f: u32, e: u32) -> vec3<f32> {
    return vec3<f32>(sf[dyn_ix(f, e)], sf[dyn_ix(f + 1u, e)], sf[dyn_ix(f + 2u, e)]);
}

fn dyn_st3(f: u32, e: u32, v: vec3<f32>) {
    sf[dyn_ix(f, e)] = v.x;
    sf[dyn_ix(f + 1u, e)] = v.y;
    sf[dyn_ix(f + 2u, e)] = v.z;
}

fn dyn_pf(f: u32, e: u32) -> f32 {
    return pf[dyn_ix(f, e)];
}

// A compensated vector: value `hi` plus residual `lo`.
struct Comp3 {
    hi: vec3<f32>,
    lo: vec3<f32>,
}

fn add_comp3(hi: vec3<f32>, lo: vec3<f32>, d: vec3<f32>) -> Comp3 {
    let x = add_comp(hi.x, lo.x, d.x);
    let y = add_comp(hi.y, lo.y, d.y);
    let z = add_comp(hi.z, lo.z, d.z);
    return Comp3(vec3<f32>(x.x, y.x, z.x), vec3<f32>(x.y, y.y, z.y));
}

// One env's U.n_substeps ticks; `e < U.n_envs`. The entry points that call
// it (`step_kernel`, `step_sched_kernel`) are in `sched.wgsl`.
fn step_env(e: u32) {
    let dt = U.dt;

    // Load.
    var p = dyn_ld3(SF_POS, e);
    var p_lo = dyn_ld3(SF_POS_LO, e);
    var v = dyn_ld3(SF_VEL, e);
    var v_lo = dyn_ld3(SF_VEL_LO, e);
    var q = vec4<f32>(
        sf[dyn_ix(SF_Q, e)],
        sf[dyn_ix(SF_Q + 1u, e)],
        sf[dyn_ix(SF_Q + 2u, e)],
        sf[dyn_ix(SF_Q + 3u, e)],
    );
    var w = dyn_ld3(SF_OMEGA, e);
    var prop = sf[dyn_ix(SF_PROP, e)];
    var prop_lo = sf[dyn_ix(SF_PROP_LO, e)];
    var level = sf[dyn_ix(SF_THR_LEVEL, e)];
    var level_lo = sf[dyn_ix(SF_THR_LEVEL_LO, e)];
    var gimbal = vec2<f32>(sf[dyn_ix(SF_GIMBAL, e)], sf[dyn_ix(SF_GIMBAL + 1u, e)]);
    var gear_pos = sf[dyn_ix(SF_GEAR_POS, e)];
    var cmd_thr = sf[dyn_ix(SF_CMD_THROTTLE, e)];
    var cmd_gim = vec2<f32>(sf[dyn_ix(SF_CMD_GIMBAL, e)], sf[dyn_ix(SF_CMD_GIMBAL + 1u, e)]);
    var prev_thr = sf[dyn_ix(SF_PREV_THROTTLE, e)];
    var prev_gim = vec2<f32>(sf[dyn_ix(SF_PREV_GIMBAL, e)], sf[dyn_ix(SF_PREV_GIMBAL + 1u, e)]);
    var spec = dyn_ld3(SF_SPEC_FORCE, e);
    var leg = vec4<f32>(
        sf[dyn_ix(SF_LEG_LOAD, e)],
        sf[dyn_ix(SF_LEG_LOAD + 1u, e)],
        sf[dyn_ix(SF_LEG_LOAD + 2u, e)],
        sf[dyn_ix(SF_LEG_LOAD + 3u, e)],
    );

    var tick = su[dyn_ix(SU_TICK, e)];
    var on_ticks = su[dyn_ix(SU_ON_TICKS, e)];
    var lit = su[dyn_ix(SU_LIT, e)];
    var flags = su[dyn_ix(SU_FLAGS, e)];
    var contact_count = su[dyn_ix(SU_CONTACT_COUNT, e)];
    var invalid = su[dyn_ix(SU_INVALID, e)];
    var cmd_bits = su[dyn_ix(SU_CMD_BITS, e)];
    var prev_bits = su[dyn_ix(SU_PREV_CMD_BITS, e)];
    var since = su[dyn_ix(SU_SINCE_ACTION, e)];
    let ign_ticks = su[dyn_ix(SU_IGN_TICKS, e)];
    let delay = su[dyn_ix(SU_DELAY_TICKS, e)];
    let loss_onset_tick = su[dyn_ix(SU_LOSS_ONSET_TICK, e)];
    var probe_since = su[dyn_ix(SU_PROBE_SINCE, e)];
    let lock_fails = su[dyn_ix(SU_GEAR_LOCK_FAILS, e)] != 0u;
    var mon = Monitor(
        su[dyn_ix(SU_FIRST_CONTACT, e)],
        su[dyn_ix(SU_STILL_SINCE, e)],
        su[dyn_ix(SU_END_REASON, e)],
        su[dyn_ix(SU_END_TICK, e)],
    );
    var td = Touchdown(dyn_ld3(SF_TD, e), dyn_ld3(SF_TD + 3u, e));
    var mdot_last = sf[dyn_ix(SF_MDOT_LAST, e)];

    let dry_mass = dyn_pf(PF_DRY_MASS, e);
    let dry_cg_x = dyn_pf(PF_DRY_CG_X, e);
    let inertia_scale = dyn_pf(PF_INERTIA_SCALE, e);
    let thrust_vac = dyn_pf(PF_THRUST_VAC, e);
    let isp_vac = dyn_pf(PF_ISP_VAC, e);
    let ca_scale = dyn_pf(PF_CA_SCALE, e);
    let cn_scale = dyn_pf(PF_CN_SCALE, e);
    let wind = vec3<f32>(dyn_pf(PF_WIND, e), dyn_pf(PF_WIND + 1u, e), dyn_pf(PF_WIND + 2u, e));
    let throttle_tau = dyn_pf(PF_THROTTLE_TAU, e);
    let gimbal_tau = dyn_pf(PF_GIMBAL_TAU, e);
    let loss_factor = dyn_pf(PF_LOSS_FACTOR, e);

    // New actions (Decisions 10 and 11): prev_cmd = cmd, cmd = sanitized,
    // invalid += n (saturating), since_action = 0.
    if (U.new_actions == 1u) {
        let a = e * ACT_DIM;
        let s = sanitize_raw(
            act[a + ACT_ENGINE_ON],
            act[a + ACT_THROTTLE],
            act[a + ACT_GIMBAL_PITCH],
            act[a + ACT_GIMBAL_YAW],
            act[a + ACT_GEAR],
            (cmd_bits & CMD_BIT_GEAR) != 0u,
        );
        prev_thr = cmd_thr;
        prev_gim = cmd_gim;
        prev_bits = cmd_bits;
        cmd_thr = s.cmd.throttle;
        cmd_gim = s.cmd.gimbal;
        cmd_bits = select(0u, CMD_BIT_ENGINE, s.cmd.engine_on)
            | select(0u, CMD_BIT_GEAR, s.cmd.gear_deploy);
        let sum = invalid + s.invalid;
        invalid = select(sum, 0xffffffffu, sum < invalid);
        since = 0u;
    }

    for (var it = 0u; it < U.n_substeps; it++) {
        // (1) A frozen env (non-finite, Decision 15, or ended with
        // freeze_on_end, Piano 5b Decision 11) only advances its tick.
        if ((flags & FLAG_NONFINITE) != 0u || (U.freeze_on_end != 0u && mon.reason != 0u)) {
            tick += 1u;
            continue;
        }

        // (2) Effective command (prev_cmd during the delay), saturating
        // since_action + 1.
        let use_prev = since < delay;
        let eff_thr = select(cmd_thr, prev_thr, use_prev);
        let eff_gim = select(cmd_gim, prev_gim, use_prev);
        let eff_bits = select(cmd_bits, prev_bits, use_prev);
        since = min(since, 0xfffffffeu) + 1u;

        // (3) Mass properties at tick start.
        let mp = mass_props(prop, dry_mass, dry_cg_x, inertia_scale);

        // (4) Actuators.
        gimbal = gimbal_update(gimbal, eff_gim, gimbal_tau, dt);
        let ts = throttle_update(
            ThrottleState(level, level_lo, on_ticks, lit),
            (eff_bits & CMD_BIT_ENGINE) != 0u,
            eff_thr,
            throttle_tau,
            ign_ticks,
            dt,
        );
        level = ts.level;
        level_lo = ts.lo;
        on_ticks = ts.on_ticks;
        lit = ts.lit;
        gear_pos = gear_update(gear_pos, (eff_bits & CMD_BIT_GEAR) != 0u, dt);
        let locked = gear_pos == 1.0 && !lock_fails;

        // (5) Engine at the tick-start ambient pressure, with the thrust loss
        // from loss_onset_tick on; thrust loads.
        let air0 = atmosphere(alt_sphere(p));
        let et = engine_tick(EngineArgs(level, air0.y, prop, thrust_vac, isp_vac, tick, loss_factor, loss_onset_tick, dt));
        let tl = thrust_loads(et.x, gimbal, mp.cg_x);

        // (6) RK4 on tick-local increments: n_sub sub-steps when the gear is
        // locked and the lowest intact foot of the tick-start state is below
        // the gate; stage 1 of the first one gives the specific force.
        // Stage contact gate (Piano 5b-perf Decision 5,
        // `cpu::dynamics::stage_gate_margin_m`): with TAB_STAGE_GATE on, the
        // stages see the gear as locked only when that foot is also below
        // the gate plus 2·dt·(|v| + |ω_rel|·L) + STAGE_GATE_SLACK_M (0.01 m).
        // Above it every stage's contact is exactly zero, and the zeroed
        // ContactOut flows through the same adds.
        var n = 1u;
        var stage_locked = false;
        if (locked) {
            let b0 = BodyArgs(p, v, q, w - earth_rate_body(q), mp.cg_x);
            let low = lowest_intact_foot_alt(b0, gear_pos, flags);
            let gate = tabv(TAB_CONTACT_GATE_M);
            if (low < gate) {
                n = u32(tabv(TAB_CONTACT_NSUB));
            }
            let margin = 2.0 * dt * (length(v) + length(b0.w_rel_b) * tabv(TAB_FOOT_LEVER_M)) + 0.01;
            stage_locked = !(tabv(TAB_STAGE_GATE) > 0.5) || low < gate + margin;
        }
        let k = StageConst(
            mp.mass,
            mp.cg_x,
            mp.inertia,
            tl.f_b,
            tl.t_b,
            et.y,
            gear_pos,
            stage_locked,
            flags,
            wind,
            ca_scale,
            cn_scale,
        );
        let h = dt / f32(n);
        let x0 = Body(p, v, q, w, prop);
        var d: Delta;
        d.dq = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        for (var j = 0u; j < n; j++) {
            let r = rk4_delta(x0, d, k, h);
            if (j == 0u) {
                spec = r.spec_f_b;
            }
            d = r.d;
        }
        // Once per tick: compensated sums, then rate and attitude.
        let cp = add_comp3(p, p_lo, d.dp);
        p = cp.hi;
        p_lo = cp.lo;
        let cv = add_comp3(v, v_lo, d.dv);
        v = cv.hi;
        v_lo = cv.lo;
        let cm = add_comp(prop, prop_lo, d.dprop);
        prop = cm.x;
        prop_lo = cm.y;
        w = w + d.dw;
        q = q_norm(q_mul(q, d.dq));

        // (7) Exhaustion, else prop + prop_lo clamped at 0.
        if (et.z != 0.0) {
            flags |= FLAG_PROP_EXHAUSTED;
            prop = 0.0;
            prop_lo = 0.0;
        } else if (prop < 0.0 || (prop == 0.0 && prop_lo < 0.0)) {
            prop = 0.0;
            prop_lo = 0.0;
        }

        // (8) Post-step gear loads (with the CG of the new propellant mass)
        // and latched events of tick + 1.
        let cg1 = mass_props(prop, dry_mass, dry_cg_x, inertia_scale).cg_x;
        let b1 = BodyArgs(p, v, q, w - earth_rate_body(q), cg1);
        let c1 = gear_contact_locked(b1, locked, flags);
        leg = c1.leg_n;
        contact_count = c1.n_contact;
        let ev = contact_events_locked(b1, gear_pos, locked, c1, tick + 1u, flags, probe_since);
        flags = ev.flags;
        probe_since = ev.probe_since;

        // (9) Non-finite state.
        let qf = finite_f32(q.x) && finite_f32(q.y) && finite_f32(q.z) && finite_f32(q.w);
        if (!(finite3(p) && finite3(v) && qf && finite3(w) && finite_f32(prop))) {
            flags |= FLAG_NONFINITE;
        }
        mdot_last = et.y;

        // (10) Episode monitor of tick + 1, unless the state is non-finite;
        // the touchdown snapshot on the first-contact tick.
        if ((flags & FLAG_NONFINITE) == 0u) {
            let first = mon.first;
            let pt = p + p_lo;
            let vt = v + v_lo;
            mon = monitor_update(mon, MonitorIn(tick + 1u, flags, tilt_of(pt, q), length(vt), length(b1.w_rel_b), et.x <= 0.0));
            if (first == TICK_NONE && mon.first != TICK_NONE) {
                td = touchdown_of(pt, vt, q, b1.w_rel_b, cg1, prop + prop_lo);
            }
        }

        // (11)
        tick += 1u;
    }

    // Store.
    dyn_st3(SF_POS, e, p);
    dyn_st3(SF_POS_LO, e, p_lo);
    dyn_st3(SF_VEL, e, v);
    dyn_st3(SF_VEL_LO, e, v_lo);
    for (var c = 0u; c < 4u; c++) {
        sf[dyn_ix(SF_Q + c, e)] = q[c];
        sf[dyn_ix(SF_LEG_LOAD + c, e)] = leg[c];
    }
    dyn_st3(SF_OMEGA, e, w);
    sf[dyn_ix(SF_PROP, e)] = prop;
    sf[dyn_ix(SF_PROP_LO, e)] = prop_lo;
    sf[dyn_ix(SF_THR_LEVEL, e)] = level;
    sf[dyn_ix(SF_THR_LEVEL_LO, e)] = level_lo;
    sf[dyn_ix(SF_GIMBAL, e)] = gimbal.x;
    sf[dyn_ix(SF_GIMBAL + 1u, e)] = gimbal.y;
    sf[dyn_ix(SF_GEAR_POS, e)] = gear_pos;
    sf[dyn_ix(SF_CMD_THROTTLE, e)] = cmd_thr;
    sf[dyn_ix(SF_CMD_GIMBAL, e)] = cmd_gim.x;
    sf[dyn_ix(SF_CMD_GIMBAL + 1u, e)] = cmd_gim.y;
    sf[dyn_ix(SF_PREV_THROTTLE, e)] = prev_thr;
    sf[dyn_ix(SF_PREV_GIMBAL, e)] = prev_gim.x;
    sf[dyn_ix(SF_PREV_GIMBAL + 1u, e)] = prev_gim.y;
    dyn_st3(SF_SPEC_FORCE, e, spec);

    su[dyn_ix(SU_TICK, e)] = tick;
    su[dyn_ix(SU_ON_TICKS, e)] = on_ticks;
    su[dyn_ix(SU_LIT, e)] = lit;
    su[dyn_ix(SU_FLAGS, e)] = flags;
    su[dyn_ix(SU_CONTACT_COUNT, e)] = contact_count;
    su[dyn_ix(SU_INVALID, e)] = invalid;
    su[dyn_ix(SU_CMD_BITS, e)] = cmd_bits;
    su[dyn_ix(SU_PREV_CMD_BITS, e)] = prev_bits;
    su[dyn_ix(SU_SINCE_ACTION, e)] = since;
    su[dyn_ix(SU_PROBE_SINCE, e)] = probe_since;
    su[dyn_ix(SU_FIRST_CONTACT, e)] = mon.first;
    su[dyn_ix(SU_STILL_SINCE, e)] = mon.still_since;
    su[dyn_ix(SU_END_REASON, e)] = mon.reason;
    su[dyn_ix(SU_END_TICK, e)] = mon.end_tick;
    dyn_st3(SF_TD, e, td.a);
    dyn_st3(SF_TD + 3u, e, td.b);
    sf[dyn_ix(SF_MDOT_LAST, e)] = mdot_last;
}
