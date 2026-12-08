// sched: the step entry points and split scheduling (Piano 5b-perf
// Decisions 2-4). `step_kernel` runs env `gid.x`. With the split on, the
// backend instead runs `classify_kernel` and then `step_sched_kernel` before
// every step chunk: classify lists the envs that may need contact sub-steps,
// and the step dispatch runs that list first (its warps share the contact
// cost) and then every env that is not listed. The list only chooses which
// thread runs which env: every env runs the same `step_env(e)` once per
// chunk, and no physics value reads `sched`.

// [0] count, [1] pad, [2, 2 + cap) list, [2 + cap, 2 + cap + n_envs) listed
// flags, with cap = n_envs rounded up to WORKGROUP_SIZE. Only `step_sched_kernel`
// and `classify_kernel` bind it; the host clears words 0-1 before each
// classify.
@group(0) @binding(13) var<storage, read_write> sched: array<atomic<u32>>;

const SCHED_LIST: u32 = 2u;

// The list capacity: n_envs rounded up to WORKGROUP_SIZE, so every env fits.
fn sched_cap() -> u32 {
    return (U.n_envs + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE * WORKGROUP_SIZE;
}

// Unsplit step: thread e runs env e.
@compute @workgroup_size(64)
fn step_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < U.n_envs) {
        step_env(gid.x);
    }
}

// Split step over cap + n_envs threads. List region: thread g < cap runs
// list[g] when g < count. Bulk region: thread g >= cap runs env g - cap when
// it exists and was not listed. One call site, so `step_env` is inlined once.
@compute @workgroup_size(64)
fn step_sched_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    let cap = sched_cap();
    var e = 0u;
    var run = false;
    if (g < cap) {
        if (g < atomicLoad(&sched[0])) {
            e = atomicLoad(&sched[SCHED_LIST + g]);
            run = true;
        }
    } else {
        e = g - cap;
        run = e < U.n_envs && atomicLoad(&sched[SCHED_LIST + cap + e]) == 0u;
    }
    if (run) {
        step_env(e);
    }
}

// Lists env e when it may need contact sub-steps during the next
// U.n_substeps ticks (Decision 4): it is not frozen, its gear is deployed or
// commanded, and the lowest intact foot of a deployed gear lies below
// GATE + (|v| + |ω_rel|·L)·T + 25·T² + 1 m, with T = n_substeps·dt. A wrong
// answer only costs speed. Every e < n_envs stores its flag (0 or 1)
// unconditionally, so a flag of an earlier chunk never survives (the
// invariant that makes the 8-byte clear correct, Decision 3).
@compute @workgroup_size(64)
fn classify_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= U.n_envs) {
        return;
    }
    let cap = sched_cap();
    var flag = 0u;
    let flags = su[dyn_ix(SU_FLAGS, e)];
    let frozen = (flags & FLAG_NONFINITE) != 0u
        || (U.freeze_on_end != 0u && su[dyn_ix(SU_END_REASON, e)] != 0u);
    let gear = sf[dyn_ix(SF_GEAR_POS, e)] > 0.0
        || (su[dyn_ix(SU_CMD_BITS, e)] & CMD_BIT_GEAR) != 0u;
    if (!frozen && gear) {
        let p = dyn_ld3(SF_POS, e);
        let v = dyn_ld3(SF_VEL, e);
        let q = vec4<f32>(
            sf[dyn_ix(SF_Q, e)],
            sf[dyn_ix(SF_Q + 1u, e)],
            sf[dyn_ix(SF_Q + 2u, e)],
            sf[dyn_ix(SF_Q + 3u, e)],
        );
        let w = dyn_ld3(SF_OMEGA, e);
        let mp = mass_props(sf[dyn_ix(SF_PROP, e)], dyn_pf(PF_DRY_MASS, e), dyn_pf(PF_DRY_CG_X, e), dyn_pf(PF_INERTIA_SCALE, e));
        let b = BodyArgs(p, v, q, w - earth_rate_body(q), mp.cg_x);
        let low = lowest_intact_foot_alt(b, 1.0, flags);
        let t = f32(U.n_substeps) * U.dt;
        let reach = (length(v) + length(b.w_rel_b) * tabv(TAB_FOOT_LEVER_M)) * t + 25.0 * t * t;
        if (low < tabv(TAB_CONTACT_GATE_M) + reach + 1.0) {
            let slot = atomicAdd(&sched[0], 1u);
            if (slot < cap) {
                atomicStore(&sched[SCHED_LIST + slot], e);
                flag = 1u;
            }
        }
    }
    atomicStore(&sched[SCHED_LIST + cap + e], flag);
}
