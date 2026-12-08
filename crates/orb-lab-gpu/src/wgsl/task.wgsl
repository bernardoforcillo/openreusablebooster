// Device task (Piano 5b-perf Task 4): the action mapping, terminations,
// rewards and observation history of an ORB Lab task, mirroring the host
// managers in `orb-lab/src/{action,termination,reward,obs}.rs`.
//
// A module of its own (`layout` prelude + `task` constants + this file); it
// does not include `common.wgsl`. Everything is driven by the `u32` task
// table encoded from `DeviceTaskSpec` (`T_*`, `SLOT_*`, `TERM_*`, `TH_*`).
//
// Floats live in `u32` buffers as their bits (Decision 9): the state, the
// out rows, the policy actions and the sim actions. Ring frames are copied
// word by word, never through a float operation.

struct TaskUniforms {
    n_envs: u32,
    // Compact rows of the reset and gather kernels.
    n_rows: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> TU: TaskUniforms;
// The backend's output rows `[N][OUT_DIM]`: obs (OBS_DIM) then signals.
@group(0) @binding(1) var<storage, read> rows: array<f32>;
@group(0) @binding(2) var<storage, read> ttab: array<u32>;
@group(0) @binding(3) var<storage, read_write> ts: array<u32>;
@group(0) @binding(4) var<storage, read_write> tout: array<u32>;
@group(0) @binding(5) var<storage, read> pact: array<u32>;
@group(0) @binding(6) var<storage, read_write> sact: array<u32>;
// Pairs `(env id, latency)` of the reset and gather kernels.
@group(0) @binding(7) var<storage, read> ids: array<u32>;
@group(0) @binding(8) var<storage, read_write> gather: array<u32>;

const NAN_BITS: u32 = 0x7fc00000u;
const RAD_TO_DEG: f32 = 57.2957795130823;
const G0_TASK: f32 = 9.80665;

fn tf(i: u32) -> f32 {
    return bitcast<f32>(ttab[i]);
}

fn finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_nan(x: f32) -> bool {
    let b = bitcast<u32>(x);
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}

fn finite_or_zero(x: f32) -> f32 {
    return select(0.0, x, finite(x));
}

// Identity at run time, opaque to the compiler (see `common.wgsl`).
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ ttab[T_OPAQUE_ZERO]);
}

// Compensated (TwoSum) addition, as `add_comp` in `common.wgsl`.
fn add_comp(hi: f32, lo: f32, d: f32) -> vec2<f32> {
    let y = opaque(d + lo);
    let s = opaque(hi + y);
    let bp = opaque(s - hi);
    let av = opaque(s - bp);
    let ea = opaque(hi - av);
    let eb = opaque(y - bp);
    return vec2<f32>(s, ea + eb);
}

// Rust `f32::max(x, lo)` / `min(x, hi)`: a NaN `x` gives the other operand.
fn max_or(x: f32, lo: f32) -> f32 {
    return select(lo, x, x > lo);
}

fn min_or(x: f32, hi: f32) -> f32 {
    return select(hi, x, x < hi);
}

// --------------------------------------------------------------- state

fn st_at(field: u32, e: u32) -> u32 {
    return field * TU.n_envs + e;
}

fn st_u(field: u32, e: u32) -> u32 {
    return ts[st_at(field, e)];
}

fn st_f(field: u32, e: u32) -> f32 {
    return bitcast<f32>(ts[st_at(field, e)]);
}

fn put_u(field: u32, e: u32, v: u32) {
    ts[st_at(field, e)] = v;
}

fn put_f(field: u32, e: u32, v: f32) {
    ts[st_at(field, e)] = bitcast<u32>(v);
}

fn n_terms() -> u32 {
    return ttab[T_N_TERMS];
}

fn f_sum_hi(t: u32) -> u32 {
    return S_FIXED + t;
}

fn f_sum_lo(t: u32) -> u32 {
    return S_FIXED + n_terms() + t;
}

// State field of word `k` of ring entry `slot`.
fn f_ring(slot: u32, k: u32) -> u32 {
    return S_FIXED + 2u * n_terms() + slot * ttab[T_FRAME_DIM] + k;
}

// --------------------------------------------------------------- rows

fn raw(e: u32, k: u32) -> f32 {
    return rows[e * OUT_DIM + k];
}

fn sig(e: u32, k: u32) -> f32 {
    return rows[e * OUT_DIM + OBS_DIM + k];
}

// `obs[OBS_FLAGS] as u32` (saturating; NaN gives 0).
fn raw_flags(e: u32) -> u32 {
    let x = raw(e, OBS_FLAGS);
    if !(x > 0.0) {
        return 0u;
    }
    if x >= 4294967040.0 {
        return 0xffffffffu;
    }
    return u32(x);
}

// --------------------------------------------------------------- actions

// `f32::clamp(x, -1, 1)`: NaN stays NaN, ±inf becomes ±1.
fn clamp1(x: f32) -> f32 {
    if is_nan(x) {
        return x;
    }
    if x > 1.0 {
        return 1.0;
    }
    if x < -1.0 {
        return -1.0;
    }
    return x;
}

// The host's `flag`: NaN if the driving input `v` is NaN, else 1.0 or 0.0, as bits.
fn flag_bits(v: f32, cond: bool) -> u32 {
    if is_nan(v) {
        return NAN_BITS;
    }
    return bitcast<u32>(select(0.0, 1.0, cond));
}

// NaN bits if the input `src` is NaN, else the bits of `v`.
fn nan_or_bits(src: f32, v: f32) -> u32 {
    if is_nan(src) {
        return NAN_BITS;
    }
    return bitcast<u32>(v);
}

fn nan_safe_bits(v: f32) -> u32 {
    if is_nan(v) {
        return NAN_BITS;
    }
    return bitcast<u32>(v);
}

// `ActionManager::process`: the stored action becomes the previous one,
// the clipped policy action the current one, and the sim actions follow.
@compute @workgroup_size(64)
fn action_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if e >= TU.n_envs {
        return;
    }
    var c: array<f32, 4>;
    for (var k = 0u; k < P_ACT_DIM; k++) {
        put_u(S_PREV_ACT + k, e, st_u(S_ACT + k, e));
        let v = clamp1(bitcast<f32>(pact[e * P_ACT_DIM + k]));
        c[k] = v;
        put_u(S_ACT + k, e, nan_safe_bits(v));
    }
    // NaN is decided on the input bits: a driver that assumes no NaN may
    // drop it from a float result.
    let throttle = 0.5 * (c[0] + 1.0);
    let g = tf(T_GIMBAL);
    let a = e * ACT_DIM;
    sact[a + ACT_THROTTLE] = nan_or_bits(c[0], throttle);
    sact[a + ACT_ENGINE_ON] = flag_bits(c[0], throttle > tf(T_CUTOFF));
    sact[a + ACT_GIMBAL_PITCH] = nan_or_bits(c[1], c[1] * g);
    sact[a + ACT_GIMBAL_YAW] = nan_or_bits(c[2], c[2] * g);
    sact[a + ACT_GEAR] = flag_bits(c[3], c[3] > 0.0);
}

// --------------------------------------------------------------- terminations

// `alt > alt0 + m` with `m = m_hi + m_lo` decided exactly (Decision 11).
fn above_alt_margin(alt: f32, alt0: f32) -> bool {
    let th = ttab[T_THRESH];
    let m_hi = tf(th + TH_ALT_M_HI);
    let m_lo = tf(th + TH_ALT_M_LO);
    let s = opaque(alt0 + m_hi);
    let bp = opaque(s - alt0);
    let av = opaque(s - bp);
    let ea = opaque(alt0 - av);
    let eb = opaque(m_hi - bp);
    let err = opaque(ea + eb);
    let d = opaque(alt - s);
    let t = opaque(d - err);
    return t > m_lo;
}

// Returns (reason, landed) of `termination::evaluate`; `steps` already
// counts this step.
fn evaluate(e: u32, steps: u32) -> vec2<u32> {
    let flags = raw_flags(e);
    var nonfinite = (flags & FLAG_NONFINITE) != 0u;
    for (var k = 0u; k < SIG_DIM; k++) {
        if !finite(sig(e, k)) {
            nonfinite = true;
        }
    }
    let th = ttab[T_THRESH];
    var reason = REASON_RUNNING;
    let code = sig(e, SIG_END_REASON);
    if nonfinite {
        reason = REASON_NON_FINITE;
    } else if code >= 2.0 && code <= 6.0 {
        // `f32::round`: half away from zero (code > 0 here).
        reason = u32(floor(code + 0.5));
    } else {
        let px = sig(e, SIG_POS);
        let py = sig(e, SIG_POS + 1u);
        let offset = sqrt(px * px + py * py);
        let oob = offset > tf(th + TH_OOB_OFFSET)
            || above_alt_margin(sig(e, SIG_ALT), st_f(S_ALT0, e))
            || sig(e, SIG_VEL + 2u) > tf(th + TH_OOB_CLIMB);
        if oob {
            reason = REASON_OUT_OF_BOUNDS;
        } else if steps >= ttab[T_MAX_STEPS] {
            reason = REASON_TIMEOUT;
        }
    }
    var landed = 0u;
    if reason == REASON_SETTLED
        && sig(e, SIG_TILT) < tf(th + TH_LANDED_TILT)
        && (flags & FLAG_ANY_LEG_FAILED) == 0u
        && sig(e, SIG_FOOT_OFFSET) <= tf(th + TH_LANDED_OFFSET)
        && sig(e, SIG_TD_PROP) > 0.0 {
        landed = 1u;
    }
    return vec2<u32>(reason, landed);
}

fn is_crash(reason: u32) -> bool {
    return reason == REASON_TIPPED_OVER || reason == REASON_LEG_FAILURE
        || reason == REASON_STRUCTURAL_IMPACT || reason == REASON_OUT_OF_BOUNDS
        || reason == REASON_NON_FINITE;
}

// --------------------------------------------------------------- rewards

fn term_at(t: u32) -> u32 {
    return ttab[T_TERMS] + t * TERM_WORDS;
}

fn term_p(t: u32, i: u32) -> f32 {
    return tf(term_at(t) + TERM_P + i);
}

// The potential Φ of env `e`'s signal row, with the parameters of term `t`
// (the first progress term). Raw: may be non-finite.
fn potential(e: u32, t: u32) -> f32 {
    let offset_scale = term_p(t, 0u);
    let vel_scale = term_p(t, 1u);
    let a_ref_frac = term_p(t, 2u);
    let v_td = term_p(t, 3u);
    let v_max = term_p(t, 4u);
    let px = sig(e, SIG_POS);
    let py = sig(e, SIG_POS + 1u);
    let offset = sqrt(px * px + py * py);
    let h = max_or(sig(e, SIG_FOOT_ALT), 0.0);
    let prop = sig(e, SIG_PROP);
    let a_max = tf(T_THRUST_VAC) / (tf(T_DRY_MASS) + max_or(prop, 0.0)) - G0_TASK;
    let a_ref = max_or(a_ref_frac * a_max, 1.0);
    let vz_ref = min_or(v_td + sqrt(2.0 * a_ref * h), v_max);
    let vx = sig(e, SIG_VEL);
    let vy = sig(e, SIG_VEL + 1u);
    let vz = sig(e, SIG_VEL + 2u) + vz_ref;
    let dv = sqrt(vx * vx + vy * vy + vz * vz);
    return -(offset / offset_scale + dv / vel_scale);
}

fn touchdown_value(e: u32, t: u32) -> f32 {
    if !(sig(e, SIG_TD_PROP) > 0.0) {
        return 0.0;
    }
    var p = 1.0;
    p = p * max_or(1.0 - abs(sig(e, SIG_TD_VZ)) / term_p(t, 0u), 0.0);
    p = p * max_or(1.0 - sig(e, SIG_TD_VH) / term_p(t, 1u), 0.0);
    p = p * max_or(1.0 - (sig(e, SIG_TD_TILT) * RAD_TO_DEG) / term_p(t, 2u), 0.0);
    p = p * max_or(1.0 - (sig(e, SIG_TD_RATE_T) * RAD_TO_DEG) / term_p(t, 3u), 0.0);
    p = p * max_or(1.0 - sig(e, SIG_TD_OFFSET) / term_p(t, 4u), 0.0);
    return p;
}

// `reward_env`: adds every weighted term to its compensated episode sum,
// updates the reward state and returns the reward.
fn reward_env(e: u32, reason: u32, landed: bool) -> f32 {
    let nt = n_terms();
    let dt = tf(T_DT);
    let prog = ttab[T_PROGRESS];
    var phi = 0.0;
    if prog != T_NONE {
        phi = potential(e, prog);
    }
    let invalid = raw(e, OBS_INVALID);
    let paid = st_u(S_TD_PAID, e) != 0u;
    let contact = sig(e, SIG_FIRST_CONTACT_T) >= 0.0 && !paid;
    var sum = 0.0;
    for (var t = 0u; t < nt; t++) {
        let at = term_at(t);
        let code = ttab[at + TERM_CODE];
        var value = 0.0;
        switch code {
            case TERM_PROGRESS: {
                value = tf(T_GAMMA) * phi - st_f(S_PHI_PREV, e);
            }
            case TERM_FUEL: {
                value = -sig(e, SIG_MDOT) / tf(T_MDOT_MAX) * dt;
            }
            case TERM_ATTITUDE: {
                let x = sig(e, SIG_TILT);
                value = -x * x * dt;
            }
            case TERM_ANG_RATE: {
                let x = sig(e, SIG_RATE_T);
                value = -x * x * dt;
            }
            case TERM_ACTION_RATE: {
                var s = 0.0;
                for (var k = 0u; k < P_ACT_DIM; k++) {
                    let d = st_f(S_ACT + k, e) - st_f(S_PREV_ACT + k, e);
                    s = s + d * d;
                }
                value = -s * dt;
            }
            case TERM_INVALID: {
                value = -(invalid - st_f(S_INVALID_PREV, e));
            }
            case TERM_TOUCHDOWN: {
                if contact {
                    value = touchdown_value(e, t);
                }
            }
            case TERM_LANDED: {
                if landed {
                    let frac = min_or(sig(e, SIG_PROP) / term_p(t, 1u), 1.0);
                    value = 1.0 + term_p(t, 0u) * frac;
                }
            }
            case TERM_CRASH: {
                if is_crash(reason) {
                    let vx = sig(e, SIG_VEL);
                    let vy = sig(e, SIG_VEL + 1u);
                    let vz = sig(e, SIG_VEL + 2u);
                    let speed = finite_or_zero(sqrt(vx * vx + vy * vy + vz * vz));
                    value = -(1.0 + term_p(t, 0u) * speed);
                }
            }
            case TERM_SETTLE_TIMEOUT: {
                if reason == REASON_SETTLE_TIMEOUT {
                    value = -1.0;
                }
            }
            default: {}
        }
        let w = finite_or_zero(tf(at + TERM_WEIGHT) * value);
        sum = sum + w;
        let c = add_comp(st_f(f_sum_hi(t), e), st_f(f_sum_lo(t), e), w);
        put_f(f_sum_hi(t), e, c.x);
        put_f(f_sum_lo(t), e, c.y);
    }
    if prog != T_NONE && finite(phi) {
        put_f(S_PHI_PREV, e, phi);
    }
    if contact {
        put_u(S_TD_PAID, e, 1u);
    }
    if finite(invalid) {
        put_f(S_INVALID_PREV, e, invalid);
    }
    return finite_or_zero(sum);
}

// --------------------------------------------------------------- observations

// `obs::shape`: non-finite → 0, scale, clip, non-finite → 0.
fn shape(v: f32, scale: f32, clip: f32) -> f32 {
    let y = finite_or_zero(v) * scale;
    var c = y;
    if y > clip {
        c = clip;
    } else if y < -clip {
        c = -clip;
    }
    return finite_or_zero(c);
}

// Builds env `e`'s frame into ring entry `slot`.
fn build_frame(e: u32, slot: u32) {
    let clip = tf(T_CLIP);
    let ns = ttab[T_N_SLOTS];
    for (var i = 0u; i < ns; i++) {
        let at = ttab[T_SLOTS] + i * SLOT_WORDS;
        let kind = ttab[at + SLOT_KIND];
        let col = ttab[at + SLOT_COLUMN];
        let len = ttab[at + SLOT_LEN];
        let off = ttab[at + SLOT_OFFSET];
        let scale = tf(at + SLOT_SCALE);
        for (var k = 0u; k < len; k++) {
            var v = 0.0;
            if kind == SRC_RAW {
                v = raw(e, col + k);
            } else if kind == SRC_PREV_ACTION {
                v = st_f(S_ACT + k, e);
            } else {
                // SIG_FIRST_CONTACT_T is -1 until the first contact.
                let fc = sig(e, SIG_FIRST_CONTACT_T);
                if fc >= 0.0 {
                    v = sig(e, SIG_T) - fc;
                }
            }
            put_f(f_ring(slot, off + k), e, shape(v, scale, clip));
        }
    }
}

// Copies the delivered frames, newest first, into env `e`'s out row.
fn emit(e: u32) {
    let fd = ttab[T_FRAME_DIM];
    let rl = ttab[T_RING_LEN];
    let head = st_u(S_HEAD, e);
    let lat = st_u(S_LATENCY, e);
    let o = e * ttab[T_OUT_DIM];
    for (var j = 0u; j < ttab[T_HISTORY]; j++) {
        // lat + j <= latency_max + history - 1 = ring_len - 1.
        let idx = (head + rl - lat - j) % rl;
        for (var k = 0u; k < fd; k++) {
            tout[o + j * fd + k] = ts[st_at(f_ring(idx, k), e)];
        }
    }
}

// --------------------------------------------------------------- step

// One policy step after the physics (`env.rs` steps 3-4): terminations,
// rewards and sums, the frame push and the out row.
@compute @workgroup_size(64)
fn task_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if e >= TU.n_envs {
        return;
    }
    let steps = st_u(S_STEPS, e) + 1u;
    put_u(S_STEPS, e, steps);
    let out = evaluate(e, steps);
    let reason = out.x;
    let landed = out.y != 0u;
    let reward = reward_env(e, reason, landed);

    let head = (st_u(S_HEAD, e) + 1u) % ttab[T_RING_LEN];
    put_u(S_HEAD, e, head);
    build_frame(e, head);
    emit(e);

    var word = reason << W_REASON_SHIFT;
    if reason == REASON_TIMEOUT {
        word |= W_TRUNCATED;
    } else if reason != REASON_RUNNING {
        word |= W_TERMINATED;
    }
    if landed {
        word |= W_LANDED;
    }
    if sig(e, SIG_FIRST_CONTACT_T) >= 0.0 {
        word |= W_CONTACT;
    }
    let o = e * ttab[T_OUT_DIM] + ttab[T_OBS_DIM];
    tout[o] = bitcast<u32>(reward);
    tout[o + 1u] = word;
}

// Starts the episode of the env of compact row `i` (pairs in `ids`): the
// termination, reward and action state, the sums, the latency and the ring
// filled with the reset frame; writes its out row (reward 0, word 0).
@compute @workgroup_size(64)
fn task_reset_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= TU.n_rows {
        return;
    }
    let e = ids[2u * i];
    put_u(S_STEPS, e, 0u);
    put_f(S_ALT0, e, sig(e, SIG_ALT));
    let prog = ttab[T_PROGRESS];
    var phi = 0.0;
    if prog != T_NONE {
        phi = finite_or_zero(potential(e, prog));
    }
    put_f(S_PHI_PREV, e, phi);
    put_u(S_TD_PAID, e, 0u);
    put_f(S_INVALID_PREV, e, raw(e, OBS_INVALID));
    for (var k = 0u; k < P_ACT_DIM; k++) {
        put_u(S_ACT + k, e, 0u);
        put_u(S_PREV_ACT + k, e, 0u);
    }
    let nt = n_terms();
    for (var t = 0u; t < nt; t++) {
        put_u(f_sum_hi(t), e, 0u);
        put_u(f_sum_lo(t), e, 0u);
    }
    put_u(S_LATENCY, e, min(ids[2u * i + 1u], ttab[T_LAT_MAX]));
    put_u(S_HEAD, e, 0u);
    build_frame(e, 0u);
    let fd = ttab[T_FRAME_DIM];
    for (var s = 1u; s < ttab[T_RING_LEN]; s++) {
        for (var k = 0u; k < fd; k++) {
            ts[st_at(f_ring(s, k), e)] = ts[st_at(f_ring(0u, k), e)];
        }
    }
    emit(e);
    let o = e * ttab[T_OUT_DIM] + ttab[T_OBS_DIM];
    tout[o] = 0u;
    tout[o + 1u] = 0u;
}

// --------------------------------------------------------------- gather

// The out rows of the compact ids, packed in id order.
@compute @workgroup_size(64)
fn gather_rows_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= TU.n_rows {
        return;
    }
    let e = ids[2u * i];
    let w = ttab[T_OUT_DIM];
    for (var k = 0u; k < w; k++) {
        gather[i * w + k] = tout[e * w + k];
    }
}

// The (hi, lo) episode sums of the compact ids: `[k][n_terms][2]`.
@compute @workgroup_size(64)
fn gather_sums_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= TU.n_rows {
        return;
    }
    let e = ids[2u * i];
    let nt = n_terms();
    for (var t = 0u; t < nt; t++) {
        gather[(i * nt + t) * 2u] = st_u(f_sum_hi(t), e);
        gather[(i * nt + t) * 2u + 1u] = st_u(f_sum_lo(t), e);
    }
}
