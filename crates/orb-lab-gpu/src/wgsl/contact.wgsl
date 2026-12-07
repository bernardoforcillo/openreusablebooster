// contact: landing gear (Decision 7, 9). Hinged-leg foot kinematics, penalty
// foot force with regularized friction, gear loads of the locked intact legs,
// the sub-step gate, the gear actuator and the latched contact events with
// the structural probes. Mirrors `cpu/contact.rs`.

struct ContactOut {
    f_enu: vec3<f32>,
    t_b: vec3<f32>,
    leg_n: vec4<f32>,
    n_contact: u32,
}

struct BodyArgs {
    // CG position, pad ENU.
    p: vec3<f32>,
    // Earth-relative CG velocity, pad ENU.
    v: vec3<f32>,
    // Body -> pad ENU, (w, x, y, z).
    q: vec4<f32>,
    // Angular rate relative to the Earth, body axes.
    w_rel_b: vec3<f32>,
    // CG position along body x from the nozzle exit.
    cg_x: f32,
}

struct EventOut {
    flags: u32,
    probe_since: u32,
}

struct GearPointKin {
    alt: f32,
    up: vec3<f32>,
    v: vec3<f32>,
}

// Foot of `leg` at gear position `gear_pos`, body axes. The deployed foot
// (`gear_pos >= 1`) comes exactly from the config; otherwise the leg is a rod
// of length L hinged at (HINGE_X, HINGE_R u_az), at angle gear_pos * THETA_D
// from body +x.
fn foot_body(leg: u32, gear_pos: f32) -> vec3<f32> {
    let c = tab[TAB_GEAR_AZ_COS + leg];
    let s = tab[TAB_GEAR_AZ_SIN + leg];
    if (gear_pos >= 1.0) {
        let r = tab[TAB_GEAR_FOOT_R];
        return vec3<f32>(tab[TAB_GEAR_FOOT_X], r * c, r * s);
    }
    let th = clamp(gear_pos, 0.0, 1.0) * tab[TAB_GEAR_THETA_D];
    let l = tab[TAB_GEAR_LEG_LEN];
    let r = tab[TAB_GEAR_HINGE_R] + l * sin(th);
    return vec3<f32>(tab[TAB_GEAR_HINGE_X] + l * cos(th), r * c, r * s);
}

// Foot force from the foot altitude, the local up and the Earth-relative foot
// velocity: d = -alt, d_dot = -v.up, N = max(0, k d + c d_dot),
// F = N up - mu N v_t / sqrt(|v_t|^2 + v_eps^2). Returns (F.xyz, N); zero
// above the ground and for non-finite input.
fn foot_force(alt: f32, up: vec3<f32>, v_foot: vec3<f32>) -> vec4<f32> {
    let zero = vec4<f32>(0.0);
    if (!(finite_f32(alt) && finite3(up) && finite3(v_foot))) {
        return zero;
    }
    let d = -alt;
    if (d <= 0.0) {
        return zero;
    }
    let vn = dot(v_foot, up);
    let n = max(0.0, tab[TAB_GEAR_K] * d - tab[TAB_GEAR_C] * vn);
    if (n <= 0.0) {
        return zero;
    }
    let vt = v_foot - up * vn;
    let eps = tab[TAB_GEAR_V_EPS];
    let ft = vt * (-tab[TAB_GEAR_MU] * n / sqrt(dot(vt, vt) + eps * eps));
    return vec4<f32>(up * n + ft, n);
}

// Altitude, local up and Earth-relative velocity of a body point.
fn gear_point_kin(b: BodyArgs, p_body: vec3<f32>) -> GearPointKin {
    let r = p_body - vec3<f32>(b.cg_x, 0.0, 0.0);
    let p = b.p + q_rot(b.q, r);
    let v = b.v + q_rot(b.q, cross(b.w_rel_b, r));
    return GearPointKin(alt_sphere(p), local_up(p), v);
}

fn gear_point_alt(b: BodyArgs, p_body: vec3<f32>) -> f32 {
    let r = p_body - vec3<f32>(b.cg_x, 0.0, 0.0);
    return alt_sphere(b.p + q_rot(b.q, r));
}

fn gear_leg_failed(failed: u32, leg: u32) -> bool {
    return (failed & (FLAG_LEG_FAILED_0 << leg)) != 0u;
}

// Loads of the locked (`gear_pos == 1`), intact legs; `failed` holds
// FLAG_LEG_FAILED_0 << k. t_b = sum r_b x (q^-1 F).
fn gear_contact(b: BodyArgs, gear_pos: f32, failed: u32) -> ContactOut {
    return gear_contact_locked(b, gear_pos == 1.0, failed);
}

// `gear_contact` with the lock state given explicitly: a gear at position 1
// whose lock failed (SU_GEAR_LOCK_FAILS) does not push.
fn gear_contact_locked(b: BodyArgs, locked: bool, failed: u32) -> ContactOut {
    var out = ContactOut(vec3<f32>(0.0), vec3<f32>(0.0), vec4<f32>(0.0), 0u);
    if (!locked) {
        return out;
    }
    for (var k = 0u; k < 4u; k++) {
        if (gear_leg_failed(failed, k)) {
            continue;
        }
        let foot = foot_body(k, 1.0);
        let pk = gear_point_kin(b, foot);
        let ff = foot_force(pk.alt, pk.up, pk.v);
        if (ff.w <= 0.0) {
            continue;
        }
        let r = foot - vec3<f32>(b.cg_x, 0.0, 0.0);
        out.f_enu += ff.xyz;
        out.t_b += cross(r, q_rot_inv(b.q, ff.xyz));
        // Lane write without a dynamically indexed l-value: DX12's FXC must
        // unroll a loop holding one, and cannot unroll naga's guarded loops
        // once this function is inlined into the step kernel.
        out.leg_n = select(out.leg_n, vec4<f32>(ff.w), vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(k));
        out.n_contact += 1u;
    }
    return out;
}

// Lowest intact foot altitude at `gear_pos` (1.0e9 when every leg failed):
// the contact sub-step gate.
fn lowest_intact_foot_alt(b: BodyArgs, gear_pos: f32, failed: u32) -> f32 {
    var low = 1.0e9;
    for (var k = 0u; k < 4u; k++) {
        if (!gear_leg_failed(failed, k)) {
            low = min(low, gear_point_alt(b, foot_body(k, gear_pos)));
        }
    }
    return low;
}

// Gear actuator (Decision 9): deploy pos += dt/deploy_s, stow
// pos -= dt/stow_s, each snapping to the end point within half a step, so
// the f32 position locks on the same update as the f64 GearActuator.
fn gear_update(pos: f32, deploy: bool, dt: f32) -> f32 {
    if (deploy) {
        let inc = dt / tab[TAB_GEAR_DEPLOY_S];
        let p = pos + inc;
        if (p >= 1.0 - 0.5 * inc) {
            return 1.0;
        }
        return p;
    }
    let dec = dt / tab[TAB_GEAR_STOW_S];
    let p = pos - dec;
    if (p <= 0.5 * dec) {
        return 0.0;
    }
    return p;
}

// Latched contact events of the post-step state (tick number `tick_next`),
// as `cpu::contact::contact_events`. `probe_since` is PROBE_NONE without a
// current probe contact.
fn contact_events(
    b: BodyArgs,
    gear_pos: f32,
    c: ContactOut,
    tick_next: u32,
    flags: u32,
    probe_since: u32,
) -> EventOut {
    return contact_events_locked(b, gear_pos, !(gear_pos < 1.0), c, tick_next, flags, probe_since);
}

// `contact_events` with the lock state given explicitly: an unlocked gear
// (including one at position 1 whose lock failed) with a foot at or below the
// ground sets FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL.
fn contact_events_locked(
    b: BodyArgs,
    gear_pos: f32,
    locked: bool,
    c: ContactOut,
    tick_next: u32,
    flags: u32,
    probe_since: u32,
) -> EventOut {
    var f = flags;
    if (c.n_contact > 0u) {
        f |= FLAG_CONTACT;
    }
    let leg_max = tab[TAB_GEAR_LEG_MAX];
    var foot_touch = false;
    for (var k = 0u; k < 4u; k++) {
        if (c.leg_n[k] > leg_max) {
            f |= FLAG_LEG_FAILED_0 << k;
        }
        if (gear_point_alt(b, foot_body(k, gear_pos)) <= 0.0) {
            foot_touch = true;
        }
    }
    if (!locked && foot_touch) {
        f |= FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL;
    }

    var in_contact = false;
    var closing = 0.0;
    for (var i = 0u; i < N_PROBES; i++) {
        let pk = gear_point_kin(b, tab3(PROBE_OFF + 3u * i));
        if (pk.alt <= 0.0) {
            in_contact = true;
            closing = max(closing, -dot(pk.v, pk.up));
        }
    }
    if (closing > tab[TAB_GEAR_IMPACT_SPEED]) {
        f |= FLAG_STRUCTURAL;
    }
    var since = probe_since;
    if (in_contact) {
        if (since == PROBE_NONE) {
            since = tick_next;
        }
        if (tick_next - since > u32(tab[TAB_GEAR_CONTACT_MAX_TICKS])) {
            f |= FLAG_STRUCTURAL;
        }
    } else {
        since = PROBE_NONE;
    }
    if (foot_touch || in_contact) {
        f |= FLAG_GROUND;
    }
    return EventOut(f, since);
}

// ---- probes ----

fn contact_in(i: u32) -> f32 {
    return bitcast<f32>(probe_in[i]);
}

fn contact_in3(i: u32) -> vec3<f32> {
    return vec3<f32>(contact_in(i), contact_in(i + 1u), contact_in(i + 2u));
}

// p3 v3 q4 w3 gear_pos cg_x starting at `i` (gear_pos at i + 13 is not read).
fn contact_in_body(i: u32) -> BodyArgs {
    return BodyArgs(
        contact_in3(i),
        contact_in3(i + 3u),
        vec4<f32>(contact_in(i + 6u), contact_in(i + 7u), contact_in(i + 8u), contact_in(i + 9u)),
        contact_in3(i + 10u),
        contact_in(i + 14u),
    );
}

fn contact_out3(o: u32, v: vec3<f32>) {
    probe_out[o] = bitcast<u32>(v.x);
    probe_out[o + 1u] = bitcast<u32>(v.y);
    probe_out[o + 2u] = bitcast<u32>(v.z);
}

// In: leg (u32), gear_pos. Out: foot (3).
@compute @workgroup_size(64)
fn probe_foot_body(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 2u * i;
    contact_out3(PU.out_stride * i, foot_body(probe_in[b], contact_in(b + 1u)));
}

// In: alt, up3, v3 (7). Out: F3, N (4).
@compute @workgroup_size(64)
fn probe_foot_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 7u * i;
    let r = foot_force(contact_in(b), contact_in3(b + 1u), contact_in3(b + 4u));
    let o = PU.out_stride * i;
    contact_out3(o, r.xyz);
    probe_out[o + 3u] = bitcast<u32>(r.w);
}

// In: p3 v3 q4 w3 gear_pos cg_x failed(u32) (16). Out: f3 t3 leg4 n(u32) (11).
@compute @workgroup_size(64)
fn probe_gear_contact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 16u * i;
    let c = gear_contact(contact_in_body(b), contact_in(b + 13u), probe_in[b + 15u]);
    let o = PU.out_stride * i;
    contact_out3(o, c.f_enu);
    contact_out3(o + 3u, c.t_b);
    for (var k = 0u; k < 4u; k++) {
        probe_out[o + 6u + k] = bitcast<u32>(c.leg_n[k]);
    }
    probe_out[o + 10u] = c.n_contact;
}

// In: p3 v3 q4 w3 gear_pos cg_x leg4 n(u32) flags(u32) tick_next(u32)
// probe_since(u32) pad (24). Out: flags, probe_since (2).
@compute @workgroup_size(64)
fn probe_contact_events(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 24u * i;
    let legs = vec4<f32>(contact_in(b + 15u), contact_in(b + 16u), contact_in(b + 17u), contact_in(b + 18u));
    let c = ContactOut(vec3<f32>(0.0), vec3<f32>(0.0), legs, probe_in[b + 19u]);
    let e = contact_events(
        contact_in_body(b),
        contact_in(b + 13u),
        c,
        probe_in[b + 21u],
        probe_in[b + 20u],
        probe_in[b + 22u],
    );
    let o = PU.out_stride * i;
    probe_out[o] = e.flags;
    probe_out[o + 1u] = e.probe_since;
}

// In: pos, deploy(u32), dt, n(u32). Out: pos after n updates (1).
@compute @workgroup_size(64)
fn probe_gear_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 4u * i;
    var pos = contact_in(b);
    let deploy = probe_in[b + 1u] != 0u;
    let dt = contact_in(b + 2u);
    let n = probe_in[b + 3u];
    for (var k = 0u; k < n; k++) {
        pos = gear_update(pos, deploy, dt);
    }
    probe_out[PU.out_stride * i] = bitcast<u32>(pos);
}
