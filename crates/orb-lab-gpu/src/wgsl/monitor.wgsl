// monitor: the per-tick episode monitor (Piano 5b Decision 4), the f32 twin
// of `cpu::monitor::monitor_update`, and the state measures it and the
// signal row share. The SETTLE_*, TIP_OVER_RAD and END_* constants come from
// `sim_core` through `shader.rs`.

// SU_FIRST_CONTACT, SU_STILL_SINCE, SU_END_REASON, SU_END_TICK.
struct Monitor {
    first: u32,
    still_since: u32,
    reason: u32,
    end_tick: u32,
}

// The post-step quantities of one tick.
struct MonitorIn {
    tick_next: u32,
    flags: u32,
    tilt: f32,
    speed: f32,
    rate: f32,
    engine_off: bool,
}

// round(SETTLE_HOLD_S * hz), half away from zero as f64::round.
fn monitor_hold_ticks() -> u32 {
    return u32(floor(SETTLE_HOLD_S * U.hz + 0.5));
}

// round(SETTLE_TIMEOUT_S * hz).
fn monitor_timeout_ticks() -> u32 {
    return u32(floor(SETTLE_TIMEOUT_S * U.hz + 0.5));
}

// Skipped once a reason has latched. Nothing ends before the first
// FLAG_GROUND tick, which sets `first`. Still: speed < SETTLE_SPEED_MPS,
// rate < SETTLE_RATE_RAD_S and the engine off (`still_since` set on the
// first still tick, cleared on any other). Then, in priority order:
// LegFailure, StructuralImpact, TippedOver (non-finite or above 30 deg),
// Settled (still for the hold), SettleTimeout.
fn monitor_update(m: Monitor, i: MonitorIn) -> Monitor {
    var s = m;
    if (s.reason != 0u) {
        return s;
    }
    if (s.first == TICK_NONE) {
        if ((i.flags & FLAG_GROUND) == 0u) {
            return s;
        }
        s.first = i.tick_next;
    }
    let still = i.speed < SETTLE_SPEED_MPS && i.rate < SETTLE_RATE_RAD_S && i.engine_off;
    var settled = false;
    if (still) {
        if (s.still_since == TICK_NONE) {
            s.still_since = i.tick_next;
        }
        settled = i.tick_next - s.still_since >= monitor_hold_ticks();
    } else {
        s.still_since = TICK_NONE;
    }
    var r = 0u;
    if ((i.flags & FLAG_ANY_LEG_FAILED) != 0u) {
        r = END_LEG_FAILURE;
    } else if ((i.flags & FLAG_STRUCTURAL) != 0u) {
        r = END_STRUCTURAL_IMPACT;
    } else if (!finite_f32(i.tilt) || i.tilt > TIP_OVER_RAD) {
        r = END_TIPPED_OVER;
    } else if (settled) {
        r = END_SETTLED;
    } else if (i.tick_next - s.first >= monitor_timeout_ticks()) {
        r = END_SETTLE_TIMEOUT;
    }
    if (r != 0u) {
        s.reason = r;
        s.end_tick = i.tick_next;
    }
    return s;
}

// Angle between body x and the local up at the CG, atan2(|x × up|, x·up).
fn tilt_of(p: vec3<f32>, q: vec4<f32>) -> f32 {
    let bx = q_rot(q, vec3<f32>(1.0, 0.0, 0.0));
    let up = local_up(p);
    return atan2(length(cross(bx, up)), dot(bx, up));
}

// Horizontal (E, N) distance of the foot-plane centre
// p + q·(foot_plane_body − (cg_x, 0, 0)).
fn foot_plane_offset(p: vec3<f32>, q: vec4<f32>, cg_x: f32) -> f32 {
    let fp = p + q_rot(q, vec3<f32>(tabv(TAB_GEAR_FOOT_X) - cg_x, 0.0, 0.0));
    return length(fp.xy);
}

// The touchdown snapshot (SF_TD order): v·up, horizontal speed, tilt,
// transverse rate hypot(ω_rel.y, ω_rel.z), foot-plane offset, propellant.
struct Touchdown {
    a: vec3<f32>,
    b: vec3<f32>,
}

fn touchdown_of(p: vec3<f32>, v: vec3<f32>, q: vec4<f32>, w_rel: vec3<f32>, cg_x: f32, prop: f32) -> Touchdown {
    let up = local_up(p);
    let vz = dot(v, up);
    return Touchdown(
        vec3<f32>(vz, length(v - vz * up), tilt_of(p, q)),
        vec3<f32>(length(w_rel.yz), foot_plane_offset(p, q, cg_x), prop),
    );
}

// `t / hz` rounded once to f32 (to nearest, ties to even), as the CPU rounds
// its f64 quotient. The WGSL f32 division may be off by an ulp (measured on
// Vulkan: 20 / 1000 gave 0.020000001), so the quotient comes from integer
// long division: m·2^-k with a 24-bit m, a guard bit and a sticky bit.
// Needs an integer hz < 2^24; beyond t/hz = 2^24 s it falls back to the f32
// division.
fn ticks_to_seconds(t: u32) -> f32 {
    let hz = u32(U.hz);
    var m = t / hz;
    var r = t % hz;
    if (t == 0u || m >= 0x1000000u) {
        return f32(t) / U.hz;
    }
    var k = 0i;
    loop {
        if (m >= 0x800000u) {
            break;
        }
        m = m << 1u;
        r = r << 1u;
        if (r >= hz) {
            r -= hz;
            m |= 1u;
        }
        k += 1i;
    }
    r = r << 1u;
    var guard = false;
    if (r >= hz) {
        r -= hz;
        guard = true;
    }
    if (guard && (r != 0u || (m & 1u) != 0u)) {
        m += 1u;
    }
    return ldexp(f32(m), -k);
}

// `tick / hz`, or -1 for TICK_NONE.
fn tick_time(tick: u32) -> f32 {
    if (tick == TICK_NONE) {
        return -1.0;
    }
    return ticks_to_seconds(tick);
}
