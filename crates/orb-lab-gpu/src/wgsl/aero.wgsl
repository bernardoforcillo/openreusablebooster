// aero: Mach x AoA table lookup (bilinear, as `TableAero`) and the aero
// loads with the per-env ca/cn scaling and the gear increment (Piano 4 S5).

// Segment index and fraction in [0, 1] of `x` on the grid of `n` nodes at
// `tab[off..]`, clamped at the edges as `TableAero`'s `locate`: a non-finite
// `x` or `x <= g0` gives (0, 0), `x >= g_last` gives (last - 1, 1).
fn aero_locate(off: u32, n: u32, x: f32) -> vec2<f32> {
    let last = n - 1u;
    if (!finite_f32(x) || x <= tab[off]) {
        return vec2<f32>(0.0, 0.0);
    }
    if (x >= tab[off + last]) {
        return vec2<f32>(f32(last - 1u), 1.0);
    }
    // Largest i with g[i] <= x (the grid is strictly increasing).
    var i = 0u;
    for (var k = 1u; k < last; k++) {
        if (tab[off + k] <= x) {
            i = k;
        }
    }
    let g0 = tab[off + i];
    let g1 = tab[off + i + 1u];
    return vec2<f32>(f32(i), (x - g0) / (g1 - g0));
}

// Bilinear value of the [mach][aoa] table at `off`: aoa first, then Mach.
fn aero_interp(off: u32, i: u32, fm: f32, j: u32, fa: f32) -> f32 {
    let r0 = off + i * AERO_N_AOA + j;
    let r1 = r0 + AERO_N_AOA;
    let lo = tab[r0] * (1.0 - fa) + tab[r0 + 1u] * fa;
    let hi = tab[r1] * (1.0 - fa) + tab[r1 + 1u] * fa;
    return lo * (1.0 - fm) + hi * fm;
}

// Table coefficients (ca, cn, xcp) at (mach, aoa [rad]).
fn aero_coeffs(mach: f32, aoa: f32) -> vec3<f32> {
    let m = aero_locate(AERO_MACH_OFF, AERO_N_MACH, mach);
    let a = aero_locate(AERO_AOA_OFF, AERO_N_AOA, aoa);
    let i = u32(m.x);
    let j = u32(a.x);
    return vec3<f32>(
        aero_interp(AERO_CA_OFF, i, m.y, j, a.y),
        aero_interp(AERO_CN_OFF, i, m.y, j, a.y),
        aero_interp(AERO_XCP_OFF, i, m.y, j, a.y),
    );
}

struct AeroOut {
    f_b: vec3<f32>,
    t_b: vec3<f32>,
    mach: f32,
}

struct AeroArgs {
    v_rel_b: vec3<f32>,
    rho: f32,
    a: f32,
    cg_x: f32,
    ca_scale: f32,
    cn_scale: f32,
    gear_pos: f32,
}

// Aero force and torque about the CG in body axes, and the Mach number.
// Zero when rho <= 0, |v| < MIN_AIRSPEED or v_rel_b is not finite.
fn aero_loads(x: AeroArgs) -> AeroOut {
    var o = AeroOut(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    if (!(x.rho > 0.0) || !finite3(x.v_rel_b)) {
        return o;
    }
    let vb = x.v_rel_b;
    let v = length(vb);
    if (!finite_f32(v) || !(v >= MIN_AIRSPEED)) {
        return o;
    }
    let mach = select(0.0, v / x.a, x.a > 0.0);
    let tr = length(vb.yz);
    // Decision 4: atan2 keeps its accuracy near 180 degrees, where acos does not.
    let aoa = atan2(tr, vb.x);
    let c = aero_coeffs(mach, aoa);
    let cos_aoa = vb.x / v;
    let ca = x.ca_scale * c.x
        + x.gear_pos * (tabv(TAB_GEAR_AERO_AREA) / tabv(TAB_REF_AREA)) * cos_aoa;
    let cn = x.cn_scale * c.y;
    let xcp = c.z + x.gear_pos * tabv(TAB_GEAR_AERO_XCP_SHIFT);
    let qs = 0.5 * x.rho * v * v * tabv(TAB_REF_AREA);
    var normal = vec3<f32>(0.0);
    if (tr > 0.0) {
        normal = -vec3<f32>(0.0, vb.y, vb.z) / tr * (cn * qs);
    }
    // The axial force passes through the x axis: only the normal one
    // generates torque.
    o.f_b = vec3<f32>(-ca * qs, 0.0, 0.0) + normal;
    o.t_b = cross(vec3<f32>(xcp - x.cg_x, 0.0, 0.0), normal);
    o.mach = mach;
    return o;
}

// In: mach, aoa (f32 bits). Out: ca, cn, xcp (3 f32).
@compute @workgroup_size(64)
fn probe_aero_coeffs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 2u * i;
    let c = aero_coeffs(bitcast<f32>(probe_in[b]), bitcast<f32>(probe_in[b + 1u]));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(c.x);
    probe_out[o + 1u] = bitcast<u32>(c.y);
    probe_out[o + 2u] = bitcast<u32>(c.z);
}

// In: v_rel_b (3), rho, a, cg_x, ca_scale, cn_scale, gear_pos (f32 bits).
// Out: f_b (3), t_b (3), mach (7 f32).
@compute @workgroup_size(64)
fn probe_aero_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 9u * i;
    var f: array<f32, 9>;
    for (var k = 0u; k < 9u; k++) {
        f[k] = bitcast<f32>(probe_in[b + k]);
    }
    let r = aero_loads(AeroArgs(
        vec3<f32>(f[0], f[1], f[2]),
        f[3], f[4], f[5], f[6], f[7], f[8],
    ));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(r.f_b.x);
    probe_out[o + 1u] = bitcast<u32>(r.f_b.y);
    probe_out[o + 2u] = bitcast<u32>(r.f_b.z);
    probe_out[o + 3u] = bitcast<u32>(r.t_b.x);
    probe_out[o + 4u] = bitcast<u32>(r.t_b.y);
    probe_out[o + 5u] = bitcast<u32>(r.t_b.z);
    probe_out[o + 6u] = bitcast<u32>(r.mach);
}
