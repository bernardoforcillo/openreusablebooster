// env: US76 atmosphere, point-mass + J2 gravity and the rotating-frame
// (Coriolis and centrifugal) terms, all in pad ENU (twin: cpu/env.rs).

const ATMO_N_LAYERS: u32 = 7u;
const ATMO_STRIDE: u32 = 4u;

// Geometric -> geopotential altitude, RE·z/(RE + z). Evaluated as
// RE·(z/(RE + z)) so a huge finite z cannot overflow RE·z.
fn geopotential(alt: f32) -> f32 {
    return RE * (alt / (RE + alt));
}

// US76 at the geometric altitude `alt_geometric`: (rho, p, T, a). All zeros
// when the atmosphere is off. The geopotential altitude is clamped to
// [0, ATMO_H_MAX]; a non-finite one becomes 0, as in `UsStd1976::sample`.
// Layer bases (h, T, lapse, p) come from the table, computed in f64.
fn atmosphere(alt_geometric: f32) -> vec4<f32> {
    if (tabv(TAB_ATMO_ON) == 0.0) {
        return vec4<f32>(0.0);
    }
    var h = 0.0;
    if (finite_f32(alt_geometric)) {
        let g = geopotential(alt_geometric);
        if (finite_f32(g)) {
            h = clamp(g, 0.0, ATMO_H_MAX);
        }
    }
    var l = 0u;
    for (var k = 1u; k < ATMO_N_LAYERS; k++) {
        if (h >= tabv(TAB_ATMO + ATMO_STRIDE * k)) {
            l = k;
        }
    }
    let o = TAB_ATMO + ATMO_STRIDE * l;
    let hb = tabv(o);
    let tb = tabv(o + 1u);
    let lapse = tabv(o + 2u);
    let pb = tabv(o + 3u);
    let dh = h - hb;
    let t = tb + lapse * dh;
    var p: f32;
    if (lapse == 0.0) {
        p = pb * exp(-G0 * dh / (R_AIR * tb));
    } else {
        p = pb * pow(t / tb, -G0 / (R_AIR * lapse));
    }
    return vec4<f32>(p / (R_AIR * t), p, t, sqrt(GAMMA * R_AIR * t));
}

// Point-mass + J2 gravity at pad-ENU position p, in pad ENU. With r = R0 + p,
// k = spin axis, z = r·k, f = -MU/|r|^3 and kk = 1.5·J2·(RE/|r|)^2:
// a = f·r + f·kk·((1 - 5 z^2/|r|^2)·r + 2 z·k).
fn gravity_enu(p: vec3<f32>) -> vec3<f32> {
    let r = vec3<f32>(p.x, p.y, RE + p.z);
    let k = tab3(TAB_SPIN_AXIS_ENU);
    let r2 = dot(r, r);
    let rn = sqrt(r2);
    let z = dot(r, k);
    let f = -MU / (r2 * rn);
    let q = RE / rn;
    let kk = 1.5 * J2 * q * q;
    return f * r + (f * kk) * ((1.0 - 5.0 * z * z / r2) * r + (2.0 * z) * k);
}

// Apparent acceleration of the rotating frame at p with Earth-relative
// velocity v: -2 Ω×v - Ω×(Ω×(R0 + p)).
fn frame_accel(p: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let w = tab3(TAB_OMEGA_ENU);
    let r = vec3<f32>(p.x, p.y, RE + p.z);
    return -2.0 * cross(w, v) - cross(w, cross(w, r));
}

// Earth rate in body axes for q_eb (body -> ENU): q⁻¹ · Ω_enu.
fn earth_rate_body(q: vec4<f32>) -> vec3<f32> {
    return q_rot_inv(q, tab3(TAB_OMEGA_ENU));
}

fn probe_vec3(b: u32) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(probe_in[b]),
        bitcast<f32>(probe_in[b + 1u]),
        bitcast<f32>(probe_in[b + 2u]),
    );
}

fn probe_put3(o: u32, v: vec3<f32>) {
    probe_out[o] = bitcast<u32>(v.x);
    probe_out[o + 1u] = bitcast<u32>(v.y);
    probe_out[o + 2u] = bitcast<u32>(v.z);
}

// In: geometric altitude (1 f32). Out: rho, p, T, a (4 f32).
@compute @workgroup_size(64)
fn probe_atmosphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let a = atmosphere(bitcast<f32>(probe_in[i]));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(a.x);
    probe_out[o + 1u] = bitcast<u32>(a.y);
    probe_out[o + 2u] = bitcast<u32>(a.z);
    probe_out[o + 3u] = bitcast<u32>(a.w);
}

// In: p (3 f32). Out: gravity in ENU (3 f32).
@compute @workgroup_size(64)
fn probe_gravity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    probe_put3(PU.out_stride * i, gravity_enu(probe_vec3(3u * i)));
}

// In: p, v (6 f32). Out: frame acceleration (3 f32).
@compute @workgroup_size(64)
fn probe_frame_accel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 6u * i;
    probe_put3(PU.out_stride * i, frame_accel(probe_vec3(b), probe_vec3(b + 3u)));
}
