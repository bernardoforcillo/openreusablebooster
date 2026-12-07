// common: bindings, uniforms, table access, finiteness tests, compensated
// addition, quaternions and the pad-frame helpers.

struct SimUniforms {
    n_envs: u32,
    n_substeps: u32,
    new_actions: u32,
    freeze_on_end: u32,
    dt: f32,
    hz: f32,
    // Compact rows of an indexed reset (`reset_indexed_kernel`,
    // `obs_indexed_kernel`); unused by the other kernels.
    n_rows: u32,
    pad2: f32,
}

struct ProbeUniforms {
    n_items: u32,
    out_stride: u32,
    pad0: u32,
    pad1: u32,
}

// The backend pipelines bind 0-8 (8 storage buffers); the probe pipelines
// bind only 5, 9, 10 and 11.
@group(0) @binding(0) var<uniform> U: SimUniforms;
@group(0) @binding(1) var<storage, read_write> sf: array<f32>;
@group(0) @binding(2) var<storage, read_write> su: array<u32>;
@group(0) @binding(3) var<storage, read_write> pf: array<f32>;
@group(0) @binding(4) var<storage, read> act: array<u32>;
@group(0) @binding(5) var<storage, read> tab: array<f32>;
// Observation and signal rows, `obs[env * OUT_DIM + k]`.
@group(0) @binding(6) var<storage, read_write> obs: array<f32>;
@group(0) @binding(7) var<storage, read> rin_u: array<u32>;
@group(0) @binding(8) var<storage, read> rin_f: array<f32>;
@group(0) @binding(9) var<storage, read> probe_in: array<u32>;
@group(0) @binding(10) var<storage, read_write> probe_out: array<u32>;
@group(0) @binding(11) var<uniform> PU: ProbeUniforms;

fn tabv(i: u32) -> f32 {
    return tab[i];
}

fn tab3(i: u32) -> vec3<f32> {
    return vec3<f32>(tab[i], tab[i + 1u], tab[i + 2u]);
}

// Bit test: WGSL implementations may assume finite floats, so `x == x`
// style checks can be optimized away.
fn finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn finite3(v: vec3<f32>) -> bool {
    return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z);
}

// Identity at run time, opaque to the shader compiler: XOR with the bits of
// `tab[TAB_OPAQUE_ZERO]`, which the host always writes as +0.0. WGSL has no
// `precise`/NoContraction, and both the Vulkan and the DX12 drivers fold
// `s - (s - hi)` to `hi`, which reduces the TwoSum error term to 0 (measured:
// the compensated sum then equals the plain f32 sum).
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(tab[TAB_OPAQUE_ZERO]));
}

// Compensated (TwoSum) addition of `d` to the pair (hi, lo) (Decision 18):
// y = d + lo; s = hi + y; bp = s - hi; err = (hi - (s - bp)) + (y - bp).
// Every intermediate goes through `opaque`, so the compiler evaluates each
// operation exactly as written. Returns (new hi, new lo).
fn add_comp(hi: f32, lo: f32, d: f32) -> vec2<f32> {
    let y = opaque(d + lo);
    let s = opaque(hi + y);
    let bp = opaque(s - hi);
    let av = opaque(s - bp);
    let ea = opaque(hi - av);
    let eb = opaque(y - bp);
    return vec2<f32>(s, ea + eb);
}

// Quaternions are vec4<f32>(w, x, y, z): `q.x` is the scalar part.
fn q_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let av = a.yzw;
    let bv = b.yzw;
    let w = a.x * b.x - dot(av, bv);
    let v = a.x * bv + b.x * av + cross(av, bv);
    return vec4<f32>(w, v);
}

// Rotates `v` by `q` (body -> ENU for `q_eb`).
fn q_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.yzw;
    let t = 2.0 * cross(u, v);
    return v + q.x * t + cross(u, t);
}

// Rotates `v` by the inverse of `q` (ENU -> body for `q_eb`).
fn q_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return q_rot(vec4<f32>(q.x, -q.yzw), v);
}

fn q_norm(q: vec4<f32>) -> vec4<f32> {
    return q * inverseSqrt(dot(q, q));
}

// Altitude above the sphere, (2 RE p_u + |p|^2) / (|p + R0| + RE): stable in
// f32 where |p + R0| - RE would cancel.
fn alt_sphere(p: vec3<f32>) -> f32 {
    let r = length(vec3<f32>(p.x, p.y, RE + p.z));
    return (2.0 * RE * p.z + dot(p, p)) / (r + RE);
}

fn local_up(p: vec3<f32>) -> vec3<f32> {
    return normalize(vec3<f32>(p.x, p.y, RE + p.z));
}

// In: p (3 f32). Out: alt, up.xyz (4 f32).
@compute @workgroup_size(64)
fn probe_frame(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 3u * i;
    let p = vec3<f32>(
        bitcast<f32>(probe_in[b]),
        bitcast<f32>(probe_in[b + 1u]),
        bitcast<f32>(probe_in[b + 2u]),
    );
    let up = local_up(p);
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(alt_sphere(p));
    probe_out[o + 1u] = bitcast<u32>(up.x);
    probe_out[o + 2u] = bitcast<u32>(up.y);
    probe_out[o + 3u] = bitcast<u32>(up.z);
}

// In: hi, lo, d (f32 bits) and n (u32). Out: hi, lo after n additions of d.
@compute @workgroup_size(64)
fn probe_add_comp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 4u * i;
    var hi = bitcast<f32>(probe_in[b]);
    var lo = bitcast<f32>(probe_in[b + 1u]);
    let d = bitcast<f32>(probe_in[b + 2u]);
    let n = probe_in[b + 3u];
    for (var k = 0u; k < n; k++) {
        let r = add_comp(hi, lo, d);
        hi = r.x;
        lo = r.y;
    }
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(hi);
    probe_out[o + 1u] = bitcast<u32>(lo);
}
