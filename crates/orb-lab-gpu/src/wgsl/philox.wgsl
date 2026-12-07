// philox: Philox4x32-10 counter RNG, uniforms and Box-Muller normals
// (Decision 13; the CPU twin is `rng.rs`).

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

// Full 32x32 -> 64 bit product as (hi, lo), with a 16-bit split for the
// high word.
fn mulhilo32(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu;
    let ah = a >> 16u;
    let bl = b & 0xFFFFu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    let hi = hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, a * b);
}

fn philox4x32_10(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
    var c = ctr;
    var k = key;
    for (var r = 0u; r < 10u; r++) {
        let p0 = mulhilo32(PHILOX_M0, c.x);
        let p1 = mulhilo32(PHILOX_M1, c.z);
        c = vec4<u32>(p1.x ^ c.y ^ k.x, p1.y, p0.x ^ c.w ^ k.y, p0.y);
        k = k + vec2<u32>(PHILOX_W0, PHILOX_W1);
    }
    return c;
}

// Uniform in [0, 1) from the top 24 bits: f32(x >> 8) * 2^-24.
fn u01(x: u32) -> f32 {
    return f32(x >> 8u) * 5.9604645e-8;
}

// Box-Muller pair. The max(0, .) clamp keeps r finite where a conforming
// log(1 - 2^-24) returns a value >= 0.
fn box_muller(a: u32, b: u32) -> vec2<f32> {
    let u1 = 1.0 - u01(a);
    let r = sqrt(max(0.0, -2.0 * log(u1)));
    let th = 6.283185307179586 * (u01(b) - 0.5);
    return vec2<f32>(r * cos(th), r * sin(th));
}

fn normals4(key: vec2<u32>, ctr: vec4<u32>) -> vec4<f32> {
    let w = philox4x32_10(ctr, key);
    return vec4<f32>(box_muller(w.x, w.y), box_muller(w.z, w.w));
}

// In: ctr[4], key[2] (u32). Out: x[4] (u32) and normals4 (f32 bits).
@compute @workgroup_size(64)
fn probe_philox(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 6u * i;
    let ctr = vec4<u32>(probe_in[b], probe_in[b + 1u], probe_in[b + 2u], probe_in[b + 3u]);
    let key = vec2<u32>(probe_in[b + 4u], probe_in[b + 5u]);
    let x = philox4x32_10(ctr, key);
    let z = normals4(key, ctr);
    let o = PU.out_stride * i;
    probe_out[o] = x.x;
    probe_out[o + 1u] = x.y;
    probe_out[o + 2u] = x.z;
    probe_out[o + 3u] = x.w;
    probe_out[o + 4u] = bitcast<u32>(z.x);
    probe_out[o + 5u] = bitcast<u32>(z.y);
    probe_out[o + 6u] = bitcast<u32>(z.z);
    probe_out[o + 7u] = bitcast<u32>(z.w);
}

// In: a, b (u32). Out: box_muller(a, b) (2 f32 bits).
@compute @workgroup_size(64)
fn probe_box_muller(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let z = box_muller(probe_in[2u * i], probe_in[2u * i + 1u]);
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(z.x);
    probe_out[o + 1u] = bitcast<u32>(z.y);
}
