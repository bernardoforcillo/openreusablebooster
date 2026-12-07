//! Philox4x32-10, splitmix64, uniforms and Box-Muller (Task 2).

pub const PHILOX_M0: u32 = 0xD251_1F53;
pub const PHILOX_M1: u32 = 0xCD9E_8D57;
pub const PHILOX_W0: u32 = 0x9E37_79B9;
pub const PHILOX_W1: u32 = 0xBB67_AE85;

/// Full 32x32 -> 64 bit product as `(hi, lo)`.
pub fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

/// Philox4x32 with 10 rounds (Random123).
pub fn philox4x32_10(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = ctr;
    let mut k = key;
    for _ in 0..10 {
        let (hi0, lo0) = mulhilo32(PHILOX_M0, c[0]);
        let (hi1, lo1) = mulhilo32(PHILOX_M1, c[2]);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        k = [k[0].wrapping_add(PHILOX_W0), k[1].wrapping_add(PHILOX_W1)];
    }
    c
}

/// SplitMix64 finalizer (same as `sim-runner`'s campaign config).
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Philox key of a seed: `[lo32, hi32]` of `splitmix64(seed)`.
pub fn key_from_seed(seed: u64) -> [u32; 2] {
    let h = splitmix64(seed);
    [h as u32, (h >> 32) as u32]
}

/// Counter of one 4-word block.
pub fn counter(env_id: u32, episode_id: u32, tick: u32, purpose: u32, block: u32) -> [u32; 4] {
    [env_id, episode_id, tick, (purpose << 24) | block]
}

/// Uniform in `[0, 1)` from the top 24 bits.
pub fn u01(x: u32) -> f32 {
    (x >> 8) as f32 * 5.960_464_5e-8
}

/// Box-Muller pair from two words, computed in f64.
pub fn box_muller(a: u32, b: u32) -> [f64; 2] {
    let u1 = 1.0 - f64::from(u01(a));
    let r = (-2.0 * u1.ln()).max(0.0).sqrt();
    let th = std::f64::consts::TAU * (f64::from(u01(b)) - 0.5);
    [r * th.cos(), r * th.sin()]
}

/// Four uniforms of one block.
pub fn uniforms4(key: [u32; 2], ctr: [u32; 4]) -> [f32; 4] {
    philox4x32_10(ctr, key).map(u01)
}

/// Four normals of one block (two Box-Muller pairs).
pub fn normals4(key: [u32; 2], ctr: [u32; 4]) -> [f64; 4] {
    let w = philox4x32_10(ctr, key);
    let p = box_muller(w[0], w[1]);
    let q = box_muller(w[2], w[3]);
    [p[0], p[1], q[0], q[1]]
}
