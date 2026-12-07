use orb_lab_gpu::layout::PURPOSE_OBS;
use orb_lab_gpu::rng::*;

#[test]
fn philox_kat_vectors() {
    assert_eq!(
        philox4x32_10([0; 4], [0; 2]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        philox4x32_10([0xffff_ffff; 4], [0xffff_ffff; 2]),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    assert_eq!(
        philox4x32_10(
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0]
        ),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}

#[test]
fn mulhilo32_edges() {
    assert_eq!(mulhilo32(0xFFFF_FFFF, 0xFFFF_FFFF), (0xFFFF_FFFE, 1));
    assert_eq!(mulhilo32(0x1_0000, 0x1_0000), (1, 0));
}

#[test]
fn splitmix64_reference() {
    assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    assert_eq!(key_from_seed(0), [0x7B1D_CDAF, 0xE220_A839]);
}

#[test]
fn counter_layout() {
    assert_eq!(counter(7, 3, 99, 2, 5), [7, 3, 99, 0x0200_0005]);
}

#[test]
fn u01_range() {
    assert_eq!(u01(0), 0.0);
    assert_eq!(u01(u32::MAX), 1.0 - 2f32.powi(-24));
}

#[test]
fn box_muller_bounds() {
    let xs = [0u32, 0x8000_0000, u32::MAX];
    for x in xs {
        assert_eq!(box_muller(0, x), [0.0, 0.0]);
    }
    let z = box_muller(u32::MAX, 0);
    let norm = (z[0] * z[0] + z[1] * z[1]).sqrt();
    assert!((norm - (48.0 * 2f64.ln()).sqrt()).abs() < 1e-6, "{norm}");
    for a in [0x100u32, 0x1FF, 0x200] {
        for x in xs {
            let z = box_muller(a, x);
            assert!(z[0].is_finite() && z[1].is_finite());
            assert!((z[0] * z[0] + z[1] * z[1]).sqrt() <= 1e-3);
        }
    }
}

#[test]
fn normals_have_unit_moments() {
    let key = key_from_seed(42);
    let (mut s, mut s2, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..250_000u32 {
        for v in normals4(key, counter(0, 0, i, PURPOSE_OBS, 0)) {
            s += v;
            s2 += v * v;
            n += 1.0;
        }
    }
    let mean = s / n;
    let var = s2 / n - mean * mean;
    println!("mean {mean:e} var {var}");
    assert!(mean.abs() < 0.005, "mean {mean}");
    assert!((var - 1.0).abs() < 0.01, "var {var}");
}
