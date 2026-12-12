//! US Standard Atmosphere 1976 (`UsStd1976`) and its extension above 86 km
//! (`Us76Extended`).
//!
//! The input of `Atmosphere::sample` is the GEOPOTENTIAL altitude in metres, not
//! the geometric one: the tabulated US76 values (e.g. 11000 m -> 216.65 K) are
//! geopotential. Anyone starting from a geometric altitude must convert it with
//! `earth::geometric_to_geopotential`. Valid from 0 to 84852 m geopotential
//! (= 86 km geometric); outside the range the altitude is clamped to the edges, so
//! values stay finite even at negative altitude or above 86 km. `Us76Extended`
//! is identical up to 84852 m and continues above it with an isothermal
//! exponential tail.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmoSample {
    pub density: f64,
    pub pressure: f64,
    pub temperature: f64,
    pub speed_of_sound: f64,
}

pub trait Atmosphere {
    /// `geopotential_alt_m`: geopotential altitude [m] (see the module docs).
    fn sample(&self, geopotential_alt_m: f64) -> AtmoSample;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UsStd1976;

/// Vacuum: zero density, pressure and speed of sound (no aerodynamic force,
/// engine without back pressure).
#[derive(Debug, Clone, Copy, Default)]
pub struct Vacuum;

impl Atmosphere for Vacuum {
    fn sample(&self, _geopotential_alt_m: f64) -> AtmoSample {
        AtmoSample {
            density: 0.0,
            pressure: 0.0,
            temperature: 0.0,
            speed_of_sound: 0.0,
        }
    }
}

const G0: f64 = 9.80665;
const R_AIR: f64 = 287.05287;
const GAMMA: f64 = 1.4;
const P0: f64 = 101_325.0;
const T0: f64 = 288.15;
const H_MAX: f64 = 84_852.0;

/// (base geopotential altitude [m], gradient [K/m]).
const LAYERS: [(f64, f64); 7] = [
    (0.0, -0.0065),
    (11_000.0, 0.0),
    (20_000.0, 0.001),
    (32_000.0, 0.0028),
    (47_000.0, 0.0),
    (51_000.0, -0.0028),
    (71_000.0, -0.002),
];

impl Atmosphere for UsStd1976 {
    fn sample(&self, geopotential_alt_m: f64) -> AtmoSample {
        let h = if geopotential_alt_m.is_nan() {
            0.0
        } else {
            geopotential_alt_m.clamp(0.0, H_MAX)
        };

        let (mut tb, mut pb) = (T0, P0);
        let mut temperature = T0;
        let mut pressure = P0;
        for (i, &(hb, lapse)) in LAYERS.iter().enumerate() {
            let top = LAYERS.get(i + 1).map_or(f64::INFINITY, |l| l.0);
            let dh_full = top.min(h) - hb;
            if h <= hb && i > 0 {
                break;
            }
            let dh = dh_full.max(0.0);
            let t_end = tb + lapse * dh;
            let p_end = if lapse == 0.0 {
                pb * (-G0 * dh / (R_AIR * tb)).exp()
            } else {
                pb * (t_end / tb).powf(-G0 / (R_AIR * lapse))
            };
            temperature = t_end;
            pressure = p_end;
            if h < top {
                break;
            }
            tb = t_end;
            pb = p_end;
        }
        AtmoSample {
            density: pressure / (R_AIR * temperature),
            pressure,
            temperature,
            speed_of_sound: (GAMMA * R_AIR * temperature).sqrt(),
        }
    }
}

/// Temperature of the 71-84.852 km layer at `H_MAX` [K] (186.946 K), the
/// constant temperature of the isothermal tail. The expression repeats, in the
/// same order, the per-layer sums that `UsStd1976::sample` performs, so it is
/// bit-identical to `UsStd1976.sample(H_MAX).temperature`.
pub const TAIL_T_K: f64 = T0
    + LAYERS[0].1 * (LAYERS[1].0 - LAYERS[0].0)
    + LAYERS[1].1 * (LAYERS[2].0 - LAYERS[1].0)
    + LAYERS[2].1 * (LAYERS[3].0 - LAYERS[2].0)
    + LAYERS[3].1 * (LAYERS[4].0 - LAYERS[3].0)
    + LAYERS[4].1 * (LAYERS[5].0 - LAYERS[4].0)
    + LAYERS[5].1 * (LAYERS[6].0 - LAYERS[5].0)
    + LAYERS[6].1 * (H_MAX - LAYERS[6].0);

/// Scale height of the isothermal tail, `R_AIR * TAIL_T_K / G0` [m] (5472.1 m).
pub fn tail_scale_height_m() -> f64 {
    R_AIR * TAIL_T_K / G0
}

/// US76 extended above 86 km. At or below `H_MAX` (84 852 m geopotential) it
/// delegates to `UsStd1976` and is bit-identical to it (NaN and negative
/// altitudes included); above it the atmosphere is isothermal at `TAIL_T_K`
/// with pressure `p_top * exp(-(h - H_MAX) / H_S)`, `H_S = tail_scale_height_m()`.
/// `UsStd1976` keeps its clamp (GPU twin parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct Us76Extended;

impl Atmosphere for Us76Extended {
    fn sample(&self, geopotential_alt_m: f64) -> AtmoSample {
        if geopotential_alt_m.is_nan() || geopotential_alt_m <= H_MAX {
            return UsStd1976.sample(geopotential_alt_m);
        }
        let p_top = UsStd1976.sample(H_MAX).pressure;
        let temperature = TAIL_T_K;
        let pressure = p_top * (-(geopotential_alt_m - H_MAX) / tail_scale_height_m()).exp();
        AtmoSample {
            density: pressure / (R_AIR * temperature),
            pressure,
            temperature,
            speed_of_sound: (GAMMA * R_AIR * temperature).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn vacuum_is_empty() {
        for h in [-1.0, 0.0, 5000.0] {
            let a = Vacuum.sample(h);
            assert_eq!((a.density, a.pressure, a.speed_of_sound), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn atmosphere_sea_level() {
        let a = UsStd1976.sample(0.0);
        assert_relative_eq!(a.density, 1.225, max_relative = 1e-3);
        assert_relative_eq!(a.pressure, 101325.0, max_relative = 1e-4);
        assert_relative_eq!(a.temperature, 288.15, max_relative = 1e-6);
        assert_relative_eq!(a.speed_of_sound, 340.29, max_relative = 1e-3);
    }

    #[test]
    fn atmosphere_tropopause() {
        let a = UsStd1976.sample(11_000.0);
        assert_relative_eq!(a.temperature, 216.65, max_relative = 1e-4);
        assert_relative_eq!(a.pressure, 22632.1, max_relative = 5e-3);
    }

    #[test]
    fn atmosphere_out_of_range_is_finite() {
        for h in [-500.0, 90_000.0, 1e7] {
            let a = UsStd1976.sample(h);
            assert!(a.density.is_finite() && a.density >= 0.0 && a.pressure.is_finite());
        }
    }

    #[test]
    fn atmosphere_clamps_to_edges() {
        let lo = UsStd1976.sample(-500.0);
        let z = UsStd1976.sample(0.0);
        assert_eq!(lo.pressure, z.pressure);
        assert_eq!(
            UsStd1976.sample(1e7).pressure,
            UsStd1976.sample(84_852.0).pressure
        );
    }

    #[test]
    fn atmosphere_monotonic_pressure_and_top_values() {
        let mut prev = f64::INFINITY;
        for k in 0..=84 {
            let p = UsStd1976.sample(k as f64 * 1000.0).pressure;
            assert!(p < prev);
            prev = p;
        }
        // US76 at 20 km geopotential ~ 5474.9 Pa
        let a = UsStd1976.sample(20_000.0);
        assert_relative_eq!(a.pressure, 5474.9, max_relative = 5e-3);
        // 86 km: T = 186.87 K
        assert_relative_eq!(
            UsStd1976.sample(84_852.0).temperature,
            186.87,
            max_relative = 1e-3
        );
    }

    use crate::env::earth::geometric_to_geopotential;

    #[test]
    fn extended_matches_us76_up_to_h_max() {
        let mut hs: Vec<f64> = (0..=84).map(|k| k as f64 * 1000.0).collect();
        hs.push(H_MAX);
        for h in hs {
            let a = Us76Extended.sample(h);
            let b = UsStd1976.sample(h);
            for (x, y) in [
                (a.density, b.density),
                (a.pressure, b.pressure),
                (a.temperature, b.temperature),
                (a.speed_of_sound, b.speed_of_sound),
            ] {
                assert_eq!(x.to_bits(), y.to_bits(), "h = {h}");
            }
        }
    }

    #[test]
    fn tail_is_continuous_and_isothermal() {
        let top = Us76Extended.sample(H_MAX);
        assert_eq!(top.temperature.to_bits(), TAIL_T_K.to_bits());
        let a = Us76Extended.sample(H_MAX + 1e-6);
        assert!((a.pressure / top.pressure - 1.0).abs() < 1e-9);
        assert!((a.density / top.density - 1.0).abs() < 1e-9);
        for h in [H_MAX + 1e-6, 90_000.0, 150_000.0, 1e6] {
            assert_eq!(Us76Extended.sample(h).temperature, TAIL_T_K);
        }
        assert_relative_eq!(TAIL_T_K, 186.946, max_relative = 1e-9);
        assert_relative_eq!(top.speed_of_sound, 274.1, max_relative = 1e-3);
    }

    #[test]
    fn density_at_100km_geometric() {
        let rho = Us76Extended
            .sample(geometric_to_geopotential(100_000.0))
            .density;
        assert_relative_eq!(rho, 5.79e-7, max_relative = 1e-2);
    }

    #[test]
    fn tail_monotonic_and_finite_to_1000km() {
        let mut prev = f64::INFINITY;
        for k in 85..=200 {
            let rho = Us76Extended.sample(k as f64 * 1000.0).density;
            assert!(rho < prev, "k = {k}");
            prev = rho;
        }
        let mut h = 0.0;
        while h <= 1e6 {
            let a = Us76Extended.sample(h);
            assert!(a.density.is_finite() && a.density >= 0.0, "h = {h}");
            assert!(a.pressure.is_finite() && a.pressure >= 0.0, "h = {h}");
            h += 1000.0;
        }
        for h in [f64::NAN, f64::INFINITY, -500.0] {
            let a = Us76Extended.sample(h);
            assert!(a.density.is_finite() && a.density >= 0.0, "h = {h}");
        }
    }

    #[test]
    fn tail_scale_height() {
        assert!((tail_scale_height_m() - 5472.1).abs() < 0.1);
    }
}
