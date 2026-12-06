//! US Standard Atmosphere 1976.
//!
//! The input of `Atmosphere::sample` is the GEOPOTENTIAL altitude in metres, not
//! the geometric one: the tabulated US76 values (e.g. 11000 m -> 216.65 K) are
//! geopotential. Anyone starting from a geometric altitude must convert it with
//! `earth::geometric_to_geopotential`. Valid from 0 to 84852 m geopotential
//! (= 86 km geometric); outside the range the altitude is clamped to the edges, so
//! values stay finite even at negative altitude or above 86 km.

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
}
