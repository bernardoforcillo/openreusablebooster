//! Modelli di vento.

use nalgebra::Vector3;

/// Vento in frame ENU (est, nord, alto) locale.
pub trait Wind {
    fn wind_enu(&self, alt_m: f64, t: f64) -> Vector3<f64>;
}

/// Vento costante.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantWind(pub Vector3<f64>);

impl Wind for ConstantWind {
    fn wind_enu(&self, _alt_m: f64, _t: f64) -> Vector3<f64> {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_wind_is_constant() {
        let w = ConstantWind(Vector3::new(1.0, -2.0, 0.5));
        assert_eq!(w.wind_enu(0.0, 0.0), w.wind_enu(5000.0, 100.0));
        assert_eq!(w.wind_enu(0.0, 0.0), Vector3::new(1.0, -2.0, 0.5));
    }
}
