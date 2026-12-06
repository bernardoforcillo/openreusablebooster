//! Resistenza aerodinamica e sua calibrazione in volo.
//!
//! Il veicolo scende motore avanti a incidenza circa nulla: la resistenza e'
//! `k_cal·ca0(M)·½ρv²·S`, con `k_cal` stimato in volo confrontando la forza
//! specifica assiale misurata (motore spento) con quella del modello.

use crate::config::VehicleParams;
use crate::env::Atmo;

/// Guadagno del filtro di calibrazione per aggiornamento.
const CAL_GAIN: f64 = 0.05;
/// Sotto questa decelerazione di modello (m/s^2) la misura non informa.
const CAL_MIN_ACCEL: f64 = 0.5;
/// Limiti del rapporto misura/modello accettato.
const CAL_RATIO_MIN: f64 = 0.7;
const CAL_RATIO_MAX: f64 = 1.3;

/// Stima in volo del fattore di correzione della resistenza.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragCalibrator {
    pub k_cal: f64,
}

impl Default for DragCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl DragCalibrator {
    /// Calibratore neutro (`k_cal = 1`).
    pub fn new() -> Self {
        DragCalibrator { k_cal: 1.0 }
    }

    /// Aggiorna con la forza specifica assiale misurata `f_meas_axial` (m/s^2,
    /// conta il modulo) e la decelerazione di resistenza del modello con
    /// `k_cal = 1`. Se il modello supera 0.5 m/s^2:
    /// `k_cal += 0.05·(clamp(|f_meas|/drag_model, 0.7, 1.3) − k_cal)`.
    /// Valori non finiti vengono ignorati.
    pub fn update(&mut self, f_meas_axial: f64, drag_model_accel: f64) {
        if !drag_model_accel.is_finite() || drag_model_accel <= CAL_MIN_ACCEL {
            return;
        }
        let ratio = libm::fabs(f_meas_axial) / drag_model_accel;
        if !ratio.is_finite() {
            return;
        }
        let r = ratio.clamp(CAL_RATIO_MIN, CAL_RATIO_MAX);
        self.k_cal += CAL_GAIN * (r - self.k_cal);
    }
}

/// Decelerazione di resistenza (modulo, m/s^2) alla velocita' aria `speed`
/// (conta il modulo) con massa `mass`: `k_cal·ca0(M)·½ρv²·S/m`.
pub fn drag_accel(p: &VehicleParams, atmo: &Atmo, speed: f64, mass: f64, k_cal: f64) -> f64 {
    let v = libm::fabs(speed);
    let mach = v / atmo.speed_of_sound;
    k_cal * p.ca0_at(mach) * 0.5 * atmo.density * v * v * p.ref_area / mass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;
    use crate::env::atmosphere;

    #[test]
    fn drag_calibration_converges_and_clamps() {
        let mut c = DragCalibrator::new();
        assert_eq!(c.k_cal, 1.0);
        for _ in 0..200 {
            c.update(-1.2 * 2.0, 2.0);
        }
        assert!((c.k_cal - 1.2).abs() < 1e-3, "{}", c.k_cal);

        let mut c = DragCalibrator::new();
        for _ in 0..200 {
            c.update(2.0 * 2.0, 2.0);
        }
        assert!((c.k_cal - 1.3).abs() < 1e-3, "{}", c.k_cal);

        let mut c = DragCalibrator::new();
        for _ in 0..200 {
            c.update(1.2 * 0.4, 0.4);
        }
        assert_eq!(c.k_cal, 1.0);
    }

    #[test]
    fn drag_calibration_ignores_non_finite() {
        let mut c = DragCalibrator::new();
        c.update(f64::NAN, 2.0);
        c.update(1.0, f64::NAN);
        c.update(f64::INFINITY, 2.0);
        assert_eq!(c.k_cal, 1.0);
    }

    #[test]
    fn drag_accel_formula() {
        let p = booster();
        let a = atmosphere(1000.0);
        let v = 250.0;
        let expect =
            1.1 * p.ca0_at(v / a.speed_of_sound) * 0.5 * a.density * v * v * p.ref_area / 27000.0;
        assert!((drag_accel(&p, &a, v, 27000.0, 1.1) - expect).abs() < 1e-12);
        assert_eq!(
            drag_accel(&p, &a, -v, 27000.0, 1.1),
            drag_accel(&p, &a, v, 27000.0, 1.1)
        );
    }
}
