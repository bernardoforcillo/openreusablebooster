//! Modello a bordo della risposta del motore al comando.

use crate::config::VehicleParams;

/// Stima della manetta reale dal comando, con la stessa semantica del
/// `ThrottleActuator` del simulatore:
///
/// - accensione: con `engine_on` e manetta > 0 il motore resta spento per
///   `ignition_delay_s`, poi si accende alla manetta minima;
/// - acceso: primo ordine verso il comando, passo esatto `1 − exp(−dt/τ)`
///   (`τ <= 0` = istantaneo);
/// - spegnimento (`engine_on = false`, manetta <= 0 o NaN): immediato; una
///   nuova accensione ripaga il ritardo.
///
/// Serve al FSW per stimare la manetta reale, quindi massa e spinta attesa.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleModel {
    tau: f64,
    ignition_delay: f64,
    start_level: f64,
    /// Tempo trascorso dal comando d'accensione, s.
    on_time: f64,
    lit: bool,
    level: f64,
}

impl ThrottleModel {
    pub fn new(v: &VehicleParams) -> Self {
        ThrottleModel {
            tau: v.throttle_tau_s,
            ignition_delay: v.ignition_delay_s.max(0.0),
            start_level: v.min_throttle.clamp(0.0, 1.0),
            on_time: 0.0,
            lit: false,
            level: 0.0,
        }
    }

    /// Manetta reale stimata (0 = spento).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Avanza di `dt` secondi con il comando e restituisce la manetta reale.
    pub fn update(&mut self, engine_on: bool, throttle: f64, dt: f64) -> f64 {
        let dt = dt.max(0.0);
        if !engine_on || throttle.is_nan() || throttle <= 0.0 {
            self.on_time = 0.0;
            self.lit = false;
            self.level = 0.0;
            return 0.0;
        }
        let cmd = throttle.min(1.0);
        self.on_time += dt;
        if !self.lit {
            // Tolleranza contro gli arrotondamenti della somma di dt.
            if self.on_time + 1e-9 < self.ignition_delay {
                return 0.0;
            }
            self.lit = true;
            self.level = self.start_level;
            return self.level;
        }
        let k = if self.tau > 0.0 {
            1.0 - libm::exp(-dt / self.tau)
        } else {
            1.0
        };
        self.level += (cmd - self.level) * k;
        self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::booster;

    #[test]
    fn throttle_model_delay_and_lag() {
        let mut v = booster();
        v.ignition_delay_s = 0.2;
        v.throttle_tau_s = 0.1;
        v.min_throttle = 0.4;
        let dt = 0.01;
        let mut t = ThrottleModel::new(&v);
        for i in 1..=19 {
            assert_eq!(t.update(true, 0.8, dt), 0.0, "passo {i}");
        }
        assert!(t.update(true, 0.8, dt) >= 0.4);
        for _ in 0..100 {
            assert!(t.update(true, 0.8, dt) >= 0.4);
        }
        assert!((t.level() - 0.8).abs() < 1e-4, "{}", t.level());
        assert_eq!(t.update(false, 0.8, dt), 0.0);
        assert_eq!(t.level(), 0.0);
    }
}
