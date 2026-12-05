//! Risposta del motore al comando: ritardo d'accensione e primo ordine sulla
//! manetta.

/// Dinamica tra la manetta comandata e quella reale del motore.
///
/// - Accensione: con `engine_on` e manetta > 0 il motore resta spento per
///   `ignition_delay` secondi, poi si accende a `start_level` (la manetta
///   minima del motore).
/// - Acceso: la manetta reale segue il comando con un primo ordine di
///   costante `tau` (passo esatto `1 - exp(-dt/tau)`; `tau <= 0` = istantanea).
/// - Spegnimento (`engine_on = false` o manetta 0): immediato, senza coda di
///   spinta; una nuova accensione ripaga il ritardo.
#[derive(Debug, Clone, PartialEq)]
pub struct ThrottleActuator {
    /// Costante di tempo del primo ordine, s.
    pub tau: f64,
    /// Ritardo tra il comando di accensione e la spinta, s.
    pub ignition_delay: f64,
    /// Manetta all'istante dell'accensione (frazione).
    pub start_level: f64,
    /// Tempo trascorso dal comando di accensione, s.
    on_time: f64,
    lit: bool,
    level: f64,
}

impl ThrottleActuator {
    pub fn new(tau: f64, ignition_delay: f64, start_level: f64) -> Self {
        Self {
            tau,
            ignition_delay: ignition_delay.max(0.0),
            start_level: start_level.clamp(0.0, 1.0),
            on_time: 0.0,
            lit: false,
            level: 0.0,
        }
    }

    /// Manetta reale corrente (0 = spento).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Avanza di `dt` con il comando (`engine_on`, `throttle` in [0, 1]) e
    /// restituisce la manetta reale.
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
            1.0 - (-dt / self.tau).exp()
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

    #[test]
    fn ignition_delay_is_exact_in_ticks() {
        let dt = 1e-3;
        let mut a = ThrottleActuator::new(0.1, 0.2, 0.4);
        let first_on = (1..=1000).find(|_| a.update(true, 1.0, dt) > 0.0).unwrap();
        // Spinta dal tick in cui sono trascorsi 0.2 s.
        assert_eq!(first_on, 200);
        assert_eq!(a.level(), 0.4);
    }

    #[test]
    fn first_order_step_response_matches_analytic() {
        // Dopo l'accensione: level(t) = 1 - (1 - s0) exp(-t / tau).
        let (dt, tau, s0) = (1e-3, 0.1, 0.4);
        let mut a = ThrottleActuator::new(tau, 0.0, s0);
        assert_eq!(a.update(true, 1.0, dt), s0);
        for k in 1..=500 {
            let l = a.update(true, 1.0, dt);
            let t = k as f64 * dt;
            let exact = 1.0 - (1.0 - s0) * (-t / tau).exp();
            assert!((l - exact).abs() < 1e-12, "t = {t}: {l} vs {exact}");
        }
        // Un tau a 63.2%: dopo tau la distanza dal comando e' e^-1.
        let mut a = ThrottleActuator::new(tau, 0.0, 1.0);
        a.update(true, 1.0, dt);
        for _ in 0..100 {
            a.update(true, 0.5, dt);
        }
        assert!((a.level() - (0.5 + 0.5 * (-1.0_f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn shutdown_is_immediate_and_reignition_pays_delay() {
        let dt = 1e-3;
        let mut a = ThrottleActuator::new(0.1, 0.05, 0.4);
        for _ in 0..100 {
            a.update(true, 0.8, dt);
        }
        assert!(a.level() > 0.4);
        assert_eq!(a.update(false, 0.8, dt), 0.0);
        assert_eq!(a.update(true, 0.0, dt), 0.0);
        let n = (1..=1000).find(|_| a.update(true, 0.8, dt) > 0.0).unwrap();
        assert_eq!(n, 50);
    }

    #[test]
    fn zero_tau_and_delay_is_instant() {
        let mut a = ThrottleActuator::new(0.0, 0.0, 0.4);
        assert_eq!(a.update(true, 0.7, 1e-3), 0.4);
        assert_eq!(a.update(true, 0.7, 1e-3), 0.7);
        assert_eq!(a.update(true, f64::NAN, 1e-3), 0.0);
        assert_eq!(a.update(true, 0.7, -1.0), 0.4);
    }
}
