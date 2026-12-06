//! Motore a razzo: spinta e portata di massa in funzione di manetta e pressione ambiente.

/// Accelerazione di gravita standard usata per l'Isp, m/s^2.
pub const G0: f64 = 9.80665;

/// Spinta e portata di massa prodotte dal motore.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineOutput {
    /// Spinta lungo l'asse del motore, N.
    pub thrust: f64,
    /// Portata di massa di propellente (positiva), kg/s.
    pub mdot: f64,
}

pub trait Engine {
    /// `throttle` frazione richiesta, `p_amb` pressione ambiente in Pa,
    /// `prop_mass` propellente residuo in kg.
    fn output(&self, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput;

    /// Come [`Engine::output`] all'istante di missione `t` (s): permette ai
    /// decoratori di guasto di cambiare comportamento nel tempo. Il
    /// simulatore chiama solo questo metodo.
    fn output_at(&self, _t: f64, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        self.output(throttle, p_amb, prop_mass)
    }
}

/// Motore con spinta lineare nella manetta e correzione di contropressione.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearEngine {
    pub thrust_vac: f64,
    pub isp_vac: f64,
    pub exit_area: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
}

impl Engine for LinearEngine {
    fn output(&self, throttle: f64, p_amb: f64, prop_mass: f64) -> EngineOutput {
        if throttle <= 0.0 || prop_mass <= 0.0 {
            return EngineOutput {
                thrust: 0.0,
                mdot: 0.0,
            };
        }
        let thr = throttle.clamp(self.min_throttle, self.max_throttle);
        EngineOutput {
            thrust: thr * self.thrust_vac - p_amb * self.exit_area,
            mdot: thr * self.thrust_vac / (self.isp_vac * G0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn booster() -> LinearEngine {
        LinearEngine {
            thrust_vac: 914e3,
            isp_vac: 311.0,
            exit_area: 0.68,
            min_throttle: 0.40,
            max_throttle: 1.0,
        }
    }

    #[test]
    fn tsiolkovsky_vacuum_burn() {
        let e = booster();
        let (m_dry, mut prop) = (22200.0_f64, 10000.0_f64);
        let (dt, mut v) = (1e-4_f64, 0.0_f64);
        while prop > 0.0 {
            let o = e.output(1.0, 0.0, prop);
            let step = dt.min(prop / o.mdot);
            v += o.thrust / (m_dry + prop) * step;
            prop -= o.mdot * step;
        }
        let expected = 311.0 * G0 * ((22200.0 + 10000.0) / 22200.0_f64).ln();
        assert!(
            ((v - expected) / expected).abs() < 1e-3,
            "{v} vs {expected}"
        );
    }

    #[test]
    fn sea_level_thrust_reduced_by_back_pressure() {
        let o = booster().output(1.0, 101325.0, 1000.0);
        assert!((o.thrust - (914e3 - 101325.0 * 0.68)).abs() < 1e-6);
    }

    #[test]
    fn no_propellant_no_thrust() {
        let o = booster().output(1.0, 0.0, 0.0);
        assert_eq!((o.thrust, o.mdot), (0.0, 0.0));
    }

    #[test]
    fn throttle_clamped_to_min() {
        let e = booster();
        let a = e.output(0.1, 50e3, 1000.0);
        let b = e.output(0.40, 50e3, 1000.0);
        assert_eq!((a.thrust, a.mdot), (b.thrust, b.mdot));
    }
}
