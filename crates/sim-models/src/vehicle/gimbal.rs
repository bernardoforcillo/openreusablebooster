//! Attuatore gimbal a due assi: primo ordine, limite di velocita, limite d'angolo.

#[derive(Debug, Clone, PartialEq)]
pub struct GimbalActuator {
    /// Escursione massima per asse, rad.
    pub max_angle: f64,
    /// Velocita massima, rad/s.
    pub max_rate: f64,
    /// Costante di tempo del primo ordine, s.
    pub tau: f64,
    angle: [f64; 2],
}

impl GimbalActuator {
    pub fn new(max_angle: f64, max_rate: f64, tau: f64) -> Self {
        Self {
            max_angle: max_angle.max(0.0),
            max_rate: max_rate.max(0.0),
            tau,
            angle: [0.0; 2],
        }
    }

    /// Angoli correnti `[asse y, asse z]`, rad.
    pub fn angle(&self) -> [f64; 2] {
        self.angle
    }

    /// Avanza di `dt` verso il comando `cmd` (rad) e restituisce gli angoli.
    pub fn update(&mut self, cmd: [f64; 2], dt: f64) -> [f64; 2] {
        // Passo esatto del primo ordine; tau <= 0 significa risposta istantanea.
        let dt = dt.max(0.0);
        let k = if self.tau > 0.0 {
            1.0 - (-dt / self.tau).exp()
        } else {
            1.0
        };
        let max_step = self.max_rate * dt;
        for (a, c) in self.angle.iter_mut().zip(cmd) {
            let step = ((c - *a) * k).clamp(-max_step, max_step);
            *a = (*a + step).clamp(-self.max_angle, self.max_angle);
        }
        self.angle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gimbal_respects_rate_and_angle_limits() {
        let (max_angle, max_rate) = (5.0_f64.to_radians(), 20.0_f64.to_radians());
        let mut g = GimbalActuator::new(max_angle, max_rate, 0.05);
        let cmd = [10.0_f64.to_radians(), -10.0_f64.to_radians()];
        let dt = 0.001;
        let mut a = [0.0; 2];
        for _ in 0..100 {
            a = g.update(cmd, dt);
        }
        assert!(
            a[0] <= 2.0_f64.to_radians() + 1e-12,
            "{}",
            a[0].to_degrees()
        );
        assert!(a[1] >= -2.0_f64.to_radians() - 1e-12);
        for _ in 0..3000 {
            a = g.update(cmd, dt);
        }
        assert!((a[0] - max_angle).abs() < 1e-12);
        assert!((a[1] + max_angle).abs() < 1e-12);
    }

    #[test]
    fn gimbal_does_not_panic_on_negative_dt_or_limits() {
        let mut g = GimbalActuator::new(-1.0, -1.0, 0.05);
        assert_eq!(g.update([0.1, 0.1], -0.01), [0.0, 0.0]);
    }
}
