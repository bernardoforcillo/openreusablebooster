/// Tempo di missione in nanosecondi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TimeNs(pub u64);

impl TimeNs {
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 / 1e9
    }

    /// Differenza `self - earlier` in secondi, con segno.
    pub fn secs_since(self, earlier: TimeNs) -> f64 {
        (self.0 as i128 - earlier.0 as i128) as f64 / 1e9
    }

    /// Arrotonda al nanosecondo più vicino. Input negativi (e NaN) saturano a 0.
    pub fn from_secs_f64(s: f64) -> Self {
        TimeNs((s * 1e9 + 0.5) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_orders_and_subtracts() {
        assert!(TimeNs(1) < TimeNs(2));
        assert_eq!(TimeNs(1_500_000_000).secs_since(TimeNs(1_000_000_000)), 0.5);
        assert_eq!(TimeNs(0).secs_since(TimeNs(250_000_000)), -0.25);
        assert_eq!(TimeNs::default(), TimeNs(0));
    }

    #[test]
    fn time_roundtrip() {
        assert_eq!(TimeNs::from_secs_f64(1.5).0, 1_500_000_000);
        assert_eq!(TimeNs(250_000_000).as_secs_f64(), 0.25);
    }
}
