//! Scenario di simulazione letto da TOML. Angoli nel file in gradi.

use serde::Deserialize;
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum ScenarioError {
    Io(std::io::Error),
    Parse(toml::de::Error),
    Invalid(String),
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "errore di lettura: {e}"),
            Self::Parse(e) => write!(f, "errore TOML: {e}"),
            Self::Invalid(s) => write!(f, "scenario non valido: {s}"),
        }
    }
}

impl std::error::Error for ScenarioError {}

/// Condizioni iniziali.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialConfig {
    /// Quota geometrica sopra la sfera di raggio RE, m. Deve essere > 0.
    pub alt_m: f64,
    /// Velocita' relativa al suolo in ENU locale al pad, m/s.
    pub vel_enu_mps: [f64; 3],
    /// Inclinazione dell'asse +x corpo (muso) dalla verticale locale, gradi.
    pub tilt_deg: f64,
    /// Direzione verso cui il muso e' inclinato, gradi da nord verso est.
    pub tilt_azimuth_deg: f64,
    pub prop_mass_kg: f64,
    /// Velocita' angolare inerziale in assi corpo, rad/s.
    pub omega_b: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvConfig {
    /// `false` = vuoto: nessuna forza aerodinamica, pressione ambiente 0.
    pub atmosphere: bool,
    /// Vento costante in ENU locale, m/s.
    pub wind_enu_mps: [f64; 3],
}

/// Frequenze del loop, Hz interi. `fsw_hz`, `telemetry_hz` e le frequenze dei
/// sensori devono dividere `physics_hz`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RatesConfig {
    pub physics_hz: u32,
    pub fsw_hz: u32,
    pub telemetry_hz: u32,
}

impl Default for RatesConfig {
    fn default() -> Self {
        Self {
            physics_hz: 1000,
            fsw_hz: 100,
            telemetry_hz: 100,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    pub seed: u64,
    pub duration_s: f64,
    pub pad_lat_deg: f64,
    pub pad_lon_deg: f64,
    pub initial: InitialConfig,
    pub env: EnvConfig,
    #[serde(default)]
    pub rates: RatesConfig,
}

impl Scenario {
    pub fn load(path: &Path) -> Result<Scenario, ScenarioError> {
        let text = std::fs::read_to_string(path).map_err(ScenarioError::Io)?;
        text.parse()
    }

    /// Controlla valori finiti, range e divisibilita' delle frequenze di
    /// `[rates]` (le frequenze dei sensori sono controllate da `Simulation::new`).
    pub fn validate(&self) -> Result<(), ScenarioError> {
        fn bad(name: &str, why: &str) -> Result<(), ScenarioError> {
            Err(ScenarioError::Invalid(format!("{name}: {why}")))
        }
        fn finite(name: &str, v: f64) -> Result<(), ScenarioError> {
            if v.is_finite() {
                Ok(())
            } else {
                bad(name, "deve essere finito")
            }
        }
        if !(self.duration_s.is_finite() && self.duration_s > 0.0) {
            return bad("duration_s", "deve essere finito e > 0");
        }
        if !(self.pad_lat_deg.is_finite() && self.pad_lat_deg.abs() <= 90.0) {
            return bad("pad_lat_deg", "deve essere in [-90, 90]");
        }
        finite("pad_lon_deg", self.pad_lon_deg)?;
        let i = &self.initial;
        // Regola: si parte sempre sopra il terreno. Il contatto col suolo e'
        // rilevato come passaggio da quota > 0 a <= 0, quindi una partenza a
        // quota <= 0 non lo genererebbe mai e il veicolo attraverserebbe il
        // terreno.
        if !(i.alt_m.is_finite() && i.alt_m > 0.0) {
            return bad(
                "initial.alt_m",
                "deve essere finito e > 0 (sopra il terreno)",
            );
        }
        for v in i.vel_enu_mps.iter().chain(&i.omega_b) {
            finite("initial.vel_enu_mps/omega_b", *v)?;
        }
        finite("initial.tilt_deg", i.tilt_deg)?;
        finite("initial.tilt_azimuth_deg", i.tilt_azimuth_deg)?;
        if !(i.prop_mass_kg.is_finite() && i.prop_mass_kg >= 0.0) {
            return bad("initial.prop_mass_kg", "deve essere finito e >= 0");
        }
        for v in self.env.wind_enu_mps {
            finite("env.wind_enu_mps", v)?;
        }
        let r = &self.rates;
        if r.physics_hz == 0 || r.physics_hz > 1_000_000_000 {
            return bad("rates.physics_hz", "deve essere in [1, 1e9]");
        }
        for (name, hz) in [
            ("rates.fsw_hz", r.fsw_hz),
            ("rates.telemetry_hz", r.telemetry_hz),
        ] {
            if hz == 0 || !r.physics_hz.is_multiple_of(hz) {
                return bad(name, "deve essere > 0 e dividere physics_hz");
            }
        }
        if self.duration_s * f64::from(r.physics_hz) > 1.0e12 {
            return bad("duration_s", "troppi tick");
        }
        Ok(())
    }
}

impl std::str::FromStr for Scenario {
    type Err = ScenarioError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let sc: Scenario = toml::from_str(s).map_err(ScenarioError::Parse)?;
        sc.validate()?;
        Ok(sc)
    }
}
