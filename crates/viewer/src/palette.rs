//! Colori della scena, in spazio lineare (la superficie e' sRGB: la GPU
//! converte in uscita). Il commento riporta l'sRGB 8 bit atteso con fattore
//! di luce 1, su cui si basano i classificatori di colore dei test sui pixel.

/// Cielo (clear, non illuminato). sRGB ≈ (89, 137, 196).
pub const SKY: [f32; 4] = [0.10, 0.25, 0.55, 1.0];

/// Terreno. sRGB ≈ (89, 97, 74).
pub const GROUND: [f32; 4] = [0.10, 0.12, 0.07, 1.0];

/// Piattaforma di cemento. sRGB ≈ (137, 137, 137).
pub const PAD: [f32; 4] = [0.25, 0.25, 0.25, 1.0];

/// Corpo del booster. sRGB ≈ (243, 243, 246).
pub const BOOSTER_BODY: [f32; 4] = [0.90, 0.90, 0.92, 1.0];

/// Gambe e base motore. sRGB ≈ (108, 108, 114).
pub const BOOSTER_DARK: [f32; 4] = [0.15, 0.15, 0.17, 1.0];

/// Direzione verso il sole (ENU): sud-est, alto. Non e' unitaria
/// (norma ≈ 1.005): `SceneRenderer` la normalizza prima dell'uniform.
pub const LIGHT_DIR: [f32; 3] = [0.4, -0.6, 0.7];

/// Quota di luce ambiente: lo shader calcola
/// `colore · (AMBIENT + (1 − AMBIENT)·max(n·l, 0))`.
pub const AMBIENT: f32 = 0.35;
