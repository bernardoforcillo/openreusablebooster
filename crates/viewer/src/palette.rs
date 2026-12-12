//! Scene colours, in linear space (the surface is sRGB: the GPU
//! converts on output). The comment gives the expected 8-bit sRGB at light
//! factor 1, on which the pixel-test colour classifiers are based.

/// Sky (clear, unlit). sRGB ≈ (89, 137, 196).
pub const SKY: [f32; 4] = [0.10, 0.25, 0.55, 1.0];

/// Terrain. sRGB ≈ (89, 97, 74).
pub const GROUND: [f32; 4] = [0.10, 0.12, 0.07, 1.0];

/// Concrete platform. sRGB ≈ (137, 137, 137).
pub const PAD: [f32; 4] = [0.25, 0.25, 0.25, 1.0];

/// Booster body. sRGB ≈ (243, 243, 246).
pub const BOOSTER_BODY: [f32; 4] = [0.90, 0.90, 0.92, 1.0];

/// Engine base. sRGB ≈ (108, 108, 114).
pub const BOOSTER_DARK: [f32; 4] = [0.15, 0.15, 0.17, 1.0];

/// Direction towards the sun (ENU): south-east, high. Not unit length
/// (norm ≈ 1.005): `SceneRenderer` normalises it before the uniform.
pub const LIGHT_DIR: [f32; 3] = [0.4, -0.6, 0.7];

/// Ambient light share: the shader computes
/// `colour · (AMBIENT + (1 − AMBIENT)·max(n·l, 0))`.
pub const AMBIENT: f32 = 0.35;

/// Engine plume (unlit). sRGB ≈ (255, 179, 63).
pub const PLUME: [f32; 4] = [1.0, 0.45, 0.05, 1.0];

/// True trajectory. sRGB ≈ (255, 239, 89).
pub const TRUE_TRAJ: [f32; 4] = [1.0, 0.85, 0.10, 1.0];

/// Estimated trajectory and estimate marker. sRGB ≈ (243, 89, 243).
pub const EST_TRAJ: [f32; 4] = [0.90, 0.10, 0.90, 1.0];

/// Velocity arrow. sRGB ≈ (89, 243, 255).
pub const VELOCITY: [f32; 4] = [0.10, 0.90, 1.0, 1.0];

/// Thrust arrow. sRGB ≈ (255, 108, 89).
pub const THRUST: [f32; 4] = [1.0, 0.15, 0.10, 1.0];

/// Ground grid around the pad. sRGB ≈ (124, 135, 124).
pub const GRID: [f32; 4] = [0.20, 0.24, 0.20, 1.0];

/// Marker of the booster position in far views. sRGB ≈ (108, 255, 108).
pub const BOOSTER_MARKER: [f32; 4] = [0.15, 1.0, 0.15, 1.0];

/// Leg, load below 50 % of the failure load (as `BOOSTER_DARK`).
pub const LEG_OK: [f32; 4] = BOOSTER_DARK;

/// Leg at 50 % of the failure load or more. sRGB ≈ (243, 160, 30).
pub const LEG_WARN: [f32; 4] = [0.90, 0.35, 0.01, 1.0];

/// Leg at 90 % of the failure load or more. sRGB ≈ (243, 30, 30).
pub const LEG_OVER: [f32; 4] = [0.90, 0.01, 0.01, 1.0];

/// Grid fin (dark titanium grey). sRGB ≈ (124, 124, 130).
pub const FIN: [f32; 4] = [0.20, 0.20, 0.22, 1.0];

/// RCS puff (unlit, pale blue-white). sRGB ≈ (231, 239, 255).
pub const RCS_PUFF: [f32; 4] = [0.80, 0.86, 1.0, 1.0];

/// Trail colour per FSW mode code 0-10 (`ui::mode_name`), linear RGB.
/// `LandingBurn` (2) keeps the M1 true-trajectory yellow (`TRUE_TRAJ`).
pub const PHASE_COLORS: [[f32; 3]; 11] = [
    [0.45, 0.45, 0.45], // 0 Coast: grey
    [1.0, 0.40, 0.0],   // 1 Ignition: orange
    [1.0, 0.85, 0.10],  // 2 LandingBurn: yellow
    [0.05, 0.75, 0.05], // 3 Touchdown: green
    [0.90, 0.01, 0.01], // 4 Abort: red
    [1.0, 1.0, 1.0],    // 5 Separation: white
    [0.45, 0.05, 0.90], // 6 Flip: violet
    [0.02, 0.25, 1.0],  // 7 Boostback: blue
    [0.05, 0.70, 0.70], // 8 BallisticCoast: teal
    [1.0, 0.10, 0.45],  // 9 EntryBurn: pink
    [0.55, 0.85, 0.15], // 10 AeroDescent: lime
];

/// Trail colour of an unknown mode code.
pub const PHASE_UNKNOWN: [f32; 3] = [0.15, 0.15, 0.15];

/// Failed leg. sRGB ≈ (255, 0, 160).
pub const LEG_FAILED: [f32; 4] = [1.0, 0.0, 0.35, 1.0];
