//! CPU twin: aero loads from the Mach x AoA table with the per-env `ca`/`cn`
//! scaling and the gear aero increment (Piano 4 S5).

use nalgebra::Vector3;
use sim_core::sim::{AeroLoads, aero_loads};
use sim_models::vehicle::{Aero, AeroCoeffs, GearAero, TableAero};

/// Inputs of [`aero_loads_scaled`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeroInput {
    /// Air-relative velocity, body axes [m/s].
    pub v_rel_b: Vector3<f64>,
    /// Air density [kg/m³].
    pub density: f64,
    /// Speed of sound [m/s].
    pub speed_of_sound: f64,
    /// CG position from the nozzle exit [m].
    pub cg_x: f64,
    /// Per-env multiplier of the table `ca`.
    pub ca_scale: f64,
    /// Per-env multiplier of the table `cn`.
    pub cn_scale: f64,
}

/// The table with its `ca` and `cn` multiplied by the per-env scales.
struct ScaledAero<'a> {
    table: &'a TableAero,
    ca_scale: f64,
    cn_scale: f64,
}

impl Aero for ScaledAero<'_> {
    fn coeffs(&self, mach: f64, aoa_rad: f64) -> AeroCoeffs {
        let c = self.table.coeffs(mach, aoa_rad);
        AeroCoeffs {
            ca: self.ca_scale * c.ca,
            cn: self.cn_scale * c.cn,
            xcp: c.xcp,
        }
    }
}

/// Aero loads of `sim_core::sim::aero_loads` with the table coefficients
/// scaled per env, then the gear increment `gear` applied:
/// `ca = ca_scale·ca_table + p·A/S·cos(aoa)`, `cn = cn_scale·cn_table`,
/// `xcp = xcp_table + p·xcp_shift`.
///
/// Zero loads when `density <= 0`, as `Simulation` does in vacuum. Pass
/// `landing_gear.aero(gear_pos)`, or `GearAero::NONE` for no gear.
pub fn aero_loads_scaled(
    aero: &TableAero,
    ref_area: f64,
    gear: &GearAero,
    inp: &AeroInput,
) -> AeroLoads {
    if inp.density <= 0.0 {
        return AeroLoads {
            force_b: Vector3::zeros(),
            torque_b: Vector3::zeros(),
            mach: 0.0,
            aoa: 0.0,
        };
    }
    let scaled = ScaledAero {
        table: aero,
        ca_scale: inp.ca_scale,
        cn_scale: inp.cn_scale,
    };
    aero_loads(
        &scaled,
        gear,
        &inp.v_rel_b,
        inp.density,
        inp.speed_of_sound,
        ref_area,
        inp.cg_x,
    )
}
