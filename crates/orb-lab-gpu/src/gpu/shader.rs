//! WGSL assembly: the layout prelude, the table constants, the physical
//! constants and every model file, in one module.

use super::context::GpuContext;
use crate::error::BatchError;
use crate::layout;
use crate::tables::TableLayout;
use std::borrow::Cow;

/// Physical constants shared by every kernel (f32).
const PHYSICAL_CONSTS: &str = "\
const RE: f32 = 6378137.0;
const MU: f32 = 3.986004418e14;
const J2: f32 = 1.08262668e-3;
const G0: f32 = 9.80665;
const R_AIR: f32 = 287.05287;
const GAMMA: f32 = 1.4;
const ATMO_H_MAX: f32 = 84852.0;
const MIN_AIRSPEED: f32 = 1.0e-3;
";

/// The model files, in assembly order.
const FILES: [(&str, &str); 9] = [
    ("common", include_str!("../wgsl/common.wgsl")),
    ("philox", include_str!("../wgsl/philox.wgsl")),
    ("env", include_str!("../wgsl/env.wgsl")),
    ("aero", include_str!("../wgsl/aero.wgsl")),
    ("actuators", include_str!("../wgsl/actuators.wgsl")),
    ("contact", include_str!("../wgsl/contact.wgsl")),
    ("dynamics", include_str!("../wgsl/dynamics.wgsl")),
    ("reset", include_str!("../wgsl/reset.wgsl")),
    ("obs", include_str!("../wgsl/obs.wgsl")),
];

/// The complete WGSL source for the table layout `t`.
pub fn module_source(t: &TableLayout) -> String {
    let mut s = layout::wgsl_prelude();
    s.push_str(&t.wgsl_consts());
    s.push_str(PHYSICAL_CONSTS);
    for (name, src) in FILES {
        s.push_str(&format!("\n// ---- {name}.wgsl ----\n"));
        s.push_str(src);
    }
    s
}

/// Compiles the module; a WGSL validation error becomes `Device(..)`.
pub fn create_module(ctx: &GpuContext, t: &TableLayout) -> Result<wgpu::ShaderModule, BatchError> {
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("orb-lab-gpu"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(module_source(t))),
        });
    if let Some(e) = pollster::block_on(scope.pop()) {
        return Err(BatchError::Device(format!("shader module: {e}")));
    }
    Ok(module)
}
