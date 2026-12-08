//! WGSL assembly: the layout prelude, the table constants, the physical
//! constants, the episode-monitor constants and every model file, in one
//! module.

use super::context::GpuContext;
use crate::error::BatchError;
use crate::layout;
use crate::tables::TableLayout;
use sim_core::EndReason;
use sim_core::contact::{
    SETTLE_HOLD_S, SETTLE_RATE_DEG_S, SETTLE_SPEED_MPS, SETTLE_TIMEOUT_S, TIP_OVER_DEG,
};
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

/// The episode-monitor constants of `monitor.wgsl`, from `sim_core`: the
/// settle thresholds and times (f32) and the end-reason codes.
pub fn monitor_consts() -> String {
    let f = |name: &str, v: f64| format!("const {name}: f32 = {:?};\n", v as f32);
    let u = |name: &str, r: EndReason| format!("const {name}: u32 = {}u;\n", r.code());
    [
        f("SETTLE_SPEED_MPS", SETTLE_SPEED_MPS),
        f("SETTLE_RATE_RAD_S", SETTLE_RATE_DEG_S.to_radians()),
        f("SETTLE_HOLD_S", SETTLE_HOLD_S),
        f("SETTLE_TIMEOUT_S", SETTLE_TIMEOUT_S),
        f("TIP_OVER_RAD", TIP_OVER_DEG.to_radians()),
        u("END_SETTLED", EndReason::Settled),
        u("END_TIPPED_OVER", EndReason::TippedOver),
        u("END_LEG_FAILURE", EndReason::LegFailure),
        u("END_STRUCTURAL_IMPACT", EndReason::StructuralImpact),
        u("END_SETTLE_TIMEOUT", EndReason::SettleTimeout),
    ]
    .concat()
}

/// The model files, in assembly order.
const FILES: [(&str, &str); 11] = [
    ("common", include_str!("../wgsl/common.wgsl")),
    ("philox", include_str!("../wgsl/philox.wgsl")),
    ("env", include_str!("../wgsl/env.wgsl")),
    ("aero", include_str!("../wgsl/aero.wgsl")),
    ("actuators", include_str!("../wgsl/actuators.wgsl")),
    ("contact", include_str!("../wgsl/contact.wgsl")),
    ("monitor", include_str!("../wgsl/monitor.wgsl")),
    ("dynamics", include_str!("../wgsl/dynamics.wgsl")),
    ("sched", include_str!("../wgsl/sched.wgsl")),
    ("reset", include_str!("../wgsl/reset.wgsl")),
    ("obs", include_str!("../wgsl/obs.wgsl")),
];

/// The compute entry points `GpuBackend` builds a pipeline for. The indexed
/// pair runs over the `SimUniforms.n_rows` compact rows of an indexed reset.
/// The step uses `step_kernel`, or `step_sched_kernel` after
/// `classify_kernel` while split scheduling is active (one or the other is
/// built).
pub const ENTRY_POINTS: [&str; 10] = [
    "step_kernel",
    "step_sched_kernel",
    "classify_kernel",
    "reset_explicit_kernel",
    "reset_sample_kernel",
    "write_params_kernel",
    "obs_kernel",
    "obs_masked_kernel",
    "reset_indexed_kernel",
    "obs_indexed_kernel",
];

/// The complete WGSL source for the table layout `t`.
pub fn module_source(t: &TableLayout) -> String {
    let mut s = layout::wgsl_prelude();
    s.push_str(&t.wgsl_consts());
    s.push_str(PHYSICAL_CONSTS);
    s.push_str(&monitor_consts());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_consts_are_wgsl_floats() {
        let s = monitor_consts();
        assert!(s.contains("const SETTLE_SPEED_MPS: f32 = 0.05;"), "{s}");
        assert!(s.contains("const SETTLE_HOLD_S: f32 = 1.0;"), "{s}");
        assert!(s.contains("const SETTLE_TIMEOUT_S: f32 = 15.0;"), "{s}");
        assert!(s.contains("const END_SETTLED: u32 = 2u;"), "{s}");
        assert!(s.contains("const END_SETTLE_TIMEOUT: u32 = 6u;"), "{s}");
        assert_eq!(s.lines().count(), 10);
    }

    #[test]
    fn every_entry_point_is_a_compute_fn() {
        let cfg = crate::BatchConfig::booster_default().expect("booster");
        let (_, t) = crate::tables::pack_tables(&cfg).expect("tables");
        let src = module_source(&t);
        let compute: Vec<&str> = src
            .split("@compute @workgroup_size(64)")
            .skip(1)
            .filter_map(|rest| rest.trim_start().strip_prefix("fn "))
            .filter_map(|rest| rest.split('(').next())
            .collect();
        for name in ENTRY_POINTS {
            assert_eq!(
                compute.iter().filter(|&&c| c == name).count(),
                1,
                "{name}: {compute:?}"
            );
        }
    }
}
