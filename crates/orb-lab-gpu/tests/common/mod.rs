#![allow(dead_code)]
//! Shared helpers of the orb-lab-gpu integration tests (Task 3; later tasks
//! only read this file).

use msgs::{CommandFrame, FlightComputer, FswStatus, GearCommand, SensorFrame, TimeNs};
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::{BatchConfig, BatchError};
use sim_core::Scenario;
use std::path::Path;

/// Path of a file relative to the workspace root.
fn root(p: &str) -> String {
    format!("{}/../../{p}", env!("CARGO_MANIFEST_DIR"))
}

/// The GPU context, or `None` (after printing `SKIP: no GPU adapter (..)`)
/// when no usable adapter exists. With `ORB_REQUIRE_GPU=1` a missing adapter
/// panics instead.
pub fn gpu() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => {
            println!(
                "GPU adapter: {} ({:?}, {:?})",
                ctx.adapter_info.name, ctx.adapter_info.backend, ctx.adapter_info.device_type
            );
            Some(ctx)
        }
        Err(e) => {
            let reason = match &e {
                BatchError::NoAdapter(s) => s.clone(),
                other => other.to_string(),
            };
            if std::env::var("ORB_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("ORB_REQUIRE_GPU=1 but no usable GPU adapter: {reason}");
            }
            println!("SKIP: no GPU adapter ({reason})");
            None
        }
    }
}

/// The default booster batch config.
pub fn booster() -> BatchConfig {
    BatchConfig::booster_default().expect("booster config")
}

pub fn f2u(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

pub fn u2f(x: &[u32]) -> Vec<f32> {
    x.iter().map(|&v| f32::from_bits(v)).collect()
}

/// `|got - want| / max(|want|, floor)`.
pub fn max_rel(got: f64, want: f64, floor: f64) -> f64 {
    (got - want).abs() / want.abs().max(floor)
}

const SAFE: [f32; 5] = [0.0; 5];

fn wobble(t: f64) -> (f32, f32) {
    let w = std::f64::consts::TAU * 0.5 * t;
    (
        (2f64.to_radians() * w.sin()) as f32,
        (1f64.to_radians() * w.cos()) as f32,
    )
}

/// SAFE for `t < 1`, then a 0.8 throttle burn with a gimbal wobble.
pub fn open_loop_action(t: f64) -> [f32; 5] {
    if t < 1.0 {
        return SAFE;
    }
    let (p, y) = wobble(t);
    [1.0, 0.8, p, y, 0.0]
}

/// SAFE for `t < 1`, a 0.7 throttle burn with a gimbal wobble until `t = 6`,
/// then SAFE (the gear stays stowed, so the vehicle falls to a first contact).
pub fn xval_action(t: f64) -> [f32; 5] {
    if !(1.0..6.0).contains(&t) {
        return SAFE;
    }
    let (p, y) = wobble(t);
    [1.0, 0.7, p, y, 0.0]
}

/// Engine off, gear deployed.
pub fn gear_down_action(_t: f64) -> [f32; 5] {
    [0.0, 0.0, 0.0, 0.0, 1.0]
}

/// A flight computer that replays an action schedule as commands.
pub struct ReplayFsw(pub fn(f64) -> [f32; 5]);

impl FlightComputer for ReplayFsw {
    fn step(&mut self, t: TimeNs, _sensors: &SensorFrame) -> CommandFrame {
        let a = (self.0)(t.0 as f64 * 1e-9);
        CommandFrame {
            engine_on: a[0] > 0.5,
            throttle: f64::from(a[1]),
            gimbal_pitch_rad: f64::from(a[2]),
            gimbal_yaw_rad: f64::from(a[3]),
            gear: if a[4] > 0.5 {
                GearCommand::Deploy
            } else {
                GearCommand::Stow
            },
            ..CommandFrame::SAFE
        }
    }

    fn status(&self) -> FswStatus {
        FswStatus::default()
    }
}

/// `scenarios/landing_6km.toml` cut to 10 s, without wind.
pub fn scenario_10s() -> Scenario {
    let mut s = Scenario::load(Path::new(&root("scenarios/landing_6km.toml"))).expect("scenario");
    s.duration_s = 10.0;
    s.env.wind_enu_mps = [0.0; 3];
    s
}
