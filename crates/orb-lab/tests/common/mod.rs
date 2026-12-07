#![allow(dead_code)]
//! Shared helpers of the orb-lab integration tests (Task 8).

use orb_lab::config::TaskConfig;
use orb_lab::events::Fault;
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::{Backend, BatchError};

/// Propellant of every fixed task, kg.
pub const FIXED_PROP_KG: f64 = 4500.0;

/// Narrows `t` to one initial condition: zero-width ranges, no offset, aim
/// error, tilt, jitter or rotation, no randomization (noise scale 1), no
/// faults and no curriculum.
fn fix(t: &mut TaskConfig, alt_m: f64, descent: f64, gear_pos: f64, episode_s: f64) {
    let e = &mut t.events.envelope;
    e.alt_m = [alt_m; 2];
    e.descent_mps = [descent; 2];
    e.horiz_speed_max_mps = 0.0;
    e.offset_radius_m = 0.0;
    e.iip_error_radius_m = 0.0;
    e.tilt_max_deg = 0.0;
    e.tilt_jitter_deg = 0.0;
    e.omega_max_deg_s = 0.0;
    e.prop_kg = [FIXED_PROP_KG; 2];
    e.gear_pos = gear_pos;
    t.events.randomization = Default::default();
    t.events.faults.fraction = 0.0;
    t.curriculum.enabled = false;
    t.terminations.episode_s = episode_s;
}

/// `Landing-v0` with a zero-width envelope at `alt_m`, sinking at `descent`.
pub fn fixed_task(alt_m: f64, descent: f64, gear_pos: f64, episode_s: f64) -> TaskConfig {
    let mut t = TaskConfig::builtin("Landing-v0").expect("Landing-v0");
    fix(&mut t, alt_m, descent, gear_pos, episode_s);
    t.validate().expect("fixed task");
    t
}

/// `Landing-Hard-v0` narrowed as `fixed_task`, with noise scale 1 and every
/// episode given `fault` (`Fault::None`: no fault).
pub fn fixed_hard_task(
    alt_m: f64,
    descent: f64,
    gear_pos: f64,
    episode_s: f64,
    fault: Fault,
) -> TaskConfig {
    let mut t = TaskConfig::builtin("Landing-Hard-v0").expect("Landing-Hard-v0");
    fix(&mut t, alt_m, descent, gear_pos, episode_s);
    t.events.randomization.noise_scale = [1.0, 1.0];
    let f = &mut t.events.faults;
    f.thrust_loss_weight = 0.0;
    f.sensor_noise_weight = 0.0;
    f.gear_lock_weight = 0.0;
    match fault {
        Fault::None => f.fraction = 0.0,
        Fault::ThrustLoss => f.thrust_loss_weight = 1.0,
        Fault::SensorNoise => f.sensor_noise_weight = 1.0,
        Fault::GearLock => f.gear_lock_weight = 1.0,
    }
    if fault != Fault::None {
        f.fraction = 1.0;
    }
    t.validate().expect("fixed hard task");
    t
}

/// The altitude that puts the feet 0.3 m above the ground with the gear
/// down and `FIXED_PROP_KG` of propellant: `cg_x + foot_below_nozzle + 0.3`.
pub fn stand_alt(task: &TaskConfig) -> f64 {
    let b = task.batch_config().expect("batch config");
    mass_props(&b.vehicle, &b.nominal, FIXED_PROP_KG).cg_x
        + b.vehicle.landing_gear.foot_below_nozzle_m
        + 0.3
}

/// `true` when a usable GPU adapter exists. Otherwise prints
/// `SKIP: no GPU adapter (<reason>)`, or panics with `ORB_REQUIRE_GPU=1`.
pub fn gpu_available() -> bool {
    match GpuContext::new() {
        Ok(_) => true,
        Err(e) => {
            let reason = match &e {
                BatchError::NoAdapter(s) => s.clone(),
                other => other.to_string(),
            };
            if std::env::var("ORB_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("ORB_REQUIRE_GPU=1 but no usable GPU adapter: {reason}");
            }
            println!("SKIP: no GPU adapter ({reason})");
            false
        }
    }
}

/// `[Cpu]`, plus `Gpu` when an adapter exists (5a skip rules).
pub fn backends() -> Vec<Backend> {
    let mut b = vec![Backend::Cpu];
    if gpu_available() {
        b.push(Backend::Gpu);
    }
    b
}

/// `a` repeated for `n` envs.
pub fn tile(a: [f32; 4], n: usize) -> Vec<f32> {
    (0..n).flat_map(|_| a).collect()
}

pub fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}
