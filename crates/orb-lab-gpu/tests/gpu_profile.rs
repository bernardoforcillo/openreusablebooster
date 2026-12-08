//! GPU pass timing (Piano 5b-perf Task 2): timestamp queries around the
//! step and observation passes, off by default, never changing a result.

mod common;

use common::open_loop_action;
use orb_lab_gpu::backend::BatchBackend;
use orb_lab_gpu::gpu::backend::GpuBackend;
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::layout::ACT_DIM;
use orb_lab_gpu::{Backend, BatchSim, PassTime};

const N: u32 = 1024;

fn backend(ctx: GpuContext) -> GpuBackend {
    GpuBackend::with_context(ctx, &common::booster(), N).expect("gpu backend")
}

fn actions() -> Vec<f32> {
    (0..N).flat_map(|_| open_loop_action(1.5)).collect()
}

/// `steps` policy steps of 20 ticks with the open-loop action.
fn run(b: &mut dyn BatchBackend, steps: u32) {
    let a = actions();
    assert_eq!(a.len(), (N * ACT_DIM) as usize);
    for _ in 0..steps {
        b.set_actions(&a).expect("set_actions");
        b.step(20).expect("step");
    }
    b.sync().expect("sync");
}

fn find<'a>(times: &'a [PassTime], label: &str) -> &'a PassTime {
    times
        .iter()
        .find(|t| t.label == label)
        .unwrap_or_else(|| panic!("no pass {label:?} in {times:?}"))
}

#[test]
fn pass_timing_reports_step_and_obs() {
    let Some(ctx) = common::gpu() else { return };
    let mut b = backend(ctx);
    if !b.enable_pass_timing().expect("enable_pass_timing") {
        println!("SKIP: no TIMESTAMP_QUERY");
        return;
    }
    run(&mut b, 3);
    let times = b.pass_times();
    println!("pass times after 3 steps: {times:?}");
    // With split scheduling (Task 3) a classify pass runs before each step
    // chunk.
    let order: &[&str] = if b.split_active() {
        &["classify", "step", "obs"]
    } else {
        &["step", "obs"]
    };
    for &label in order {
        let t = find(&times, label);
        assert_eq!(t.count, 3, "{t:?}");
        assert!(t.total_ms > 0.0 && t.total_ms.is_finite(), "{t:?}");
    }
    let seen: Vec<&str> = times.iter().map(|t| t.label).collect();
    assert_eq!(seen, order, "first-seen order: {times:?}");
    b.clear_pass_times();
    assert!(b.pass_times().is_empty());
    run(&mut b, 1);
    assert_eq!(find(&b.pass_times(), "step").count, 1);
}

#[test]
fn pass_times_empty_when_disabled() {
    let Some(ctx) = common::gpu() else { return };
    let mut b = backend(ctx);
    run(&mut b, 3);
    assert!(b.pass_times().is_empty(), "{:?}", b.pass_times());
}

#[test]
fn timing_does_not_change_results() {
    let Some(ctx) = common::gpu() else { return };
    let ctx2 = common::gpu().expect("second context");
    let mut plain = backend(ctx);
    let mut timed = backend(ctx2);
    let on = timed.enable_pass_timing().expect("enable_pass_timing");
    println!("timing available: {on}");
    run(&mut plain, 10);
    run(&mut timed, 10);
    let (a, b) = (
        plain.read_state().expect("state"),
        timed.read_state().expect("state"),
    );
    assert_eq!(format!("{a:?}"), format!("{b:?}"), "state bits differ");
    assert_eq!(
        common::f2u(&plain.read_obs().expect("obs")),
        common::f2u(&timed.read_obs().expect("obs"))
    );
}

#[test]
fn cpu_backend_has_no_pass_timing() {
    let mut sim = BatchSim::new(&common::booster(), 8, Backend::Cpu).expect("cpu sim");
    assert!(!sim.enable_pass_timing().expect("enable_pass_timing"));
    let a: Vec<f32> = (0..8).flat_map(|_| open_loop_action(1.5)).collect();
    sim.set_actions(&a).expect("set_actions");
    sim.step(20).expect("step");
    assert!(sim.pass_times().is_empty());
    sim.clear_pass_times();
    assert!(sim.pass_times().is_empty());
}
