//! GPU batch backend (Tasks 10 and 11): structure-of-arrays storage buffers,
//! the step kernel, the masked sampled and explicit resets, the indexed
//! reset, parameter writes, the observation kernel, state readback and the
//! output readback of every env or of selected rows.
//!
//! Every state buffer is field-major (`buf[field * N + env]`); the
//! observation and signal rows are row-major (`obs[env * OUT_DIM + k]`, the
//! observation in `0..OBS_DIM`, the signals after it). One `step(n)` is
//! split into dispatches of at most `MAX_SUBSTEPS_PER_DISPATCH` ticks, all in
//! one submit (Decision 2). `step`, `reset`, `reset_explicit` and
//! `reset_indexed` end with the observation kernel in the same submit.

use super::context::GpuContext;
use super::shader::create_module;
use crate::backend::{BatchBackend, check_indexed_ids, check_row_ids};
use crate::config::{BatchConfig, EnvInit, EnvParams, InitialCondition};
use crate::cpu::actuators::{delay_ticks, ignition_ticks, loss_onset_tick};
use crate::error::BatchError;
use crate::frame::PadFrame;
use crate::layout::{
    ACT_DIM, MAX_ENVS, MAX_SUBSTEPS_PER_DISPATCH, OBS_DIM, OUT_DIM, PF_CA_SCALE, PF_CN_SCALE,
    PF_COUNT, PF_DRY_CG_X, PF_DRY_MASS, PF_GIMBAL_TAU, PF_INERTIA_SCALE, PF_ISP_VAC,
    PF_LOSS_FACTOR, PF_LOSS_ONSET, PF_SIGMA_ACCEL, PF_SIGMA_ALT, PF_SIGMA_ATT, PF_SIGMA_GYRO,
    PF_SIGMA_POS, PF_SIGMA_VEL, PF_THROTTLE_TAU, PF_THRUST_VAC, PF_WIND, RIN_DELAY_TICKS,
    RIN_ENV_ID, RIN_F_COUNT, RIN_GEAR_DEPLOY, RIN_GEAR_LOCK_FAILS, RIN_GEAR_POS, RIN_IGN_TICKS,
    RIN_KEY0, RIN_KEY1, RIN_LOSS_ONSET_TICK, RIN_MASK, RIN_OMEGA, RIN_PARAMS, RIN_POS, RIN_PROP,
    RIN_Q, RIN_U_COUNT, RIN_VEL, SF_COUNT, SF_GEAR_POS, SF_GIMBAL, SF_LEG_LOAD, SF_MDOT_LAST,
    SF_OMEGA, SF_POS, SF_POS_LO, SF_PROP, SF_PROP_LO, SF_Q, SF_SPEC_FORCE, SF_TD, SF_THR_LEVEL,
    SF_THR_LEVEL_LO, SF_VEL, SF_VEL_LO, SIG_DIM, SU_CONTACT_COUNT, SU_COUNT, SU_END_REASON,
    SU_END_TICK, SU_EPISODE, SU_FIRST_CONTACT, SU_FLAGS, SU_GEAR_LOCK_FAILS, SU_INVALID,
    SU_LOSS_ONSET_TICK, SU_STILL_SINCE, SU_TICK, WORKGROUP_SIZE,
};
use crate::rng::key_from_seed;
use crate::state::{BatchState, EnvState};
use crate::tables::pack_tables;
use sim_models::vehicle::GearActuator;
use wgpu::util::DeviceExt;

/// `SimUniforms` of `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimUniforms {
    n_envs: u32,
    n_substeps: u32,
    new_actions: u32,
    freeze_on_end: u32,
    dt: f32,
    hz: f32,
    /// Compact rows of an indexed reset (0 otherwise).
    n_rows: u32,
    pad2: f32,
}

/// `ResetSampler` of `reset.wgsl` (binding 12): the constants of the
/// sampled reset, f64 values rounded to f32 once.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResetSampler {
    /// alt min, alt span, descent min, descent span.
    a: [f32; 4],
    /// offset radius, tilt max [rad], omega max [rad/s], horizontal speed max.
    b: [f32; 4],
    /// prop min, prop span, gear position (actuator-snapped), cmd delay max.
    c: [f32; 4],
    /// dry mass, thrust, isp and aero fractions.
    d: [f32; 4],
    /// wind max, throttle tau fraction, unused, unused.
    e: [f32; 4],
    /// Untilted attitude `(w, x, y, z)`.
    q0: [f32; 4],
    /// Nominal `PF_*` rows.
    nominal: [[f32; 4]; 5],
}

const _: () = assert!(PF_COUNT == 20, "ResetSampler.nominal holds 20 rows");

impl ResetSampler {
    /// The sampler of `cfg` (Task 9 table): envelope, randomization,
    /// nominal params and the untilted attitude of `pad`.
    fn new(cfg: &BatchConfig, pad: &PadFrame) -> ResetSampler {
        let e = &cfg.envelope;
        let r = &cfg.randomization;
        let g = &cfg.vehicle.landing_gear;
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        let span = |x: [f64; 2]| x[1] - x[0];
        let gear_pos = GearActuator::new(g.deploy_s, g.stow_s, e.gear_pos)
            .state()
            .pos;
        let q0 = pad
            .initial_state(&InitialCondition {
                alt_m: 0.0,
                offset_en_m: [0.0, 0.0],
                vel_enu_mps: [0.0; 3],
                tilt_deg: 0.0,
                tilt_azimuth_deg: 0.0,
                omega_b: [0.0; 3],
                prop_mass_kg: 0.0,
                gear_pos: 0.0,
            })
            .q_eb
            .into_inner();
        let mut nominal = [[0.0f32; 4]; 5];
        for (row, v) in param_rows(&cfg.nominal) {
            nominal[row as usize / 4][row as usize % 4] = v as f32;
        }
        ResetSampler {
            a: f([
                e.alt_m[0],
                span(e.alt_m),
                e.descent_mps[0],
                span(e.descent_mps),
            ]),
            b: f([
                e.offset_radius_m,
                e.tilt_max_deg.to_radians(),
                e.omega_max_deg_s.to_radians(),
                e.horiz_speed_max_mps,
            ]),
            c: f([e.prop_kg[0], span(e.prop_kg), gear_pos, r.cmd_delay_max_s]),
            d: f([r.dry_mass_frac, r.thrust_frac, r.isp_frac, r.aero_frac]),
            e: f([r.wind_max_mps, r.throttle_tau_frac, 0.0, 0.0]),
            q0: f([q0.w, q0.i, q0.j, q0.k]),
            nominal,
        }
    }
}

/// Uniform slots of one `step`, bound with a dynamic offset: the first
/// chunk, the full middle chunks and the last chunk.
const UNIFORM_SLOTS: u64 = 3;

/// The widest per-env field count of any buffer.
const MAX_FIELDS: u32 = {
    let mut m = SF_COUNT;
    let all = [SU_COUNT, PF_COUNT, OUT_DIM, RIN_U_COUNT, RIN_F_COUNT];
    let mut i = 0;
    while i < all.len() {
        if all[i] > m {
            m = all[i];
        }
        i += 1;
    }
    m
};

/// The largest batch the device's buffer limits allow:
/// `min(MAX_ENVS, min(max_storage_buffer_binding_size, max_buffer_size) /
/// (4·MAX_FIELDS))`, also bounded by one dimension of workgroups.
pub fn device_max_envs(ctx: &GpuContext) -> u32 {
    let l = ctx.device.limits();
    let by_size =
        l.max_storage_buffer_binding_size.min(l.max_buffer_size) / (4 * u64::from(MAX_FIELDS));
    let by_groups = u64::from(l.max_compute_workgroups_per_dimension) * u64::from(WORKGROUP_SIZE);
    let n = by_size.min(by_groups).min(u64::from(MAX_ENVS));
    u32::try_from(n).unwrap_or(MAX_ENVS)
}

/// `Ok` when `n_envs` is in `1..=device_max_envs(ctx)`, else
/// `EnvCount { n, max }`. Creates no GPU object.
pub fn validate_env_count(ctx: &GpuContext, n_envs: u32) -> Result<(), BatchError> {
    let max = device_max_envs(ctx);
    if (1..=max).contains(&n_envs) {
        Ok(())
    } else {
        Err(BatchError::EnvCount { n: n_envs, max })
    }
}

/// The `PF_*` row values of `p`.
fn param_rows(p: &EnvParams) -> [(u32, f64); PF_COUNT as usize] {
    let n = &p.noise;
    [
        (PF_DRY_MASS, p.dry_mass_kg),
        (PF_DRY_CG_X, p.dry_cg_x_m),
        (PF_INERTIA_SCALE, p.inertia_scale),
        (PF_THRUST_VAC, p.thrust_vac_n),
        (PF_ISP_VAC, p.isp_vac_s),
        (PF_CA_SCALE, p.ca_scale),
        (PF_CN_SCALE, p.cn_scale),
        (PF_WIND, p.wind_enu_mps[0]),
        (PF_WIND + 1, p.wind_enu_mps[1]),
        (PF_WIND + 2, p.wind_enu_mps[2]),
        (PF_THROTTLE_TAU, p.throttle_tau_s),
        (PF_GIMBAL_TAU, p.gimbal_tau_s),
        (PF_LOSS_FACTOR, p.thrust_loss_factor),
        (PF_LOSS_ONSET, p.thrust_loss_onset_s),
        (PF_SIGMA_POS, n.pos_m),
        (PF_SIGMA_VEL, n.vel_mps),
        (PF_SIGMA_ATT, n.att_rad),
        (PF_SIGMA_GYRO, n.gyro_rps),
        (PF_SIGMA_ACCEL, n.accel_mps2),
        (PF_SIGMA_ALT, n.alt_m),
    ]
}

/// Host-side staging of the reset inputs, field-major.
struct ResetInput {
    n: usize,
    u: Vec<u32>,
    f: Vec<f32>,
}

impl ResetInput {
    fn new(n: usize) -> ResetInput {
        ResetInput {
            n,
            u: vec![0; RIN_U_COUNT as usize * n],
            f: vec![0.0; RIN_F_COUNT as usize * n],
        }
    }

    fn put_u(&mut self, field: u32, env: usize, v: u32) {
        self.u[field as usize * self.n + env] = v;
    }

    fn put_f(&mut self, field: u32, env: usize, v: f64) {
        self.f[field as usize * self.n + env] = v as f32;
    }

    fn put_params(&mut self, env: usize, p: &EnvParams, hz: u32) {
        for (row, v) in param_rows(p) {
            self.put_f(RIN_PARAMS + row, env, v);
        }
        self.put_u(RIN_IGN_TICKS, env, ignition_ticks(p.ignition_delay_s, hz));
        self.put_u(RIN_DELAY_TICKS, env, delay_ticks(p.cmd_delay_s, hz));
        self.put_u(
            RIN_LOSS_ONSET_TICK,
            env,
            loss_onset_tick(p.thrust_loss_onset_s, hz),
        );
        self.put_u(RIN_GEAR_LOCK_FAILS, env, u32::from(p.gear_lock_fails));
    }

    /// Row `row` of an explicit reset to `init` (validated first): the
    /// initial state from `pad`, the gear position snapped by the gear
    /// actuator of `cfg`, the params, the mask bit, the key and the gear bit.
    fn put_init(
        &mut self,
        row: usize,
        init: &EnvInit,
        pad: &PadFrame,
        cfg: &BatchConfig,
    ) -> Result<(), BatchError> {
        init.ic.validate()?;
        init.params.validate()?;
        let g = &cfg.vehicle.landing_gear;
        let k = pad.initial_state(&init.ic);
        let gear_pos = GearActuator::new(g.deploy_s, g.stow_s, init.ic.gear_pos)
            .state()
            .pos;
        let q = k.q_eb.into_inner();
        for c in 0..3 {
            self.put_f(RIN_POS + c, row, k.pos[c as usize]);
            self.put_f(RIN_VEL + c, row, k.vel[c as usize]);
            self.put_f(RIN_OMEGA + c, row, k.omega_b[c as usize]);
        }
        for (c, v) in [q.w, q.i, q.j, q.k].into_iter().enumerate() {
            self.put_f(RIN_Q + c as u32, row, v);
        }
        self.put_f(RIN_PROP, row, k.prop_mass);
        self.put_f(RIN_GEAR_POS, row, gear_pos);
        self.put_params(row, &init.params, cfg.physics_hz);
        let key = key_from_seed(init.seed);
        self.put_u(RIN_MASK, row, 1);
        self.put_u(RIN_KEY0, row, key[0]);
        self.put_u(RIN_KEY1, row, key[1]);
        self.put_u(RIN_GEAR_DEPLOY, row, u32::from(gear_pos >= 0.5));
        Ok(())
    }
}

/// Copies one output row (`OUT_DIM` little-endian f32 words) into its
/// observation and signal slices.
fn split_row(row: &[[u8; 4]], obs: &mut [f32], sig: &mut [f32]) {
    let (od, value) = (OBS_DIM as usize, |c: &[u8; 4]| f32::from_le_bytes(*c));
    for (x, c) in obs.iter_mut().zip(&row[..od]) {
        *x = value(c);
    }
    for (x, c) in sig.iter_mut().zip(&row[od..]) {
        *x = value(c);
    }
}

fn check_len(what: &'static str, expected: usize, got: usize) -> Result<(), BatchError> {
    if expected == got {
        Ok(())
    } else {
        Err(BatchError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// `(binding, is_storage)` of the step bind group layout (`step_bgl`) of
/// `step_kernel`, `step_sched_kernel` and `classify_kernel`: the uniform,
/// `sf`, `su`, `pf`, `act`, `tab`, `obs` and `sched` (Piano 5b-perf
/// Decision 3). Seven storage buffers, within the 8-buffer adapter floor; the
/// reset inputs 7/8 and the sampler 12 are not bound. Without an active split
/// the layout leaves out 13.
pub fn step_layout_bindings() -> &'static [(u32, bool)] {
    &STEP_LAYOUT
}

const STEP_LAYOUT: [(u32, bool); 8] = [
    (0, false),
    (1, true),
    (2, true),
    (3, true),
    (4, true),
    (5, true),
    (6, true),
    (13, true),
];

/// The binding of the `sched` buffer (`sched.wgsl`).
const SCHED_BINDING: u32 = 13;

/// The workgroups of one split step dispatch, `cap/64 + n_envs.div_ceil(64)`
/// with `cap = n_envs` rounded up to `WORKGROUP_SIZE` (list region, then bulk
/// region; Decision 3), or `None` when that exceeds `max_groups_per_dim`.
/// Never a truncating division: the bulk region must cover every env.
pub fn split_dispatch_groups(n_envs: u32, max_groups_per_dim: u32) -> Option<u32> {
    let bulk = u64::from(n_envs.div_ceil(WORKGROUP_SIZE));
    let cap = bulk * u64::from(WORKGROUP_SIZE);
    let groups = cap / u64::from(WORKGROUP_SIZE) + bulk;
    u32::try_from(groups)
        .ok()
        .filter(|&g| g <= max_groups_per_dim)
}

/// Split scheduling objects, present only while the split is active: the
/// `sched` buffer (`[count, pad, list[cap], listed[n_envs]]`), the classify
/// pipeline and the step dispatch size.
struct Split {
    sched: wgpu::Buffer,
    classify_pipeline: wgpu::ComputePipeline,
    cap: u32,
    groups: u32,
}

/// The accumulated GPU time of one pass label.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTime {
    pub label: &'static str,
    /// Sum over the collections that held the label, ms.
    pub total_ms: f64,
    /// Collections (one per timed `step`) that held the label; passes of
    /// the same label within one collection are summed into one.
    pub count: u32,
}

/// Timestamp queries of the timed passes: two per pass.
const TIMER_QUERIES: u32 = 16;

/// Opt-in GPU pass timing: a query set of `TIMER_QUERIES` timestamps, its
/// resolve buffer and a mappable copy. `writes` hands out the begin/end
/// pair of the next pass; `collect` resolves the pending pairs after their
/// submit, waits for them and accumulates per label.
struct PassTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f64,
    /// Labels of the passes encoded since the last `collect`, in order.
    pending: Vec<&'static str>,
    acc: Vec<PassTime>,
}

impl PassTimer {
    fn new(ctx: &GpuContext) -> PassTimer {
        let d = &ctx.device;
        let size = 8 * u64::from(TIMER_QUERIES);
        PassTimer {
            queries: d.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pass timer"),
                ty: wgpu::QueryType::Timestamp,
                count: TIMER_QUERIES,
            }),
            resolve: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass timer resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass timer read"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period_ns: f64::from(ctx.queue.get_timestamp_period()),
            pending: Vec::new(),
            acc: Vec::new(),
        }
    }

    /// The timestamp writes of the next pass, labelled `label`, or `None`
    /// when every query of this collection is taken (the pass runs untimed).
    fn writes(&mut self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let i = self.pending.len() as u32;
        if 2 * i + 2 > TIMER_QUERIES {
            return None;
        }
        self.pending.push(label);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(2 * i),
            end_of_pass_write_index: Some(2 * i + 1),
        })
    }

    /// Resolves the pending passes (already submitted), waits for them and
    /// adds each label's time; a label seen twice in one collection counts
    /// once.
    fn collect(&mut self, ctx: &GpuContext) -> Result<(), BatchError> {
        let labels = std::mem::take(&mut self.pending);
        if labels.is_empty() {
            return Ok(());
        }
        let nq = 2 * labels.len() as u32;
        let bytes = 8 * u64::from(nq);
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pass timer resolve"),
            });
        enc.resolve_query_set(&self.queries, 0..nq, &self.resolve, 0);
        enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        let slice = self.read.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let polled = ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| BatchError::Device(e.to_string()));
        if let Some(e) = ctx.take_error() {
            return Err(BatchError::Device(e));
        }
        polled?;
        rx.recv()
            .map_err(|_| BatchError::Readback("map_async callback not called".into()))?
            .map_err(|e| BatchError::Readback(e.to_string()))?;
        let ticks: Vec<u64> = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| BatchError::Readback(e.to_string()))?;
            view.as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect()
        };
        self.read.unmap();
        let mut seen: Vec<&'static str> = Vec::with_capacity(labels.len());
        for (i, &label) in labels.iter().enumerate() {
            let ms = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * self.period_ns * 1e-6;
            let first = !seen.contains(&label);
            if first {
                seen.push(label);
            }
            match self.acc.iter_mut().find(|a| a.label == label) {
                Some(a) => {
                    a.total_ms += ms;
                    a.count += u32::from(first);
                }
                None => self.acc.push(PassTime {
                    label,
                    total_ms: ms,
                    count: 1,
                }),
            }
        }
        Ok(())
    }
}

/// The device objects a device-side task module binds next to the backend:
/// the context, the `[N][OUT_DIM]` output rows and the `[N][ACT_DIM]`
/// action buffer.
pub struct GpuHandles<'a> {
    pub ctx: &'a GpuContext,
    pub obs: &'a wgpu::Buffer,
    pub act: &'a wgpu::Buffer,
    pub n_envs: u32,
}

/// The wgpu batch backend.
pub struct GpuBackend {
    ctx: GpuContext,
    cfg: BatchConfig,
    pad: PadFrame,
    n: u32,
    max_envs: u32,
    sf: wgpu::Buffer,
    su: wgpu::Buffer,
    // Bound for the kernels only; the host never reads them back.
    #[allow(dead_code)]
    pf: wgpu::Buffer,
    act: wgpu::Buffer,
    #[allow(dead_code)]
    tab: wgpu::Buffer,
    #[allow(dead_code)]
    sampler: wgpu::Buffer,
    obs: wgpu::Buffer,
    staging: wgpu::Buffer,
    rin_u: wgpu::Buffer,
    rin_f: wgpu::Buffer,
    uniform: wgpu::Buffer,
    uniform_stride: u64,
    /// `step_sched_kernel` while the split is active, else `step_kernel`;
    /// bound with `step_bind_group`.
    step_pipeline: wgpu::ComputePipeline,
    step_bind_group: wgpu::BindGroup,
    split: Option<Split>,
    reset_pipeline: wgpu::ComputePipeline,
    sample_pipeline: wgpu::ComputePipeline,
    params_pipeline: wgpu::ComputePipeline,
    obs_pipeline: wgpu::ComputePipeline,
    obs_masked_pipeline: wgpu::ComputePipeline,
    reset_indexed_pipeline: wgpu::ComputePipeline,
    obs_indexed_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    actions_pending: bool,
    /// `Some` once `enable_pass_timing` succeeded.
    timer: Option<PassTimer>,
}

impl GpuBackend {
    /// Opens `GpuContext::new()` and builds the backend on it.
    pub fn new(cfg: &BatchConfig, n_envs: u32) -> Result<GpuBackend, BatchError> {
        Self::with_context(GpuContext::new()?, cfg, n_envs)
    }

    /// Builds the buffers and pipelines on `ctx` and starts episode 1 of
    /// every env with the sampled `reset(&[1; n], &[cfg.seed + i])`
    /// (wrapping), as `CpuBackend::new` does.
    pub fn with_context(
        ctx: GpuContext,
        cfg: &BatchConfig,
        n_envs: u32,
    ) -> Result<GpuBackend, BatchError> {
        validate_env_count(&ctx, n_envs)?;
        let max_envs = device_max_envs(&ctx);
        let (tab_data, layout) = pack_tables(cfg)?;
        let module = create_module(&ctx, &layout)?;
        let d = &ctx.device;
        let n = u64::from(n_envs);

        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label: &str, fields: u32| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4 * u64::from(fields) * n,
                usage,
                mapped_at_creation: false,
            })
        };
        let sf = buffer("sf", SF_COUNT);
        let su = buffer("su", SU_COUNT);
        let pf = buffer("pf", PF_COUNT);
        let act = buffer("act", ACT_DIM);
        let obs = buffer("obs", OUT_DIM);
        // The one readback buffer of `read_outputs` and `read_obs`.
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("outputs staging"),
            size: 4 * u64::from(OUT_DIM) * n,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rin_u = buffer("rin_u", RIN_U_COUNT);
        let rin_f = buffer("rin_f", RIN_F_COUNT);
        let tab = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tab"),
            contents: bytemuck::cast_slice(&tab_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pad = PadFrame::new(cfg.pad_lat_deg, cfg.pad_lon_deg);
        let sampler = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reset sampler"),
            contents: bytemuck::bytes_of(&ResetSampler::new(cfg, &pad)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let sampler_size = std::mem::size_of::<ResetSampler>() as u64;

        let size = std::mem::size_of::<SimUniforms>() as u64;
        let align = u64::from(d.limits().min_uniform_buffer_offset_alignment).max(1);
        let uniform_stride = size.div_ceil(align) * align;
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim uniforms"),
            size: uniform_stride * UNIFORM_SLOTS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("orb-lab-gpu backend"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size),
                    },
                    count: None,
                },
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(sampler_size),
                    },
                    count: None,
                },
            ],
        });
        let bind_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("orb-lab-gpu backend"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform,
                        offset: 0,
                        size: wgpu::BufferSize::new(size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: su.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: act.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: obs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: rin_u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: rin_f.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: sampler.as_entire_binding(),
                },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("orb-lab-gpu backend"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline_on = |layout: &wgpu::PipelineLayout,
                           entry: &str|
         -> Result<wgpu::ComputePipeline, BatchError> {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let p = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            match pollster::block_on(scope.pop()) {
                Some(e) => Err(BatchError::Device(format!("pipeline {entry}: {e}"))),
                None => Ok(p),
            }
        };
        let pipeline = |entry: &str| pipeline_on(&pl, entry);

        // Step layout (Decision 3): its own bind group layout, so `sched`
        // does not grow the shared one past the storage floor. The split is
        // active when asked for and its dispatch fits the device limit; only
        // then do the sched buffer and binding 13 exist.
        let split_groups =
            split_dispatch_groups(n_envs, d.limits().max_compute_workgroups_per_dimension)
                .filter(|_| cfg.kernel.split_schedule);
        let cap = n_envs.div_ceil(WORKGROUP_SIZE) * WORKGROUP_SIZE;
        let sched = split_groups.map(|_| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sched"),
                size: 4 * (2 + u64::from(cap) + n),
                usage,
                mapped_at_creation: false,
            })
        });
        let step_entries: Vec<wgpu::BindGroupLayoutEntry> = STEP_LAYOUT
            .iter()
            .filter(|&&(b, _)| b != SCHED_BINDING || sched.is_some())
            .map(|&(b, storage)| {
                if storage {
                    // `act` and `tab` are read-only in the shader.
                    storage_entry(b, matches!(b, 4 | 5))
                } else {
                    wgpu::BindGroupLayoutEntry {
                        binding: b,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: wgpu::BufferSize::new(size),
                        },
                        count: None,
                    }
                }
            })
            .collect();
        let step_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("orb-lab-gpu step"),
            entries: &step_entries,
        });
        let mut step_group_entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: wgpu::BufferSize::new(size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: su.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: act.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tab.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: obs.as_entire_binding(),
            },
        ];
        if let Some(s) = &sched {
            step_group_entries.push(wgpu::BindGroupEntry {
                binding: SCHED_BINDING,
                resource: s.as_entire_binding(),
            });
        }
        let step_bind_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("orb-lab-gpu step"),
            layout: &step_bgl,
            entries: &step_group_entries,
        });
        let step_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("orb-lab-gpu step"),
            bind_group_layouts: &[Some(&step_bgl)],
            immediate_size: 0,
        });
        let (step_pipeline, split) = match (sched, split_groups) {
            (Some(sched), Some(groups)) => (
                pipeline_on(&step_pl, "step_sched_kernel")?,
                Some(Split {
                    sched,
                    classify_pipeline: pipeline_on(&step_pl, "classify_kernel")?,
                    cap,
                    groups,
                }),
            ),
            _ => (pipeline_on(&step_pl, "step_kernel")?, None),
        };
        let reset_pipeline = pipeline("reset_explicit_kernel")?;
        let sample_pipeline = pipeline("reset_sample_kernel")?;
        let params_pipeline = pipeline("write_params_kernel")?;
        let obs_pipeline = pipeline("obs_kernel")?;
        let obs_masked_pipeline = pipeline("obs_masked_kernel")?;
        let reset_indexed_pipeline = pipeline("reset_indexed_kernel")?;
        let obs_indexed_pipeline = pipeline("obs_indexed_kernel")?;
        if let Some(e) = ctx.take_error() {
            return Err(BatchError::Device(e));
        }

        let mut b = GpuBackend {
            pad,
            cfg: cfg.clone(),
            ctx,
            n: n_envs,
            max_envs,
            sf,
            su,
            pf,
            act,
            tab,
            sampler,
            obs,
            staging,
            rin_u,
            rin_f,
            uniform,
            uniform_stride,
            step_pipeline,
            step_bind_group,
            split,
            reset_pipeline,
            sample_pipeline,
            params_pipeline,
            obs_pipeline,
            obs_masked_pipeline,
            reset_indexed_pipeline,
            obs_indexed_pipeline,
            bind_group,
            actions_pending: false,
            timer: None,
        };
        b.write_uniforms(&[(0, 0); UNIFORM_SLOTS as usize], 0);
        let seeds: Vec<u64> = (0..n_envs)
            .map(|i| cfg.seed.wrapping_add(u64::from(i)))
            .collect();
        b.reset(&vec![1; n_envs as usize], &seeds)?;
        Ok(b)
    }

    pub fn n_envs(&self) -> u32 {
        self.n
    }

    /// `device_max_envs` of this backend's device.
    pub fn max_envs(&self) -> u32 {
        self.max_envs
    }

    /// The device context (for error inspection).
    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    /// The context and the output and action buffers, for a device-side
    /// task module that reads the output rows and writes the actions.
    pub fn handles(&self) -> GpuHandles<'_> {
        GpuHandles {
            ctx: &self.ctx,
            obs: &self.obs,
            act: &self.act,
            n_envs: self.n,
        }
    }

    /// Whether `step` runs split scheduling: `kernel.split_schedule` is set
    /// and the split dispatch fits the device's workgroup limit (decided
    /// once, at construction).
    pub fn split_active(&self) -> bool {
        self.split.is_some()
    }

    /// The list `count` and the `listed[n_envs]` flags written by the last
    /// `classify_kernel` (the last chunk of the last `step`). Test hook; an
    /// `InvalidConfig` error while the split is not active.
    #[doc(hidden)]
    pub fn debug_sched(&mut self) -> Result<(u32, Vec<u32>), BatchError> {
        let s = self
            .split
            .as_ref()
            .ok_or_else(|| BatchError::InvalidConfig("split scheduling is not active".into()))?;
        let bytes = self.ctx.read_buffer(&s.sched, 0, s.sched.size())?;
        let w: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let at = 2 + s.cap as usize;
        Ok((w[0], w[at..at + self.n as usize].to_vec()))
    }

    /// The next `step` applies the `act` buffer as new actions, as after
    /// `set_actions` (for actions written on the device).
    pub fn mark_actions_pending(&mut self) {
        self.actions_pending = true;
    }

    /// The timestamp writes of a compute pass labelled `label`, or `None`
    /// while pass timing is off (or every query of this collection is
    /// taken). A timed pass must be submitted before the next
    /// `collect_pass_times`; `step` collects its own passes and every pass
    /// timed since the last collection.
    pub fn time_pass(
        &mut self,
        label: &'static str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.timer.as_mut()?.writes(label)
    }

    /// Waits for the timestamps of the passes timed since the last
    /// collection (already submitted) and adds them to `pass_times`. A no-op
    /// while timing is off or nothing is pending.
    pub fn collect_pass_times(&mut self) -> Result<(), BatchError> {
        match self.timer.as_mut() {
            Some(t) => t.collect(&self.ctx),
            None => Ok(()),
        }
    }

    /// Writes the uniform slots, `(n_substeps, new_actions)` each, with
    /// `n_rows` compact rows (indexed reset only).
    fn write_uniforms(&self, slots: &[(u32, u32); UNIFORM_SLOTS as usize], n_rows: u32) {
        let stride = self.uniform_stride as usize;
        let mut bytes = vec![0u8; stride * slots.len()];
        let hz = self.cfg.physics_hz;
        for (i, &(n_substeps, new_actions)) in slots.iter().enumerate() {
            let u = SimUniforms {
                n_envs: self.n,
                n_substeps,
                new_actions,
                freeze_on_end: u32::from(self.cfg.freeze_on_end),
                dt: (1.0 / f64::from(hz)) as f32,
                hz: hz as f32,
                n_rows,
                pad2: 0.0,
            };
            let b = bytemuck::bytes_of(&u);
            bytes[i * stride..i * stride + b.len()].copy_from_slice(b);
        }
        self.ctx.queue.write_buffer(&self.uniform, 0, &bytes);
    }

    fn groups(&self) -> u32 {
        self.n.div_ceil(WORKGROUP_SIZE)
    }

    /// Dispatches each of `pipelines` once over every env, in order, with
    /// uniform slot 0, in one compute pass and one submit.
    fn dispatch_once(
        &self,
        pipelines: &[&wgpu::ComputePipeline],
        label: &str,
    ) -> Result<(), BatchError> {
        self.dispatch_groups(pipelines, self.groups(), label)
    }

    /// Dispatches each of `pipelines` once with `groups` workgroups, in
    /// order, with uniform slot 0, in one compute pass and one submit.
    fn dispatch_groups(
        &self,
        pipelines: &[&wgpu::ComputePipeline],
        groups: u32,
        label: &str,
    ) -> Result<(), BatchError> {
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[0]);
            for p in pipelines {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
        self.check_device()
    }

    fn check_device(&self) -> Result<(), BatchError> {
        match self.ctx.take_error() {
            Some(e) => Err(BatchError::Device(e)),
            None => Ok(()),
        }
    }

    fn upload_reset_input(&self, r: &ResetInput) {
        self.ctx
            .queue
            .write_buffer(&self.rin_u, 0, bytemuck::cast_slice(&r.u));
        self.ctx
            .queue
            .write_buffer(&self.rin_f, 0, bytemuck::cast_slice(&r.f));
    }

    /// Starts a new episode (`episode_id + 1`) of every masked env, sampled on
    /// the GPU by `reset_sample_kernel` (the Task 9 table of
    /// `cpu::reset::sample_init`, in f32) with the Philox key of `seeds[i]`
    /// (Decision 12 for the rest of the state). The observations of the
    /// masked envs are recomputed in the same submit.
    pub fn reset(&mut self, mask: &[u32], seeds: &[u64]) -> Result<(), BatchError> {
        let n = self.n as usize;
        check_len("mask", n, mask.len())?;
        check_len("seeds", n, seeds.len())?;
        let ign = ignition_ticks(self.cfg.nominal.ignition_delay_s, self.cfg.physics_hz);
        let onset = loss_onset_tick(self.cfg.nominal.thrust_loss_onset_s, self.cfg.physics_hz);
        let lock_fails = u32::from(self.cfg.nominal.gear_lock_fails);
        let mut u = vec![0u32; RIN_U_COUNT as usize * n];
        for (i, (&m, &seed)) in mask.iter().zip(seeds).enumerate() {
            if m == 0 {
                continue;
            }
            let key = key_from_seed(seed);
            u[RIN_MASK as usize * n + i] = 1;
            u[RIN_KEY0 as usize * n + i] = key[0];
            u[RIN_KEY1 as usize * n + i] = key[1];
            u[RIN_IGN_TICKS as usize * n + i] = ign;
            u[RIN_LOSS_ONSET_TICK as usize * n + i] = onset;
            u[RIN_GEAR_LOCK_FAILS as usize * n + i] = lock_fails;
        }
        self.ctx
            .queue
            .write_buffer(&self.rin_u, 0, bytemuck::cast_slice(&u));
        self.dispatch_once(
            &[&self.sample_pipeline, &self.obs_masked_pipeline],
            "reset_sample_kernel",
        )
    }

    /// Resets the masked envs to the given initial conditions and params
    /// (Decision 12). `mask` and `inits` have one entry per env; unmasked
    /// inits are ignored. The observations of the masked envs are
    /// recomputed in the same submit.
    pub fn reset_explicit(&mut self, mask: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        let n = self.n as usize;
        check_len("mask", n, mask.len())?;
        check_len("inits", n, inits.len())?;
        let mut r = ResetInput::new(n);
        for (i, (&m, init)) in mask.iter().zip(inits).enumerate() {
            if m != 0 {
                r.put_init(i, init, &self.pad, &self.cfg)?;
            }
        }
        self.upload_reset_input(&r);
        self.dispatch_once(
            &[&self.reset_pipeline, &self.obs_masked_pipeline],
            "reset_explicit_kernel",
        )
    }

    /// `reset_explicit` for the envs of `ids` only (strictly increasing,
    /// each `< N`): uploads `ids.len()` compact rows, field-major with
    /// stride `n_rows` (`RIN_ENV_ID` names each row's env), and dispatches
    /// `reset_indexed_kernel` and `obs_indexed_kernel` over the rows, in one
    /// submit. Every init is validated before anything is uploaded.
    pub fn reset_indexed(&mut self, ids: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        check_indexed_ids(ids, self.n)?;
        check_len("inits", ids.len(), inits.len())?;
        if ids.is_empty() {
            return Ok(());
        }
        let mut r = ResetInput::new(ids.len());
        for (row, (&id, init)) in ids.iter().zip(inits).enumerate() {
            r.put_init(row, init, &self.pad, &self.cfg)?;
            r.put_u(RIN_ENV_ID, row, id);
        }
        let n_rows = ids.len() as u32;
        self.write_uniforms(&[(0, 0); UNIFORM_SLOTS as usize], n_rows);
        self.upload_reset_input(&r);
        self.dispatch_groups(
            &[&self.reset_indexed_pipeline, &self.obs_indexed_pipeline],
            n_rows.div_ceil(WORKGROUP_SIZE),
            "reset_indexed_kernel",
        )
    }

    /// Replaces the params of the masked envs, effective at once (the
    /// `PF_*` rows, ignition, delay and thrust-loss onset ticks; the state
    /// is kept).
    pub fn write_params(&mut self, mask: &[u32], params: &[EnvParams]) -> Result<(), BatchError> {
        let n = self.n as usize;
        check_len("mask", n, mask.len())?;
        check_len("params", n, params.len())?;
        let hz = self.cfg.physics_hz;
        let mut r = ResetInput::new(n);
        for (i, (&m, p)) in mask.iter().zip(params).enumerate() {
            if m == 0 {
                continue;
            }
            p.validate()?;
            r.put_u(RIN_MASK, i, 1);
            r.put_params(i, p, hz);
        }
        self.upload_reset_input(&r);
        self.dispatch_once(&[&self.params_pipeline], "write_params_kernel")
    }

    /// Uploads `[N, ACT_DIM]` raw actions (their f32 bit patterns); the next
    /// `step` sanitizes them once per env (Decision 11).
    pub fn set_actions(&mut self, actions: &[f32]) -> Result<(), BatchError> {
        check_len("actions", self.n as usize * ACT_DIM as usize, actions.len())?;
        self.ctx
            .queue
            .write_buffer(&self.act, 0, bytemuck::cast_slice(actions));
        self.actions_pending = true;
        Ok(())
    }

    /// Advances every env by `n_substeps` ticks in `ceil(n/50)` chunks, with
    /// the new actions applied on the first only. Unsplit: one `step_kernel`
    /// dispatch per chunk in one compute pass (`step`). With the split
    /// active, per chunk: a clear of the sched count, `classify_kernel` in a
    /// pass (`classify`) and one `step_sched_kernel` dispatch of
    /// `split_dispatch_groups` workgroups in a pass (`step`). Then the
    /// observation kernel in a last pass (`obs`), all in one submit. With
    /// pass timing on, the passes are timed and collected after the submit
    /// (a label's chunks summed). `step(0)` is a no-op, as on the CPU: it
    /// encodes nothing and pending actions stay pending.
    pub fn step(&mut self, n_substeps: u32) -> Result<(), BatchError> {
        if n_substeps == 0 {
            return Ok(());
        }
        let max = MAX_SUBSTEPS_PER_DISPATCH;
        let chunks = n_substeps.div_ceil(max);
        let first = n_substeps.min(max);
        let last = n_substeps - max * (chunks - 1);
        self.write_uniforms(
            &[
                (first, u32::from(self.actions_pending)),
                (max, 0),
                (last, 0),
            ],
            0,
        );
        let stride = self.uniform_stride as u32;
        let slot = |c: u32| {
            if c == 0 {
                0
            } else if c + 1 < chunks {
                1
            } else {
                2
            }
        };
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step"),
            });
        let groups = self.groups();
        if let Some(s) = &self.split {
            // Per chunk (with that chunk's uniform slot): clear count/pad,
            // classify every env, then the one ordered step dispatch over
            // the list and bulk regions (Decision 3). The timer is borrowed
            // by field, apart from `self.split`.
            for c in 0..chunks {
                let offset = [slot(c) * stride];
                enc.clear_buffer(&s.sched, 0, Some(8));
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("classify_kernel"),
                        timestamp_writes: self.timer.as_mut().and_then(|t| t.writes("classify")),
                    });
                    pass.set_pipeline(&s.classify_pipeline);
                    pass.set_bind_group(0, &self.step_bind_group, &offset);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("step_sched_kernel"),
                    timestamp_writes: self.timer.as_mut().and_then(|t| t.writes("step")),
                });
                pass.set_pipeline(&self.step_pipeline);
                pass.set_bind_group(0, &self.step_bind_group, &offset);
                pass.dispatch_workgroups(s.groups, 1, 1);
            }
        } else {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("step_kernel"),
                timestamp_writes: self.time_pass("step"),
            });
            pass.set_pipeline(&self.step_pipeline);
            for c in 0..chunks {
                pass.set_bind_group(0, &self.step_bind_group, &[slot(c) * stride]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("obs_kernel"),
                timestamp_writes: self.time_pass("obs"),
            });
            pass.set_pipeline(&self.obs_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[0]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        self.actions_pending = false;
        self.check_device()?;
        self.collect_pass_times()
    }

    /// Waits until all submitted work has finished.
    pub fn sync(&mut self) -> Result<(), BatchError> {
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| BatchError::Device(e.to_string()))
    }

    /// Reads the state of every env; compensated fields are widened as
    /// `f64(hi) + f64(lo)`.
    pub fn read_state(&mut self) -> Result<BatchState, BatchError> {
        let n = self.n as usize;
        let fb = self
            .ctx
            .read_buffer(&self.sf, 0, 4 * SF_COUNT as u64 * n as u64)?;
        let ub = self
            .ctx
            .read_buffer(&self.su, 0, 4 * SU_COUNT as u64 * n as u64)?;
        let f: &[f32] = bytemuck::cast_slice(&fb);
        let u: &[u32] = bytemuck::cast_slice(&ub);
        let envs = (0..n)
            .map(|i| {
                let x = |field: u32| f64::from(f[field as usize * n + i]);
                let comp = |hi: u32, lo: u32| x(hi) + x(lo);
                let v3 = |b: u32| [x(b), x(b + 1), x(b + 2)];
                let c3 = |b: u32, lo: u32| [comp(b, lo), comp(b + 1, lo + 1), comp(b + 2, lo + 2)];
                let w = |field: u32| u[field as usize * n + i];
                EnvState {
                    pos_enu: c3(SF_POS, SF_POS_LO),
                    vel_enu: c3(SF_VEL, SF_VEL_LO),
                    q_eb: [x(SF_Q), x(SF_Q + 1), x(SF_Q + 2), x(SF_Q + 3)],
                    omega_b: v3(SF_OMEGA),
                    prop_mass: comp(SF_PROP, SF_PROP_LO),
                    throttle_level: comp(SF_THR_LEVEL, SF_THR_LEVEL_LO),
                    gimbal: [x(SF_GIMBAL), x(SF_GIMBAL + 1)],
                    gear_pos: x(SF_GEAR_POS),
                    spec_force_b: v3(SF_SPEC_FORCE),
                    leg_load_n: [
                        x(SF_LEG_LOAD),
                        x(SF_LEG_LOAD + 1),
                        x(SF_LEG_LOAD + 2),
                        x(SF_LEG_LOAD + 3),
                    ],
                    tick: w(SU_TICK),
                    episode_id: w(SU_EPISODE),
                    flags: w(SU_FLAGS),
                    contact_count: w(SU_CONTACT_COUNT),
                    invalid_cmd_count: w(SU_INVALID),
                    first_contact_tick: w(SU_FIRST_CONTACT),
                    still_since_tick: w(SU_STILL_SINCE),
                    end_reason: w(SU_END_REASON),
                    end_tick: w(SU_END_TICK),
                    touchdown: std::array::from_fn(|k| x(SF_TD + k as u32)),
                    mdot_last: x(SF_MDOT_LAST),
                    loss_onset_tick: w(SU_LOSS_ONSET_TICK),
                    gear_lock_fails: w(SU_GEAR_LOCK_FAILS) != 0,
                }
            })
            .collect();
        Ok(BatchState { envs })
    }

    /// Copies the whole `[N][OUT_DIM]` output buffer into the persistent
    /// staging buffer (one copy, one submit), maps it and hands its
    /// little-endian f32 words, row-major `[N][OUT_DIM]`, to `f`.
    fn with_output_rows(&self, f: impl FnOnce(&[[u8; 4]])) -> Result<(), BatchError> {
        let bytes = self.staging.size();
        self.with_staged(
            |enc| enc.copy_buffer_to_buffer(&self.obs, 0, &self.staging, 0, bytes),
            bytes,
            f,
        )
    }

    /// Records `copy` (copies into the staging buffer) and submits it, maps
    /// the first `bytes` bytes of the staging buffer and hands their
    /// little-endian f32 words to `f`.
    fn with_staged(
        &self,
        copy: impl FnOnce(&mut wgpu::CommandEncoder),
        bytes: u64,
        f: impl FnOnce(&[[u8; 4]]),
    ) -> Result<(), BatchError> {
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("outputs readback"),
            });
        copy(&mut enc);
        self.ctx.queue.submit([enc.finish()]);

        let slice = self.staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let polled = self
            .ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| BatchError::Device(e.to_string()));
        self.check_device()?;
        polled?;
        rx.recv()
            .map_err(|_| BatchError::Readback("map_async callback not called".into()))?
            .map_err(|e| BatchError::Readback(e.to_string()))?;
        {
            let view = slice
                .get_mapped_range()
                .map_err(|e| BatchError::Readback(e.to_string()))?;
            f(view.as_chunks::<4>().0);
        }
        self.staging.unmap();
        Ok(())
    }

    /// Reads the `[N, OBS_DIM]` row-major observations (the observation
    /// columns of the output rows).
    pub fn read_obs(&mut self) -> Result<Vec<f32>, BatchError> {
        let n = self.n as usize;
        let mut obs = vec![0.0; n * OBS_DIM as usize];
        let mut sig = vec![0.0; n * SIG_DIM as usize];
        self.read_outputs(&mut obs, &mut sig)?;
        Ok(obs)
    }

    /// Reads the observations (`[N][OBS_DIM]`) and the signals
    /// (`[N][SIG_DIM]`) of every env with one copy of the output buffer.
    pub fn read_outputs(&mut self, obs: &mut [f32], sig: &mut [f32]) -> Result<(), BatchError> {
        let n = self.n as usize;
        let (od, sd, out) = (OBS_DIM as usize, SIG_DIM as usize, OUT_DIM as usize);
        check_len("obs", n * od, obs.len())?;
        check_len("sig", n * sd, sig.len())?;
        self.with_output_rows(|words| {
            for ((row, o), s) in words
                .chunks(out)
                .zip(obs.chunks_mut(od))
                .zip(sig.chunks_mut(sd))
            {
                split_row(row, o, s);
            }
        })
    }

    /// Reads the output rows of the envs in `ids`, in that order. With
    /// `8·ids.len() <= N` every row is copied on its own into the staging
    /// buffer (one `copy_buffer_to_buffer` per row, packed in `ids` order);
    /// otherwise the whole output buffer is copied once and the rows are
    /// picked on the host.
    pub fn read_rows(
        &mut self,
        ids: &[u32],
        obs: &mut [f32],
        sig: &mut [f32],
    ) -> Result<(), BatchError> {
        let (od, sd, out) = (OBS_DIM as usize, SIG_DIM as usize, OUT_DIM as usize);
        check_len("obs", ids.len() * od, obs.len())?;
        check_len("sig", ids.len() * sd, sig.len())?;
        check_row_ids(ids, self.n)?;
        if ids.is_empty() {
            return Ok(());
        }
        let mut rows = |words: &[[u8; 4]], at: &dyn Fn(usize, u32) -> usize| {
            for (r, ((&id, o), s)) in ids
                .iter()
                .zip(obs.chunks_mut(od))
                .zip(sig.chunks_mut(sd))
                .enumerate()
            {
                let k = at(r, id);
                split_row(&words[k * out..(k + 1) * out], o, s);
            }
        };
        if 8 * ids.len() <= self.n as usize {
            let row_bytes = 4 * u64::from(OUT_DIM);
            self.with_staged(
                |enc| {
                    for (r, &id) in ids.iter().enumerate() {
                        enc.copy_buffer_to_buffer(
                            &self.obs,
                            u64::from(id) * row_bytes,
                            &self.staging,
                            r as u64 * row_bytes,
                            row_bytes,
                        );
                    }
                },
                ids.len() as u64 * row_bytes,
                |words| rows(words, &|r, _| r),
            )
        } else {
            self.with_output_rows(|words| rows(words, &|_, id| id as usize))
        }
    }
}

impl BatchBackend for GpuBackend {
    fn n_envs(&self) -> u32 {
        self.n
    }

    fn adapter_name(&self) -> Option<String> {
        Some(self.ctx.adapter_info.name.clone())
    }

    fn name(&self) -> &'static str {
        "gpu"
    }

    fn reset(&mut self, mask: &[u32], seeds: &[u64]) -> Result<(), BatchError> {
        GpuBackend::reset(self, mask, seeds)
    }

    fn reset_explicit(&mut self, mask: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        GpuBackend::reset_explicit(self, mask, inits)
    }

    fn write_params(&mut self, mask: &[u32], params: &[EnvParams]) -> Result<(), BatchError> {
        GpuBackend::write_params(self, mask, params)
    }

    fn set_actions(&mut self, actions: &[f32]) -> Result<(), BatchError> {
        GpuBackend::set_actions(self, actions)
    }

    fn step(&mut self, n_substeps: u32) -> Result<(), BatchError> {
        GpuBackend::step(self, n_substeps)
    }

    fn sync(&mut self) -> Result<(), BatchError> {
        GpuBackend::sync(self)
    }

    fn read_state(&mut self) -> Result<BatchState, BatchError> {
        GpuBackend::read_state(self)
    }

    fn read_obs(&mut self) -> Result<Vec<f32>, BatchError> {
        GpuBackend::read_obs(self)
    }

    fn read_outputs(&mut self, obs: &mut [f32], sig: &mut [f32]) -> Result<(), BatchError> {
        GpuBackend::read_outputs(self, obs, sig)
    }

    fn reset_indexed(&mut self, ids: &[u32], inits: &[EnvInit]) -> Result<(), BatchError> {
        GpuBackend::reset_indexed(self, ids, inits)
    }

    fn read_rows(
        &mut self,
        ids: &[u32],
        obs: &mut [f32],
        sig: &mut [f32],
    ) -> Result<(), BatchError> {
        GpuBackend::read_rows(self, ids, obs, sig)
    }

    /// `Ok(true)` once a pass timer exists; `Ok(false)` when the device
    /// lacks `TIMESTAMP_QUERY`.
    fn enable_pass_timing(&mut self) -> Result<bool, BatchError> {
        if self.timer.is_none() {
            if !self
                .ctx
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
            {
                return Ok(false);
            }
            let timer = PassTimer::new(&self.ctx);
            self.check_device()?;
            self.timer = Some(timer);
        }
        Ok(true)
    }

    fn pass_times(&self) -> Vec<PassTime> {
        self.timer
            .as_ref()
            .map(|t| t.acc.clone())
            .unwrap_or_default()
    }

    fn clear_pass_times(&mut self) {
        if let Some(t) = self.timer.as_mut() {
            t.acc.clear();
        }
    }

    fn as_gpu(&mut self) -> Option<&mut GpuBackend> {
        Some(self)
    }
}
