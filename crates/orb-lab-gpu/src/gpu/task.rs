//! The device task on the wgpu backend: the `task.wgsl` module, its buffers
//! and pipelines, and the dispatch-and-readback sequences of
//! `BatchSim::{task_step, task_reset, task_episode_sums}` (Piano 5b-perf
//! Decisions 8-10).

use super::backend::GpuBackend;
use crate::config::EnvInit;
use crate::error::BatchError;
use crate::layout::{self, ACT_DIM, OBS_DIM, OUT_DIM, SIG_DIM, WORKGROUP_SIZE};
use crate::task::{self, DeviceTaskSpec, POLICY_ACT_DIM};
use std::borrow::Cow;

/// The complete WGSL source of the device task module.
pub fn module_source() -> String {
    let mut s = layout::wgsl_prelude();
    s.push_str(&task::wgsl_consts());
    s.push_str("\n// ---- task.wgsl ----\n");
    s.push_str(include_str!("../wgsl/task.wgsl"));
    s
}

/// The compute entry points of `task.wgsl`.
pub const TASK_ENTRY_POINTS: [&str; 5] = [
    "action_kernel",
    "task_kernel",
    "task_reset_kernel",
    "gather_rows_kernel",
    "gather_sums_kernel",
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaskUniforms {
    n_envs: u32,
    n_rows: u32,
    pad0: u32,
    pad1: u32,
}

/// `(binding, read_only)` of the task bind group (Decision 8): the uniform
/// is binding 0; 1 rows, 2 table, 3 state, 4 out rows, 5 policy actions,
/// 6 sim actions, 7 ids, 8 gather.
const STORAGE: [(u32, bool); 8] = [
    (1, true),
    (2, true),
    (3, false),
    (4, false),
    (5, true),
    (6, false),
    (7, true),
    (8, false),
];

struct Pipelines {
    action: wgpu::ComputePipeline,
    task: wgpu::ComputePipeline,
    reset: wgpu::ComputePipeline,
    gather_rows: wgpu::ComputePipeline,
    gather_sums: wgpu::ComputePipeline,
}

/// The device task bound to one `GpuBackend`.
pub struct DeviceTask {
    spec: DeviceTaskSpec,
    n: u32,
    out_dim: u32,
    n_terms: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uniform: wgpu::Buffer,
    // Bound for the kernels only.
    #[allow(dead_code)]
    table: wgpu::Buffer,
    #[allow(dead_code)]
    state: wgpu::Buffer,
    out: wgpu::Buffer,
    pact: wgpu::Buffer,
    ids: wgpu::Buffer,
    gather: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipes: Pipelines,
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

fn check_ids(ids: &[u32], n: u32) -> Result<(), BatchError> {
    match ids.iter().find(|&&id| id >= n) {
        Some(bad) => Err(BatchError::InvalidConfig(format!(
            "env id {bad} out of range (n_envs = {n})"
        ))),
        None => Ok(()),
    }
}

impl DeviceTask {
    /// Builds the module, the buffers and the pipelines for `spec` (already
    /// validated) next to `gpu`.
    pub fn new(gpu: &GpuBackend, spec: &DeviceTaskSpec) -> Result<DeviceTask, BatchError> {
        let h = gpu.handles();
        let (n, ctx) = (h.n_envs, h.ctx);
        let d = &ctx.device;
        let n64 = u64::from(n);
        let out_dim = spec.out_dim();
        let n_terms = spec.n_terms();
        let max_bind = d.limits().max_storage_buffer_binding_size;
        let state_bytes = 4 * u64::from(spec.state_fields()) * n64;
        let gather_words = u64::from(out_dim.max(2 * n_terms).max(1)) * n64;
        for (what, bytes) in [
            ("state", state_bytes),
            ("out rows", 4 * u64::from(out_dim) * n64),
            ("gather", 4 * gather_words),
        ] {
            if bytes > max_bind {
                return Err(BatchError::InvalidConfig(format!(
                    "device task {what} buffer of {bytes} bytes exceeds the device limit of {max_bind}"
                )));
            }
        }

        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("orb-lab-gpu task"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(module_source())),
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(BatchError::Device(format!("task shader module: {e}")));
        }

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label: &str, bytes: u64| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("task uniforms"),
            size: std::mem::size_of::<TaskUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_words = spec.encode();
        let table = buffer("task table", 4 * table_words.len() as u64);
        ctx.queue
            .write_buffer(&table, 0, bytemuck::cast_slice(&table_words));
        let state = buffer("task state", state_bytes);
        let out = buffer("task out", 4 * u64::from(out_dim) * n64);
        let pact = buffer("task policy actions", 4 * u64::from(POLICY_ACT_DIM) * n64);
        let ids = buffer("task ids", 8 * n64);
        let gather = buffer("task gather", 4 * gather_words);
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("task staging"),
            size: 4 * gather_words,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        entries.extend(
            STORAGE
                .iter()
                .map(|&(binding, read_only)| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }),
        );
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("orb-lab-gpu task"),
            entries: &entries,
        });
        let bound = [
            (0, &uniform),
            (1, h.obs),
            (2, &table),
            (3, &state),
            (4, &out),
            (5, &pact),
            (6, h.act),
            (7, &ids),
            (8, &gather),
        ];
        let bind_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("orb-lab-gpu task"),
            layout: &bgl,
            entries: &bound
                .iter()
                .map(|&(binding, buf)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("orb-lab-gpu task"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let p = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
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
        let pipes = Pipelines {
            action: pipeline("action_kernel")?,
            task: pipeline("task_kernel")?,
            reset: pipeline("task_reset_kernel")?,
            gather_rows: pipeline("gather_rows_kernel")?,
            gather_sums: pipeline("gather_sums_kernel")?,
        };
        Ok(DeviceTask {
            spec: spec.clone(),
            n,
            out_dim,
            n_terms,
            device: d.clone(),
            queue: ctx.queue.clone(),
            uniform,
            table,
            state,
            out,
            pact,
            ids,
            gather,
            staging,
            bind_group,
            pipes,
        })
    }

    pub fn spec(&self) -> &DeviceTaskSpec {
        &self.spec
    }

    fn write_uniforms(&self, n_rows: u32) {
        let u = TaskUniforms {
            n_envs: self.n,
            n_rows,
            pad0: 0,
            pad1: 0,
        };
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    fn upload_ids(&self, ids: &[u32], latency: Option<&[u32]>) {
        let words: Vec<u32> = ids
            .iter()
            .enumerate()
            .flat_map(|(i, &id)| [id, latency.map_or(0, |l| l[i])])
            .collect();
        if !words.is_empty() {
            self.queue
                .write_buffer(&self.ids, 0, bytemuck::cast_slice(&words));
        }
    }

    /// Encodes one compute pass of `pipelines` over `items` threads each,
    /// timed under `label`.
    fn pass(
        &self,
        gpu: &mut GpuBackend,
        enc: &mut wgpu::CommandEncoder,
        pipelines: &[&wgpu::ComputePipeline],
        items: u32,
        label: &'static str,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: gpu.time_pass(label),
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        for p in pipelines {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(items.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("device task"),
            })
    }

    fn check_device(gpu: &GpuBackend) -> Result<(), BatchError> {
        match gpu.context().take_error() {
            Some(e) => Err(BatchError::Device(e)),
            None => Ok(()),
        }
    }

    /// Submits `enc` after copying `words` words of `src` into the staging
    /// buffer, then maps it and hands the words to `f`.
    fn submit_and_read(
        &self,
        gpu: &mut GpuBackend,
        mut enc: wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        words: u64,
        f: impl FnOnce(&[u32]),
    ) -> Result<(), BatchError> {
        let bytes = 4 * words;
        if bytes > 0 {
            enc.copy_buffer_to_buffer(src, 0, &self.staging, 0, bytes);
        }
        self.queue.submit([enc.finish()]);
        Self::check_device(gpu)?;
        gpu.collect_pass_times()?;
        if bytes == 0 {
            return Ok(());
        }
        let slice = self.staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let polled = self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| BatchError::Device(e.to_string()));
        Self::check_device(gpu)?;
        polled?;
        rx.recv()
            .map_err(|_| BatchError::Readback("map_async callback not called".into()))?
            .map_err(|e| BatchError::Readback(e.to_string()))?;
        {
            let view = slice
                .get_mapped_range()
                .map_err(|e| BatchError::Readback(e.to_string()))?;
            let w: Vec<u32> = view
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            f(&w);
        }
        self.staging.unmap();
        Ok(())
    }

    /// Runs the action kernel on `policy_actions` (`[N][4]`) in its own
    /// submit and marks the sim actions pending.
    fn apply_actions(
        &self,
        gpu: &mut GpuBackend,
        policy_actions: &[f32],
    ) -> Result<(), BatchError> {
        check_len(
            "policy actions",
            self.n as usize * POLICY_ACT_DIM as usize,
            policy_actions.len(),
        )?;
        self.write_uniforms(self.n);
        self.queue
            .write_buffer(&self.pact, 0, bytemuck::cast_slice(policy_actions));
        let mut enc = self.encoder();
        self.pass(gpu, &mut enc, &[&self.pipes.action], self.n, "actions");
        self.queue.submit([enc.finish()]);
        Self::check_device(gpu)?;
        gpu.mark_actions_pending();
        Ok(())
    }

    /// The task kernel over every env, then one readback of the out rows.
    fn evaluate(&self, gpu: &mut GpuBackend, rows: &mut [u32]) -> Result<(), BatchError> {
        self.write_uniforms(self.n);
        let mut enc = self.encoder();
        self.pass(gpu, &mut enc, &[&self.pipes.task], self.n, "task");
        let words = u64::from(self.n) * u64::from(self.out_dim);
        self.submit_and_read(gpu, enc, &self.out, words, |w| rows.copy_from_slice(w))
    }

    fn check_rows(&self, k: usize, rows: &[u32]) -> Result<(), BatchError> {
        check_len("rows", k * self.out_dim as usize, rows.len())
    }

    /// Actions, physics (`decimation` ticks), task kernel, readback.
    pub fn step(
        &self,
        gpu: &mut GpuBackend,
        policy_actions: &[f32],
        decimation: u32,
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        self.check_rows(self.n as usize, rows)?;
        self.apply_actions(gpu, policy_actions)?;
        gpu.step(decimation)?;
        self.evaluate(gpu, rows)
    }

    /// The reset kernel over `ids` (with their latencies), then the gathered
    /// out rows of `ids`.
    fn reset_rows(
        &self,
        gpu: &mut GpuBackend,
        ids: &[u32],
        latency: &[u32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        let k = ids.len() as u32;
        self.write_uniforms(k);
        self.upload_ids(ids, Some(latency));
        let mut enc = self.encoder();
        self.pass(
            gpu,
            &mut enc,
            &[&self.pipes.reset, &self.pipes.gather_rows],
            k,
            "task",
        );
        let words = u64::from(k) * u64::from(self.out_dim);
        self.submit_and_read(gpu, enc, &self.gather, words, |w| rows.copy_from_slice(w))
    }

    /// `reset_indexed`, then the task reset of `ids` and their rows.
    pub fn reset(
        &self,
        gpu: &mut GpuBackend,
        ids: &[u32],
        inits: &[EnvInit],
        latency: &[u32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        check_len("inits", ids.len(), inits.len())?;
        check_len("latency_steps", ids.len(), latency.len())?;
        self.check_rows(ids.len(), rows)?;
        if ids.is_empty() {
            return Ok(());
        }
        gpu.reset_indexed(ids, inits)?;
        self.reset_rows(gpu, ids, latency, rows)
    }

    /// The compensated episode sums `hi + lo` of `ids`, `[k][n_terms]`.
    pub fn episode_sums(
        &self,
        gpu: &mut GpuBackend,
        ids: &[u32],
        sums: &mut [f64],
    ) -> Result<(), BatchError> {
        let nt = self.n_terms as usize;
        check_len("sums", ids.len() * nt, sums.len())?;
        check_ids(ids, self.n)?;
        if ids.is_empty() || nt == 0 {
            return Ok(());
        }
        let k = ids.len() as u32;
        self.write_uniforms(k);
        self.upload_ids(ids, None);
        let mut enc = self.encoder();
        self.pass(gpu, &mut enc, &[&self.pipes.gather_sums], k, "task");
        let words = 2 * u64::from(k) * u64::from(self.n_terms);
        self.submit_and_read(gpu, enc, &self.gather, words, |w| {
            for (s, pair) in sums.iter_mut().zip(w.as_chunks::<2>().0) {
                *s = f64::from(f32::from_bits(pair[0])) + f64::from(f32::from_bits(pair[1]));
            }
        })
    }

    /// Writes synthetic `[N][OBS_DIM]` / `[N][SIG_DIM]` rows into the
    /// backend's output buffer.
    fn write_synthetic(
        &self,
        gpu: &GpuBackend,
        raw: &[f32],
        sig: &[f32],
    ) -> Result<(), BatchError> {
        let n = self.n as usize;
        let (od, sd) = (OBS_DIM as usize, SIG_DIM as usize);
        check_len("raw", n * od, raw.len())?;
        check_len("sig", n * sd, sig.len())?;
        let mut words = Vec::with_capacity(n * OUT_DIM as usize);
        for (o, s) in raw.chunks_exact(od).zip(sig.chunks_exact(sd)) {
            words.extend(o.iter().chain(s).map(|v| v.to_bits()));
        }
        self.queue
            .write_buffer(gpu.handles().obs, 0, bytemuck::cast_slice(&words));
        Ok(())
    }

    /// Test hook: synthetic rows, then the action and task kernels (no
    /// physics) and the out rows.
    pub fn debug_eval(
        &self,
        gpu: &mut GpuBackend,
        raw: &[f32],
        sig: &[f32],
        policy_actions: &[f32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        self.check_rows(self.n as usize, rows)?;
        self.write_synthetic(gpu, raw, sig)?;
        self.apply_actions(gpu, policy_actions)?;
        self.evaluate(gpu, rows)
    }

    /// Test hook: synthetic rows, then the task reset of every env with
    /// `latency` (`[N]`) and the out rows.
    pub fn debug_reset(
        &self,
        gpu: &mut GpuBackend,
        raw: &[f32],
        sig: &[f32],
        latency: &[u32],
        rows: &mut [u32],
    ) -> Result<(), BatchError> {
        check_len("latency_steps", self.n as usize, latency.len())?;
        self.check_rows(self.n as usize, rows)?;
        self.write_synthetic(gpu, raw, sig)?;
        let ids: Vec<u32> = (0..self.n).collect();
        self.reset_rows(gpu, &ids, latency, rows)
    }

    /// Test hook: the sim action buffer, `[N][ACT_DIM]`.
    pub fn debug_read_actions(&self, gpu: &GpuBackend) -> Result<Vec<f32>, BatchError> {
        let h = gpu.handles();
        let bytes = 4 * u64::from(ACT_DIM) * u64::from(self.n);
        let b = h.ctx.read_buffer(h.act, 0, bytes)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_entry_point_is_a_compute_fn() {
        let src = module_source();
        for name in TASK_ENTRY_POINTS {
            let n = src
                .split("@compute @workgroup_size(64)")
                .skip(1)
                .filter(|rest| rest.trim_start().starts_with(&format!("fn {name}(")))
                .count();
            assert_eq!(n, 1, "{name}");
        }
    }
}
