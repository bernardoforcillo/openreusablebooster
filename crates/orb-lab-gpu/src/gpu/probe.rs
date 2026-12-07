//! Probe runner: dispatches one `probe_*` entry point over a flat u32 input
//! and reads its u32 output back, so a test can compare a single WGSL
//! function with its f64 CPU twin.
//!
//! Probe kernels bind only `{5 tab, 9 probe_in, 10 probe_out, 11 PU}`, use
//! `@workgroup_size(64)`, return when `gid.x >= PU.n_items`, read a fixed
//! input stride and write `out_stride` u32 per item.

use super::context::GpuContext;
use super::shader::create_module;
use crate::config::BatchConfig;
use crate::error::BatchError;
use crate::layout::WORKGROUP_SIZE;
use crate::tables::pack_tables;
use wgpu::util::DeviceExt;

/// Uniforms of the probe kernels (`ProbeUniforms` in `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ProbeUniforms {
    n_items: u32,
    out_stride: u32,
    pad0: u32,
    pad1: u32,
}

pub struct ProbeRunner {
    module: wgpu::ShaderModule,
    tab: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

impl ProbeRunner {
    /// Packs the tables of `cfg` and compiles the module once.
    pub fn new(ctx: &GpuContext, cfg: &BatchConfig) -> Result<ProbeRunner, BatchError> {
        let (tab, t) = pack_tables(cfg)?;
        let module = create_module(ctx, &t)?;
        let d = &ctx.device;
        let tab = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe tab"),
            contents: bytemuck::cast_slice(&tab),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe"),
            entries: &[
                storage(5, true),
                storage(9, true),
                storage(10, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        if let Some(e) = ctx.take_error() {
            return Err(BatchError::Device(e));
        }
        Ok(ProbeRunner {
            module,
            tab,
            bgl,
            layout,
        })
    }

    /// Runs `entry` on `n_items` items and returns `n_items * out_stride`
    /// u32. `input` holds every item's input, at the kernel's fixed stride.
    pub fn run(
        &self,
        ctx: &GpuContext,
        entry: &str,
        input: &[u32],
        n_items: u32,
        out_stride: u32,
    ) -> Result<Vec<u32>, BatchError> {
        let out_len = u64::from(n_items) * u64::from(out_stride);
        if out_len == 0 {
            return Ok(Vec::new());
        }
        let groups = n_items.div_ceil(WORKGROUP_SIZE);
        let max_groups = ctx.device.limits().max_compute_workgroups_per_dimension;
        if groups > max_groups {
            return Err(BatchError::InvalidConfig(format!(
                "probe {entry}: {n_items} items need {groups} workgroups, the device allows {max_groups}"
            )));
        }
        let d = &ctx.device;

        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&self.layout),
            module: &self.module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(BatchError::Device(format!("pipeline {entry}: {e}")));
        }

        // A binding cannot be empty: pad the input to at least one word.
        let mut words = input.to_vec();
        if words.is_empty() {
            words.push(0);
        }
        let inp = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe_in"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = out_len * 4;
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pu = ProbeUniforms {
            n_items,
            out_stride,
            pad0: 0,
            pad1: 0,
        };
        let uni = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe uniforms"),
            contents: bytemuck::bytes_of(&pu),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.tab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: inp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: uni.as_entire_binding(),
                },
            ],
        });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("probe"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        ctx.queue.submit([enc.finish()]);
        let bytes = ctx.read_buffer(&out, 0, out_bytes)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
