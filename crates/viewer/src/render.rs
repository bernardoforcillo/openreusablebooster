//! Minimal wgpu scene renderer (Decision 7): one pipeline for meshes (lit
//! or unlit) and two for 1-pixel lines, one depth-tested and one without
//! depth test (the grid, over the ground layer, and the overlay, last over
//! everything).
//!
//! Per-frame uniform in group 0 (shared by both shaders); per-draw uniforms
//! in group 1, in a single buffer addressed with a dynamic offset (stride
//! `DRAW_STRIDE`).

use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::mesh::{
    Mesh, Vertex, booster_mesh, fin_mesh, ground_mesh, leg_mesh, pad_mesh, plume_mesh,
    rcs_puff_mesh,
};
use crate::palette::{AMBIENT, LIGHT_DIR, SKY};
use crate::scene::{LineVertex, MeshKind, SceneFrame};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::mem::size_of;
use wgpu::util::DeviceExt;

/// Maximum number of meshes drawn in a frame; any extra ones are ignored.
pub const MAX_DRAWS: usize = 32;
/// Stride between per-draw uniforms (a multiple of the minimum dynamic
/// offset alignment, which wgpu caps at 256).
const DRAW_STRIDE: u64 = 256;
/// Size of the per-draw uniform buffer.
const DRAW_BUFFER_SIZE: u64 = 8192;
const _: () = assert!(MAX_DRAWS as u64 * DRAW_STRIDE <= DRAW_BUFFER_SIZE);

/// Rectangle of the target the scene is drawn into, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Where to draw: colour view, its size in pixels and the viewport.
pub struct SceneTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub size_px: [u32; 2],
    pub viewport: Viewport,
}

/// Per-frame uniform, matching the `FrameUniform` struct in `mesh.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 3],
    ambient: f32,
}

/// Per-draw uniform, matching the `DrawUniform` struct in `mesh.wgsl`
/// (WGSL size 96 bytes: the vec4 `tint` is aligned to 16).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DrawUniform {
    model: [[f32; 4]; 4],
    unlit: u32,
    _pad: [u32; 3],
    tint: [f32; 4],
}

const _: () = assert!(size_of::<FrameUniform>() == 80);
const _: () = assert!(size_of::<DrawUniform>() == 96);

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn new(device: &wgpu::Device, mesh: &Mesh, label: &str) -> GpuMesh {
        GpuMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: mesh.indices.len() as u32,
        }
    }
}

/// Smallest line vertex buffer allocated.
const MIN_LINE_BUFFER_BYTES: u64 = 4096;

/// Vertex buffer for a line list, grown (to a power of two) when a frame
/// needs more room than it has.
struct LineBuffer {
    label: &'static str,
    buffer: Option<wgpu::Buffer>,
    count: u32,
}

impl LineBuffer {
    fn new(label: &'static str) -> LineBuffer {
        LineBuffer {
            label,
            buffer: None,
            count: 0,
        }
    }

    /// Copies `vertices` to the GPU (effective at the next submit).
    fn upload(&mut self, gpu: &Gpu, vertices: &[LineVertex]) {
        // A line list needs an even count; `u32` bounds the draw range.
        let n = vertices.len().min(u32::MAX as usize) & !1;
        self.count = n as u32;
        if n == 0 {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&vertices[..n]);
        let needed = bytes.len() as u64;
        if self.buffer.as_ref().is_none_or(|b| b.size() < needed) {
            self.buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: needed.next_power_of_two().max(MIN_LINE_BUFFER_BYTES),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.buffer {
            gpu.queue.write_buffer(buffer, 0, bytes);
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let (Some(buffer), true) = (&self.buffer, self.count > 0) {
            let bytes = u64::from(self.count) * size_of::<LineVertex>() as u64;
            pass.set_vertex_buffer(0, buffer.slice(..bytes));
            pass.draw(0..self.count, 0..1);
        }
    }
}

/// Draws a `SceneFrame` into a colour target.
pub struct SceneRenderer {
    pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    grid: LineBuffer,
    lines: LineBuffer,
    overlay: LineBuffer,
    frame_buf: wgpu::Buffer,
    frame_bind: wgpu::BindGroup,
    draw_buf: wgpu::Buffer,
    draw_bind: wgpu::BindGroup,
    booster: GpuMesh,
    ground: GpuMesh,
    pad: GpuMesh,
    plume: GpuMesh,
    leg: GpuMesh,
    fin: GpuMesh,
    rcs_puff: GpuMesh,
    depth: Option<(wgpu::TextureView, [u32; 2])>,
}

/// Pipeline for `line.wgsl` (`LineList`) with the given depth state. Both
/// line pipelines declare the depth format: they draw in the same pass as
/// the meshes, with the depth attachment bound, and a pipeline without one
/// would be rejected as incompatible.
fn line_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    color_format: wgpu::TextureFormat,
    label: &str,
    depth_test: bool,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("line.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/line.wgsl").into()),
    });
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
    let (write, compare) = if depth_test {
        (true, wgpu::CompareFunction::Greater)
    } else {
        (false, wgpu::CompareFunction::Always)
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<LineVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn uniform_layout(
    device: &wgpu::Device,
    label: &str,
    dynamic: bool,
    size: usize,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: wgpu::BufferSize::new(size as u64),
            },
            count: None,
        }],
    })
}

impl SceneRenderer {
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> SceneRenderer {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mesh.wgsl").into()),
        });
        let frame_layout = uniform_layout(device, "frame", false, size_of::<FrameUniform>());
        let draw_layout = uniform_layout(device, "draw", true, size_of::<DrawUniform>());
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh"),
            bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout)],
            immediate_size: 0,
        });
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line"),
            bind_group_layouts: &[Some(&frame_layout)],
            immediate_size: 0,
        });
        let line_pipeline_depth = line_pipeline(device, &line_layout, color_format, "line", true);
        let overlay_pipeline = line_pipeline(device, &line_layout, color_format, "overlay", false);

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let draw_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw"),
            size: DRAW_BUFFER_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Bind a single DrawUniform: binding the whole buffer would make the
        // dynamic offset of every draw after the first overrun the buffer.
        let draw_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw"),
            layout: &draw_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<DrawUniform>() as u64),
                }),
            }],
        });

        SceneRenderer {
            pipeline,
            line_pipeline: line_pipeline_depth,
            overlay_pipeline,
            grid: LineBuffer::new("grid"),
            lines: LineBuffer::new("lines"),
            overlay: LineBuffer::new("overlay"),
            frame_buf,
            frame_bind,
            draw_buf,
            draw_bind,
            booster: GpuMesh::new(device, &booster_mesh(), "booster"),
            ground: GpuMesh::new(device, &ground_mesh(), "ground"),
            pad: GpuMesh::new(device, &pad_mesh(), "pad"),
            plume: GpuMesh::new(device, &plume_mesh(), "plume"),
            leg: GpuMesh::new(device, &leg_mesh(), "leg"),
            fin: GpuMesh::new(device, &fin_mesh(), "fin"),
            rcs_puff: GpuMesh::new(device, &rcs_puff_mesh(), "rcs_puff"),
            depth: None,
        }
    }

    fn mesh(&self, kind: MeshKind) -> &GpuMesh {
        match kind {
            MeshKind::Booster => &self.booster,
            MeshKind::Ground => &self.ground,
            MeshKind::Pad => &self.pad,
            MeshKind::Plume => &self.plume,
            MeshKind::Leg => &self.leg,
            MeshKind::GridFin => &self.fin,
            MeshKind::RcsPuff => &self.rcs_puff,
        }
    }

    /// Depth view as large as the target (recreated when the size changes).
    fn depth_view(&mut self, gpu: &Gpu, size_px: [u32; 2]) -> wgpu::TextureView {
        match &self.depth {
            Some((view, size)) if *size == size_px => view.clone(),
            _ => {
                let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("depth"),
                    size: wgpu::Extent3d {
                        width: size_px[0].max(1),
                        height: size_px[1].max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: DEPTH_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                self.depth = Some((view.clone(), size_px));
                view
            }
        }
    }

    /// Records the scene pass into `encoder`: clears the whole target to
    /// `SKY` (depth to 0) and, if the viewport is at least 1 pixel wide and
    /// tall, draws the ground layer, the grid over it, the other meshes,
    /// the depth-tested lines and finally the overlay lines (Decision 13).
    ///
    /// Uniforms are written with `queue.write_buffer`, which takes effect at
    /// the next `submit`, so call this at most once per submit.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: SceneTarget<'_>,
        frame: &SceneFrame,
    ) {
        let depth = self.depth_view(gpu, target.size_px);
        let viewport = clamp_viewport(target.viewport, target.size_px);

        let draws = &frame.draws[..frame.draws.len().min(MAX_DRAWS)];
        if viewport.is_some() {
            let light = Vec3::from_array(LIGHT_DIR).normalize();
            let uniform = FrameUniform {
                view_proj: frame.view.view_proj.to_cols_array_2d(),
                light_dir: light.to_array(),
                ambient: AMBIENT,
            };
            gpu.queue
                .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&uniform));
            let mut bytes = vec![0u8; draws.len() * DRAW_STRIDE as usize];
            for (i, d) in draws.iter().enumerate() {
                let u = DrawUniform {
                    model: d.model.to_cols_array_2d(),
                    unlit: u32::from(d.unlit),
                    _pad: [0; 3],
                    tint: d.tint,
                };
                let at = i * DRAW_STRIDE as usize;
                bytes[at..at + size_of::<DrawUniform>()].copy_from_slice(bytemuck::bytes_of(&u));
            }
            if !bytes.is_empty() {
                gpu.queue.write_buffer(&self.draw_buf, 0, &bytes);
            }
            self.grid.upload(gpu, &frame.grid);
            self.lines.upload(gpu, &frame.lines);
            self.overlay.upload(gpu, &frame.overlay);
        }

        let [r, g, b, a] = SKY.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let Some(vp) = viewport else { return };
        pass.set_viewport(vp.x, vp.y, vp.w, vp.h, 0.0, 1.0);
        pass.set_bind_group(0, &self.frame_bind, &[]);
        for ground_layer in [true, false] {
            pass.set_pipeline(&self.pipeline);
            for (i, d) in draws.iter().enumerate() {
                if d.mesh.is_ground_layer() != ground_layer {
                    continue;
                }
                let mesh = self.mesh(d.mesh);
                pass.set_bind_group(1, &self.draw_bind, &[(i as u64 * DRAW_STRIDE) as u32]);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
            if ground_layer {
                pass.set_pipeline(&self.overlay_pipeline);
                self.grid.draw(&mut pass);
            }
        }
        pass.set_pipeline(&self.line_pipeline);
        self.lines.draw(&mut pass);
        pass.set_pipeline(&self.overlay_pipeline);
        self.overlay.draw(&mut pass);
    }
}

/// Viewport clamped to the target; `None` if the requested or the clamped
/// one is narrower or shorter than 1 pixel (or not finite).
fn clamp_viewport(vp: Viewport, size_px: [u32; 2]) -> Option<Viewport> {
    let ok = |v: f32| v.is_finite();
    if !(ok(vp.x) && ok(vp.y) && ok(vp.w) && ok(vp.h)) || vp.w < 1.0 || vp.h < 1.0 {
        return None;
    }
    let x0 = vp.x.max(0.0);
    let y0 = vp.y.max(0.0);
    let x1 = (vp.x + vp.w).min(size_px[0] as f32);
    let y1 = (vp.y + vp.h).min(size_px[1] as f32);
    if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
        return None;
    }
    Some(Viewport {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(x: f32, y: f32, w: f32, h: f32) -> Viewport {
        Viewport { x, y, w, h }
    }

    #[test]
    fn viewport_is_clamped_or_skipped() {
        let size = [320, 240];
        assert_eq!(
            clamp_viewport(vp(0.0, 0.0, 320.0, 240.0), size),
            Some(vp(0.0, 0.0, 320.0, 240.0))
        );
        assert_eq!(
            clamp_viewport(vp(-10.0, 200.0, 100.0, 100.0), size),
            Some(vp(0.0, 200.0, 90.0, 40.0))
        );
        for bad in [
            vp(0.0, 0.0, 0.5, 240.0),
            vp(0.0, 0.0, 320.0, -3.0),
            vp(400.0, 0.0, 100.0, 100.0),
            vp(0.0, 0.0, f32::NAN, 10.0),
        ] {
            assert_eq!(clamp_viewport(bad, size), None, "{bad:?}");
        }
    }
}
