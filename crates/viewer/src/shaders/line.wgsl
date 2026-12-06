// Unlit 1-pixel lines, positions relative to the eye.
// Colours are linear: the sRGB target converts on output.

// Same layout as `FrameUniform` in `mesh.wgsl` (shared bind group 0);
// only `view_proj` is used here.
struct FrameUniform {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    ambient: f32,
};

@group(0) @binding(0) var<uniform> u_frame: FrameUniform;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip = u_frame.view_proj * vec4<f32>(v.pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(frag: VertexOut) -> @location(0) vec4<f32> {
    return frag.color;
}
