// Lit meshes (or unlit with `unlit`), positions relative to the eye.
// Colours are linear: the sRGB target converts on output.

struct FrameUniform {
    view_proj: mat4x4<f32>,
    // Unit direction towards the light.
    light_dir: vec3<f32>,
    ambient: f32,
};

struct DrawUniform {
    model: mat4x4<f32>,
    unlit: u32,
    // Multiplies the vertex colour (white for everything but the legs).
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_frame: FrameUniform;
@group(1) @binding(0) var<uniform> u_draw: DrawUniform;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip = u_frame.view_proj * u_draw.model * vec4<f32>(v.pos, 1.0);
    // The model is rotation plus scale in x-y: normalizing in the
    // fragment shader is enough.
    out.normal = (u_draw.model * vec4<f32>(v.normal, 0.0)).xyz;
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(frag: VertexOut) -> @location(0) vec4<f32> {
    if (u_draw.unlit != 0u) {
        return frag.color * u_draw.tint;
    }
    let n = normalize(frag.normal);
    let light = u_frame.ambient + (1.0 - u_frame.ambient) * max(dot(n, u_frame.light_dir), 0.0);
    let color = frag.color * u_draw.tint;
    return vec4<f32>(color.rgb * light, color.a);
}
