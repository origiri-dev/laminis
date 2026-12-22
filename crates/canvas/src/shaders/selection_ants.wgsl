// Screen-space animated Marching Ants selection border overlay shader.

struct AntsUniforms {
    canvas_size: vec2<f32>,
    time: f32,
    _pad: f32,
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u_ants: AntsUniforms;
@group(0) @binding(1) var t_mask: texture_2d<f32>;
@group(0) @binding(2) var s_mask: sampler;

struct AntsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ants(@builtin(vertex_index) vid: u32) -> AntsOut {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = uvs[vid];
    let canvas_pt = uv * u_ants.canvas_size;
    var out: AntsOut;
    out.clip_pos = u_ants.view_proj * vec4<f32>(canvas_pt, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_ants(in: AntsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / max(u_ants.canvas_size, vec2<f32>(1.0));
    let c = textureSample(t_mask, s_mask, in.uv).r;
    let l_uv = in.uv - vec2<f32>(texel.x, 0.0);
    let r_uv = in.uv + vec2<f32>(texel.x, 0.0);
    let u_uv = in.uv - vec2<f32>(0.0, texel.y);
    let d_uv = in.uv + vec2<f32>(0.0, texel.y);

    let sl = select(0.0, textureSample(t_mask, s_mask, l_uv).r, l_uv.x >= 0.0);
    let sr = select(0.0, textureSample(t_mask, s_mask, r_uv).r, r_uv.x <= 1.0);
    let su = select(0.0, textureSample(t_mask, s_mask, u_uv).r, u_uv.y >= 0.0);
    let sd = select(0.0, textureSample(t_mask, s_mask, d_uv).r, d_uv.y <= 1.0);

    let inside = c >= 0.5;
    let is_border = inside && (sl < 0.5 || sr < 0.5 || su < 0.5 || sd < 0.5);
    if (!is_border) {
        discard;
    }

    // Crisp screen-pixel diagonal marching ants (zoom-independent dash size)
    let phase = fract((in.clip_pos.x + in.clip_pos.y) / 8.0 - u_ants.time * 2.2);
    let col = select(0.05, 0.98, phase >= 0.5);
    return vec4<f32>(col, col, col, 1.0);
}
