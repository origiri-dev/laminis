// Shader-based layer blending for 256x256 tiles, on working values (`color.wgsl`, `blend.wgsl`).
// Supports 14 W3C Compositing & Blending modes, live stroke preview (Normal / Erase /
// Alpha Lock Source-Atop, `stroke.wgsl`), and GPU clipping masks (`t_clip_mask`).

struct TileBlendUniforms {
    opacity: f32,
    blend_mode: u32,
    scratch_mode: u32, // 0 = none, 1 = normal, 2 = erase, 3 = normal + alpha_lock, 4 = in place of the layer
    flags: u32,        // bit 0: has_clip_mask, bit 1: solid_src, bit 2: has_mask, bit 3: scratch is on the mask
    solid_color: vec4<f32>,
    scratch_opacity: f32,  // of the whole live stroke
    scratch_wet_edge: f32, // of the whole live stroke
    hidden: f32,           // by the layer's mask, where that is one value
};

@group(0) @binding(0) var<uniform> u_blend: TileBlendUniforms;
@group(0) @binding(1) var t_dst: texture_2d<f32>;
@group(0) @binding(2) var t_src: texture_2d<f32>;
@group(0) @binding(3) var t_scratch: texture_2d<f32>;
@group(0) @binding(4) var s_tile: sampler;
@group(0) @binding(5) var t_clip_mask: texture_2d<f32>;
@group(0) @binding(6) var t_mask: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = uvs[vid];
    var out: VertexOutput;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dst = textureSample(t_dst, s_tile, in.uv);
    var src = textureSample(t_src, s_tile, in.uv);
    if ((u_blend.flags & 2u) != 0u) {
        src = u_blend.solid_color;
    }
    let sc = stroke_paint(
        textureSample(t_scratch, s_tile, in.uv),
        u_blend.scratch_opacity,
        u_blend.scratch_wet_edge,
    );
    let clip_sample = textureSample(t_clip_mask, s_tile, in.uv);

    // How much the layer's mask hides, as the stroke leaves it
    var hidden = u_blend.hidden;
    let sampled_mask = textureSample(t_mask, s_tile, in.uv).a;
    if ((u_blend.flags & 4u) != 0u) {
        hidden = sampled_mask;
    }
    let on_mask = (u_blend.flags & 8u) != 0u;
    if (on_mask) {
        if (u_blend.scratch_mode == 1u) {
            hidden = sc.a + hidden * (1.0 - sc.a);
        } else if (u_blend.scratch_mode == 2u) {
            hidden = hidden * (1.0 - sc.a);
        } else if (u_blend.scratch_mode == 4u) {
            hidden = sc.a + hidden * (1.0 - u_blend.scratch_opacity);
        }
    } else if (u_blend.scratch_mode == 1u) {
        // Normal live stroke preview (Source-Over)
        src = sc + src * (1.0 - clamp(sc.a, 0.0, 1.0));
    } else if (u_blend.scratch_mode == 2u) {
        // True Erase live preview (Destination-Out)
        src = src * (1.0 - clamp(sc.a, 0.0, 1.0));
    } else if (u_blend.scratch_mode == 3u) {
        // Alpha Lock live preview (Source-Atop: preserves src.a strictly)
        let base_a = clamp(src.a, 0.0, 1.0);
        let sc_a = clamp(sc.a, 0.0, 1.0);
        src = vec4<f32>(sc.rgb * base_a + src.rgb * (1.0 - sc_a), base_a);
    } else if (u_blend.scratch_mode == 4u) {
        // Smeared or blurred pixels in place of the layer's
        src = sc + src * (1.0 - u_blend.scratch_opacity);
    }

    // Premultiplied opacity scaling
    src = src * u_blend.opacity * (1.0 - clamp(hidden, 0.0, 1.0));

    // Clip to below: modulate premultiplied src by clipping base alpha
    if ((u_blend.flags & 1u) != 0u) {
        let mask_a = clamp(clip_sample.a, 0.0, 1.0);
        src = src * mask_a;
    }

    return composite(u_blend.blend_mode, src, dst);
}
