struct TileDabUniforms {
    tile_origin: vec2<f32>,
    tile_size: vec2<f32>,
    canvas_size: vec2<f32>,
    sel_active: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u_tile: TileDabUniforms;
@group(0) @binding(1) var t_tips: texture_2d_array<f32>;
@group(0) @binding(2) var s_tip: sampler;
@group(0) @binding(3) var t_grains: texture_2d_array<f32>;
@group(0) @binding(4) var s_grain: sampler;
@group(0) @binding(5) var t_sel_mask: texture_2d<f32>;
@group(0) @binding(6) var s_sel: sampler;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    // Instance attributes (60 bytes)
    @location(0) inst_pos: vec2<f32>,
    @location(1) inst_radius: f32,
    @location(2) inst_hardness: f32,
    @location(3) inst_color: vec4<f32>,
    @location(4) inst_rotation: f32,
    @location(5) inst_tip_mode: f32,
    @location(6) inst_aspect_ratio: f32,
    @location(7) inst_grain_scale: f32,
    @location(8) inst_grain_depth: f32,
    @location(9) inst_tip_tex_index: f32,
    @location(10) inst_grain_tex_index: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) hardness: f32,
    @location(3) @interpolate(flat) tip_mode: f32,
    @location(4) @interpolate(flat) aspect_ratio: f32,
    @location(5) @interpolate(flat) grain_scale: f32,
    @location(6) world_pixel: vec2<f32>,
    @location(7) @interpolate(flat) grain_depth: f32,
    @location(8) @interpolate(flat) tip_tex_index: f32,
    @location(9) @interpolate(flat) grain_tex_index: f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var quad_uv = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let uv = quad_uv[in.vertex_index];

    let aspect = max(in.inst_aspect_ratio, 0.2);
    let local_pt = vec2<f32>(uv.x * aspect, uv.y);

    let cos_r = cos(in.inst_rotation);
    let sin_r = sin(in.inst_rotation);
    let rotated = vec2<f32>(
        local_pt.x * cos_r - local_pt.y * sin_r,
        local_pt.x * sin_r + local_pt.y * cos_r,
    );

    let pixel_pos = in.inst_pos + rotated * in.inst_radius;
    let tile_local = pixel_pos - u_tile.tile_origin;

    // Convert tile-local pixel coordinates (0..256, Y-down) to NDC [-1..1, -1..1, Y-up]
    let ndc_x = (tile_local.x / u_tile.tile_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (tile_local.y / u_tile.tile_size.y) * 2.0;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = uv;
    out.color = in.inst_color;
    out.hardness = in.inst_hardness;
    out.tip_mode = in.inst_tip_mode;
    out.aspect_ratio = aspect;
    out.grain_scale = in.inst_grain_scale;
    out.world_pixel = pixel_pos;
    out.grain_depth = in.inst_grain_depth;
    out.tip_tex_index = in.inst_tip_tex_index;
    out.grain_tex_index = in.inst_grain_tex_index;
    return out;
}

fn hash2(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let dot_val = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * dot_val);
}

fn paper_tooth(coord: vec2<f32>, scale: f32) -> f32 {
    let p = coord * scale;
    let n1 = hash2(floor(p));
    let n2 = hash2(floor(p * 2.13 + vec2<f32>(17.1, 31.7)));
    let n3 = hash2(floor(p * 4.37 + vec2<f32>(53.3, 11.9)));
    return n1 * 0.5 + n2 * 0.35 + n3 * 0.15;
}

// How much of the dab there is at a pixel: its tip, the paper's grain and the
// selection.
fn dab_mask(in: VertexOutput) -> f32 {
    let dist = length(in.uv);
    // Every texture is sampled before anything depends on the pixel
    let tip_uv = in.uv * 0.5 + vec2<f32>(0.5, 0.5);
    let tip_layer = max(i32(round(in.tip_tex_index)), 0);
    let sampled_tip = textureSample(t_tips, s_tip, tip_uv, tip_layer).r;

    let grain_uv = fract(in.world_pixel * max(in.grain_scale, 0.1) / 256.0);
    let grain_layer = max(i32(round(in.grain_tex_index)), 0);
    let sampled_grain = textureSample(t_grains, s_grain, grain_uv, grain_layer).r;

    let sel_uv = clamp(in.world_pixel / max(u_tile.canvas_size, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
    let sampled_sel = textureSample(t_sel_mask, s_sel, sel_uv).r;

    var alpha = 1.0;
    if (in.tip_tex_index >= -0.5) {
        let gamma = mix(1.6, 0.65, clamp(in.hardness, 0.0, 1.0));
        alpha = pow(clamp(sampled_tip, 0.0, 1.0), gamma);
    } else {
        if (dist > 1.0) {
            return 0.0;
        }
        if (in.tip_mode > 1.5 && in.tip_mode < 2.5) {
            alpha = exp(-3.0 * dist * dist);
        } else {
            let edge = clamp(in.hardness * 0.999, 0.0, 0.999);
            alpha = 1.0 - smoothstep(edge, 1.0, dist);
        }
    }

    if (in.grain_depth > 0.01) {
        if (in.grain_tex_index >= -0.5) {
            let modulation = mix(1.0, sampled_grain * 1.25, clamp(in.grain_depth, 0.0, 1.0));
            alpha *= modulation;
        } else {
            let tooth = paper_tooth(in.world_pixel, in.grain_scale * 0.25);
            let grain_mod = smoothstep(0.1, 0.9, tooth);
            let modulation = mix(1.0, grain_mod * 1.3, clamp(in.grain_depth, 0.0, 1.0));
            alpha *= modulation;
        }
    }

    // Clip strokes strictly to the active selection mask
    if (u_tile.sel_active > 0.5) {
        alpha *= sampled_sel;
    }

    return alpha;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let final_alpha = clamp(in.color.a * dab_mask(in), 0.0, 1.0);
    if (final_alpha <= 1e-5) {
        discard;
    }

    return vec4<f32>(from_srgb(in.color.rgb) * final_alpha, final_alpha);
}

// Smear and blur: what is on the layer around the dab, on working values.
struct RetouchUniforms {
    patch_origin: vec2<f32>,
    patch_extent: vec2<f32>,
    offset: vec2<f32>, // where a smear gets its pixels from, seen from the dab
    blur_radius: f32,  // 0 for a smear
    alpha_lock: f32,
};

@group(1) @binding(0) var<uniform> u_retouch: RetouchUniforms;
@group(1) @binding(1) var t_patch: texture_2d<f32>;
@group(1) @binding(2) var s_patch: sampler;

// Beyond the edge of the canvas, the pixels at its edge go on.
fn patch_at(p: vec2<f32>) -> vec4<f32> {
    let inside = clamp(p, vec2<f32>(0.5), max(u_retouch.patch_extent - 0.5, vec2<f32>(0.5)));
    return textureSampleLevel(t_patch, s_patch, inside / vec2<f32>(textureDimensions(t_patch)), 0.0);
}

fn blurred(p: vec2<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            let step = vec2<f32>(f32(x), f32(y)) / 3.0;
            let weight = exp(-2.0 * dot(step, step));
            sum += patch_at(p + step * u_retouch.blur_radius) * weight;
            total += weight;
        }
    }
    return sum / total;
}

@fragment
fn fs_retouch(in: VertexOutput) -> @location(0) vec4<f32> {
    let amount = clamp(in.color.a * dab_mask(in), 0.0, 1.0);
    let p = in.world_pixel - u_retouch.patch_origin;
    let below = textureLoad(t_patch, vec2<i32>(floor(p)), 0);
    var moved: vec4<f32>;
    if (u_retouch.blur_radius > 0.0) {
        moved = blurred(p);
    } else {
        moved = patch_at(p + u_retouch.offset);
    }
    if (u_retouch.alpha_lock > 0.5) {
        // Only the color changes, and nothing has none to give
        if (moved.a <= 1e-4) {
            return below;
        }
        moved *= below.a / moved.a;
    }
    return mix(below, moved, amount);
}
