// Canvas presentation shaders:
// 1. `vs_bg` / `fs_bg`: renders the full canvas paper/checkerboard/solid background.
// 2. `vs_tile` / `fs_tile`: composites visible Rgba16Float linear tiles over the background,
//    converting linear -> sRGB with subtle triangular dithering to eliminate 8-bit banding.
// 3. `vs_cursor` / `fs_cursor`: renders a dual-contrast brush cursor ring in screen space.

struct DisplayUniforms {
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    view_proj: mat4x4<f32>,
    // bg_mode: 0 = White paper, 1 = Checkerboard, 2 = Solid color
    bg_color_linear: vec4<f32>,
    bg_mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct TileDrawUniforms {
    tile_origin: vec2<f32>,
    tile_extent: vec2<f32>,
    tile_uv_max: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_disp: DisplayUniforms;
@group(1) @binding(0) var<uniform> u_tile: TileDrawUniforms;
@group(1) @binding(1) var t_tile: texture_2d<f32>;
@group(1) @binding(2) var s_tile: sampler;

fn linear_channel_to_srgb(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return clamped * 12.92;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_channel_to_srgb(rgb.r),
        linear_channel_to_srgb(rgb.g),
        linear_channel_to_srgb(rgb.b),
    );
}

// Triangular-distribution dither in [-0.5/255, +0.5/255] to prevent 8-bit gradient banding.
fn dither_tri(frag_xy: vec2<f32>) -> f32 {
    let n1 = fract(sin(dot(frag_xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let n2 = fract(sin(dot(frag_xy + vec2<f32>(1.7, 3.1), vec2<f32>(39.346, 11.135))) * 43758.5453);
    return (n1 + n2 - 1.0) / 255.0;
}

fn eval_canvas_bg_linear(canvas_pixel: vec2<f32>) -> vec3<f32> {
    if (u_disp.bg_mode == 1u) {
        let check_size = 16.0;
        let check = (floor(canvas_pixel.x / check_size) + floor(canvas_pixel.y / check_size)) % 2.0;
        // sRGB ~0.82 and ~0.95 converted to linear
        return select(vec3<f32>(0.64, 0.64, 0.64), vec3<f32>(0.89, 0.89, 0.89), check == 0.0);
    }
    if (u_disp.bg_mode == 2u) {
        return u_disp.bg_color_linear.rgb;
    }
    // White paper
    return vec3<f32>(1.0, 1.0, 1.0);
}

struct CanvasVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) canvas_pixel: vec2<f32>,
    @location(1) tile_uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> CanvasVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = corners[vid];
    let canvas_pixel = uv * u_disp.canvas_size;

    var out: CanvasVertexOut;
    out.clip_pos = u_disp.view_proj * vec4<f32>(canvas_pixel, 0.0, 1.0);
    out.canvas_pixel = canvas_pixel;
    out.tile_uv = uv;
    return out;
}

@fragment
fn fs_bg(in: CanvasVertexOut) -> @location(0) vec4<f32> {
    let bg_lin = eval_canvas_bg_linear(in.canvas_pixel);
    let srgb = clamp(linear_to_srgb(bg_lin) + dither_tri(in.clip_pos.xy), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, 1.0);
}

@vertex
fn vs_tile(@builtin(vertex_index) vid: u32) -> CanvasVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = corners[vid];
    let canvas_pixel = u_tile.tile_origin + uv * u_tile.tile_extent;

    var out: CanvasVertexOut;
    out.clip_pos = u_disp.view_proj * vec4<f32>(canvas_pixel, 0.0, 1.0);
    out.canvas_pixel = canvas_pixel;
    out.tile_uv = uv * u_tile.tile_uv_max;
    return out;
}

@fragment
fn fs_tile(in: CanvasVertexOut) -> @location(0) vec4<f32> {
    let bg_lin = eval_canvas_bg_linear(in.canvas_pixel);
    let comp = textureSample(t_tile, s_tile, in.tile_uv);

    // Premultiplied linear over opaque background: comp.rgb + bg * (1 - comp.a)
    let linear_final = comp.rgb + bg_lin * (1.0 - clamp(comp.a, 0.0, 1.0));
    let srgb = clamp(linear_to_srgb(linear_final) + dither_tri(in.clip_pos.xy), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, 1.0);
}
