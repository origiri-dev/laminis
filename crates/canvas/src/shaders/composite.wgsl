// Canvas presentation shaders:
// 1. `vs_bg` / `fs_bg`: the checkerboard that shows where nothing is.
// 2. `vs_tile` / `fs_tile`: the composited tiles over the checkerboard, on working
//    values, then converted to sRGB for the screen.

// Whether stored colors are finer than the screen's 8 bits, so rounding them
// would show bands. 8-bit documents are shown exactly.
override dither: bool = false;

struct DisplayUniforms {
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    view_proj: mat4x4<f32>,
    // The two colors of the checkerboard, as working values.
    checker: vec4<f32>,
    checker_other: vec4<f32>,
};

struct TileDrawUniforms {
    tile_origin: vec2<f32>,
    tile_extent: vec2<f32>,
    tile_uv_max: vec2<f32>,
    _pad: vec2<f32>,
    // The color of a tile that is one color; its texture is transparent.
    solid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_disp: DisplayUniforms;
@group(1) @binding(0) var<uniform> u_tile: TileDrawUniforms;
@group(1) @binding(1) var t_tile: texture_2d<f32>;
@group(1) @binding(2) var s_tile: sampler;

fn checkerboard_at(canvas_pixel: vec2<f32>) -> vec3<f32> {
    let cell = floor(canvas_pixel / 16.0);
    return select(u_disp.checker_other.rgb, u_disp.checker.rgb, (cell.x + cell.y) % 2.0 == 0.0);
}

fn present(working: vec3<f32>, frag_xy: vec2<f32>) -> vec4<f32> {
    var srgb = to_srgb(working);
    if (dither) {
        srgb = clamp(srgb + dither_tri(frag_xy), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec4<f32>(srgb, 1.0);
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
    return present(checkerboard_at(in.canvas_pixel), in.clip_pos.xy);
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
    let comp = textureSample(t_tile, s_tile, in.tile_uv) + u_tile.solid;
    let rest = 1.0 - clamp(comp.a, 0.0, 1.0);
    return present(comp.rgb + checkerboard_at(in.canvas_pixel) * rest, in.clip_pos.xy);
}
