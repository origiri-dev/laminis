// The outline of the selection and of one being dragged, as dashes of two
// colors. Everything about it is in screen pixels: it is as wide at every zoom,
// and where a dash is depends on the screen only, so both look the same.

struct Ants {
    view_proj: mat4x4<f32>,
    light: vec4<f32>,
    dark: vec4<f32>,
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    width_px: f32,
    dash_px: f32,
    shift_px: f32,
    zoom: f32,
    // How far the mask's outline is from its place.
    offset: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Ants;
@group(1) @binding(0) var t_mask: texture_2d<f32>;

// Edges are mostly on whole pixels, where rounding would decide between the
// pixels beside them; this much always decides for the same one.
const NUDGE: f32 = 0.01;

fn ant(screen: vec2<f32>) -> vec4<f32> {
    let along = (screen.x + screen.y - u.shift_px) / (u.dash_px * 2.0);
    return select(u.dark, u.light, fract(along) >= 0.5);
}

// --- The mask's outline ---

struct MaskOut {
    @builtin(position) position: vec4<f32>,
    @location(0) canvas: vec2<f32>,
};

@vertex
fn vs_mask(@builtin(vertex_index) index: u32) -> MaskOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    // Half of the line around the whole canvas lies outside of it.
    let margin = vec2<f32>(u.width_px / u.zoom);
    let canvas = mix(-margin, u.canvas_size + margin, corners[index]);
    var out: MaskOut;
    out.position = u.view_proj * vec4<f32>(canvas + u.offset, 0.0, 1.0);
    out.canvas = canvas;
    return out;
}

fn selected(canvas: vec2<f32>) -> bool {
    let at = vec2<i32>(floor(canvas));
    let size = vec2<i32>(textureDimensions(t_mask));
    if (any(at < vec2<i32>(0)) || any(at >= size)) {
        return false;
    }
    return textureLoad(t_mask, at, 0).r >= 0.5;
}

@fragment
fn fs_mask(in: MaskOut) -> @location(0) vec4<f32> {
    // One pixel to the right and one down on the screen, on the canvas.
    let right = dpdx(in.canvas);
    let down = dpdy(in.canvas);
    let at = in.canvas + (right + down) * NUDGE;
    let reach = u.width_px * 0.5;
    let here = selected(at);
    if (selected(at + right * reach) == here
        && selected(at - right * reach) == here
        && selected(at + down * reach) == here
        && selected(at - down * reach) == here) {
        discard;
    }
    return ant(in.position.xy);
}

// --- The lines of what is being dragged ---

fn on_screen(canvas: vec2<f32>) -> vec2<f32> {
    let clip = u.view_proj * vec4<f32>(canvas, 0.0, 1.0);
    return (clip.xy * vec2<f32>(0.5, -0.5) + 0.5) * u.viewport_size;
}

@vertex
fn vs_line(
    @builtin(vertex_index) index: u32,
    @location(0) from_canvas: vec2<f32>,
    @location(1) to_canvas: vec2<f32>,
) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let corner = corners[index];
    let a = on_screen(from_canvas);
    let b = on_screen(to_canvas);
    let len = distance(a, b);
    let along = select(vec2<f32>(1.0, 0.0), (b - a) / max(len, 1e-6), len > 1e-6);
    let across = vec2<f32>(-along.y, along.x);
    // It goes on past its ends, so that lines meet in full corners.
    let end = select(a, b, corner.x > 0.0);
    let screen = end + (along * corner.x + across * corner.y) * u.width_px * 0.5 - NUDGE;
    let clip = (screen / u.viewport_size - 0.5) * vec2<f32>(2.0, -2.0);
    return vec4<f32>(clip, 0.0, 1.0);
}

@fragment
fn fs_line(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return ant(position.xy);
}
