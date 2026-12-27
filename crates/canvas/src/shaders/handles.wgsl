// The box around what is transformed, and its handles: upright or turned
// rectangles with round or square corners, a line around them and a fill, all
// in screen pixels.

struct View {
    size: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: View;

struct Shape {
    @location(0) center: vec2<f32>,
    // The direction of its width.
    @location(1) along: vec2<f32>,
    @location(2) half_size: vec2<f32>,
    // The radius of its corners, and the width of the line, which is inside.
    @location(3) measures: vec2<f32>,
    @location(4) fill: vec4<f32>,
    @location(5) line: vec4<f32>,
};

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) half_size: vec2<f32>,
    @location(2) @interpolate(flat) measures: vec2<f32>,
    @location(3) @interpolate(flat) fill: vec4<f32>,
    @location(4) @interpolate(flat) line: vec4<f32>,
};

@vertex
fn vs_shape(@builtin(vertex_index) index: u32, shape: Shape) -> Out {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let at = corners[index] * (shape.half_size + 1.0);
    let across = vec2<f32>(-shape.along.y, shape.along.x);
    let screen = shape.center + shape.along * at.x + across * at.y;
    let clip = (screen / u.size - 0.5) * vec2<f32>(2.0, -2.0);
    return Out(vec4<f32>(clip, 0.0, 1.0), at, shape.half_size, shape.measures, shape.fill, shape.line);
}

@fragment
fn fs_shape(in: Out) -> @location(0) vec4<f32> {
    let radius = in.measures.x;
    let q = abs(in.at) - in.half_size + radius;
    let outside = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    let covered = clamp(0.5 - outside, 0.0, 1.0);
    let filled = clamp(0.5 - outside - in.measures.y, 0.0, 1.0);
    let line = in.line.a * (covered - filled);
    let fill = in.fill.a * filled;
    let alpha = line + fill;
    if (alpha <= 0.002) {
        discard;
    }
    return vec4<f32>((in.line.rgb * line + in.fill.rgb * fill) / alpha, alpha);
}
