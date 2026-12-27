// One tile of a layer that is transformed: what stayed behind there, and over
// it the lifted pixels where they are now.

struct Placed {
    // Takes canvas pixels to those of the cutout: two axes and an offset.
    back_x: vec2<f32>,
    back_y: vec2<f32>,
    back_to: vec2<f32>,
    // The tile's corner on the canvas.
    origin: vec2<f32>,
    size: vec2<i32>,
    has_base: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Placed;
@group(0) @binding(1) var t_cutout: texture_2d<f32>;
@group(0) @binding(2) var t_base: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

fn cutout(at: vec2<i32>) -> vec4<f32> {
    if (any(at < vec2<i32>(0)) || any(at >= u.size)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(t_cutout, at, 0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    var below = vec4<f32>(0.0);
    if (u.has_base != 0u) {
        below = textureLoad(t_base, vec2<i32>(position.xy), 0);
    }
    let canvas = u.origin + position.xy;
    // Between the four pixels around it, whose middles are at halves.
    let at = u.back_x * canvas.x + u.back_y * canvas.y + u.back_to - 0.5;
    if (any(at < vec2<f32>(-0.5)) || any(at > vec2<f32>(u.size) - 0.5)) {
        return below;
    }
    let cell = floor(at);
    let part = at - cell;
    let i = vec2<i32>(cell);
    let upper = mix(cutout(i), cutout(i + vec2<i32>(1, 0)), part.x);
    let lower = mix(cutout(i + vec2<i32>(0, 1)), cutout(i + vec2<i32>(1, 1)), part.x);
    let lifted = mix(upper, lower, part.y);
    return lifted + below * (1.0 - lifted.a);
}
