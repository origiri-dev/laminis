// One tile of a layer that is transformed: what stayed behind there, and over
// it the lifted pixels where they are now. Or one of an image layer.

struct Placed {
    // Takes canvas pixels to those of the cutout: two axes and an offset.
    back_x: vec2<f32>,
    back_y: vec2<f32>,
    back_to: vec2<f32>,
    // The tile's corner on the canvas.
    origin: vec2<f32>,
    size: vec2<i32>,
    has_base: u32,
    // How many sizes an image is there in; 0 for lifted pixels.
    levels: u32,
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

// An image at a point of its largest size, between the four pixels around that. Its edge
// goes on beyond it.
fn image_at(point: vec2<f32>, level: i32) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_cutout, level));
    let at = point * vec2<f32>(size) / vec2<f32>(u.size) - 0.5;
    let cell = floor(at);
    let part = at - cell;
    let last = size - 1;
    let i = clamp(vec2<i32>(cell), vec2<i32>(0), last);
    let j = clamp(vec2<i32>(cell) + 1, vec2<i32>(0), last);
    let upper = mix(textureLoad(t_cutout, i, level), textureLoad(t_cutout, vec2<i32>(j.x, i.y), level), part.x);
    let lower = mix(textureLoad(t_cutout, vec2<i32>(i.x, j.y), level), textureLoad(t_cutout, j, level), part.x);
    return mix(upper, lower, part.y);
}

// What a canvas pixel shows of an image: the average of all it covers.
fn image(canvas: vec2<f32>) -> vec4<f32> {
    let point = u.back_x * canvas.x + u.back_y * canvas.y + u.back_to;
    // How much of the pixel the image covers
    let reach = abs(u.back_x) + abs(u.back_y);
    let edge = min(point, vec2<f32>(u.size) - point);
    let covered = clamp(edge / reach + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    if (covered.x * covered.y == 0.0) {
        return vec4<f32>(0.0);
    }
    // The smallest size with no less than a pixel for this one, and as many points of it as
    // this one is long and wide there
    let sides = vec2<f32>(length(u.back_x), length(u.back_y));
    let level = clamp(i32(floor(log2(max(min(sides.x, sides.y), 1.0)) + 0.001)), 0, i32(u.levels) - 1);
    let count = clamp(vec2<i32>(ceil(sides / exp2(f32(level)) - 0.01)), vec2<i32>(1), vec2<i32>(16));
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < count.y; y++) {
        for (var x = 0; x < count.x; x++) {
            let off = (vec2<f32>(vec2<i32>(x, y)) + 0.5) / vec2<f32>(count) - 0.5;
            sum += image_at(point + u.back_x * off.x + u.back_y * off.y, level);
        }
    }
    return sum / f32(count.x * count.y) * covered.x * covered.y;
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    var below = vec4<f32>(0.0);
    if (u.has_base != 0u) {
        below = textureLoad(t_base, vec2<i32>(position.xy), 0);
    }
    let canvas = u.origin + position.xy;
    if (u.levels > 0u) {
        return image(canvas);
    }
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
