// One tile, reduced: each pixel is the average of `reduction` squared ones, on
// working values.

struct ThumbnailUniforms {
    origin: vec2<f32>, // of the tile, in the reduced picture
    reduction: f32,    // a power of two
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: ThumbnailUniforms;
@group(0) @binding(1) var t_tile: texture_2d<f32>;
@group(0) @binding(2) var s_tile: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let corner = floor(at.xy - u.origin) * u.reduction;
    if (u.reduction < 2.0) {
        return textureLoad(t_tile, vec2<i32>(corner), 0);
    }
    // Between four pixels, the sampler gives their average
    let size = vec2<f32>(textureDimensions(t_tile));
    let steps = i32(u.reduction) / 2;
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < steps; y++) {
        for (var x = 0; x < steps; x++) {
            let p = corner + vec2<f32>(f32(x), f32(y)) * 2.0 + 1.0;
            sum += textureSampleLevel(t_tile, s_tile, p / size, 0.0);
        }
    }
    return sum / f32(steps * steps);
}
