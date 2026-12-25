struct Instance {
    @location(2) x_row: vec4<f32>,
    @location(3) y_row: vec4<f32>,
    @location(4) color: vec4<f32>,
    // Clip (0 none, 1 inside, 2 outside), blend mode, whether the source is a
    // finished layer.
    @location(5) flags: vec3<u32>,
};

struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) flags: vec3<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(1) @binding(0) var mask: texture_2d<f32>;
@group(2) @binding(0) var below: texture_2d<f32>;

@vertex
fn vertex(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>, draw: Instance) -> Vertex {
    let at = vec3<f32>(p, 1.0);
    let clip = vec4<f32>(dot(draw.x_row.xyz, at), dot(draw.y_row.xyz, at), 0.0, 1.0);
    return Vertex(clip, uv, draw.color, draw.flags);
}

// The color laid down: premultiplied, faded and clipped.
fn laid(in: Vertex) -> vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    // The mip level whose texels are nearest to a pixel in size.
    let size = vec2<f32>(textureDimensions(source));
    let across = dpdx(in.uv) * size;
    let down = dpdy(in.uv) * size;
    let texels = abs(across.x * down.y - across.y * down.x);
    let level = floor(max(0.5 * log2(max(texels, 1e-12)), 0.0) + 0.5);

    var color: vec4<f32>;
    if (in.flags.z == 1u) {
        color = textureLoad(source, pixel, 0);
    } else {
        color = textureSampleLevel(source, smooth_sampler, in.uv, level);
    }
    color *= in.color;
    if (in.flags.x == 1u) {
        color *= textureLoad(mask, pixel, 0).a;
    } else if (in.flags.x == 2u) {
        color *= 1.0 - textureLoad(mask, pixel, 0).a;
    }
    return color;
}

@fragment
fn plain(in: Vertex) -> @location(0) vec4<f32> {
    return laid(in);
}

// For the modes that look at what is below: what the mode makes of both,
// without the share of what is below that shows through. The blend unit adds
// that for each sample.
@fragment
fn mixing(in: Vertex) -> @location(0) vec4<f32> {
    let src = laid(in);
    let dst = textureLoad(below, vec2<i32>(in.position.xy), 0);
    let mixed = composite(in.flags.y, src, dst).rgb - dst.rgb * (1.0 - src.a);
    return vec4<f32>(max(mixed, vec3<f32>(0.0)), src.a);
}
