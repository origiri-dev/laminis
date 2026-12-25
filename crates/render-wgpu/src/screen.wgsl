// A finished picture as 8-bit premultiplied sRGB.

override dither: bool = false;

@group(0) @binding(0) var picture: texture_2d<f32>;

@vertex
fn vertex(@builtin(vertex_index) n: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target.
    return vec4<f32>(f32(n & 1u) * 4.0 - 1.0, f32(n >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(picture, vec2<i32>(at.xy), 0);
    let alpha = clamp(color.a, 0.0, 1.0);
    var shown = to_srgb(color.rgb / max(alpha, 1e-5)) * alpha;
    if (dither) {
        shown = clamp(shown + dither_tri(at.xy), vec3<f32>(0.0), vec3<f32>(alpha));
    }
    return vec4<f32>(shown, alpha);
}
