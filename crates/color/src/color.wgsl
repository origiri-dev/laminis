// Conversions between sRGB and the space the document mixes colors in. The
// shaders below compute on working values: premultiplied, in that space.

override blend_linear: bool = false;

fn srgb_channel_to_linear(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn linear_channel_to_srgb(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_channel_to_linear(c.r), srgb_channel_to_linear(c.g), srgb_channel_to_linear(c.b));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(linear_channel_to_srgb(c.r), linear_channel_to_srgb(c.g), linear_channel_to_srgb(c.b));
}

fn from_srgb(c: vec3<f32>) -> vec3<f32> {
    if (blend_linear) {
        return srgb_to_linear(c);
    }
    return c;
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    if (blend_linear) {
        return linear_to_srgb(c);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    if (blend_linear) {
        return c;
    }
    return srgb_to_linear(c);
}

fn from_linear(c: vec3<f32>) -> vec3<f32> {
    if (blend_linear) {
        return c;
    }
    return linear_to_srgb(c);
}

// Triangular-distribution dither in [-0.5/255, +0.5/255] to prevent 8-bit gradient banding.
fn dither_tri(frag_xy: vec2<f32>) -> f32 {
    let n1 = fract(sin(dot(frag_xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let n2 = fract(sin(dot(frag_xy + vec2<f32>(1.7, 3.1), vec2<f32>(39.346, 11.135))) * 43758.5453);
    return (n1 + n2 - 1.0) / 255.0;
}
