// The live stroke as it reaches the layer, on premultiplied colors. The same
// while it is drawn (`tile_blend.wgsl`) and when it is done (`tile_commit.wgsl`).

// Watercolor settles where the paint ends. `coverage` is what the whole stroke
// accumulated, so its rim is where it fades out; inside, where dabs lie over
// each other, no rim shows.
fn settled(coverage: f32, wet_edge: f32) -> f32 {
    let rim = smoothstep(0.0, 0.45, coverage) * mix(1.0, 0.4, smoothstep(0.45, 1.0, coverage));
    return mix(coverage, rim, wet_edge);
}

fn stroke_paint(accumulated: vec4<f32>, opacity: f32, wet_edge: f32) -> vec4<f32> {
    let coverage = clamp(accumulated.a, 0.0, 1.0);
    if (coverage <= 0.0) {
        return vec4<f32>(0.0);
    }
    return accumulated * (settled(coverage, wet_edge) / coverage * opacity);
}
