// Dual-contrast screen-space brush cursor ring shader.

struct CursorUniforms {
    screen_pos: vec2<f32>,
    viewport_size: vec2<f32>,
    radius_px: f32,
    aspect_ratio: f32,
    rotation: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u_cursor: CursorUniforms;

struct CursorVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
};

@vertex
fn vs_cursor(@builtin(vertex_index) vid: u32) -> CursorVertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    );
    let c = corners[vid];
    let aspect = max(u_cursor.aspect_ratio, 0.2);
    let max_r = max(u_cursor.radius_px * max(aspect, 1.0), 4.0) + 4.0;
    let offset = c * max_r;
    let screen_pt = u_cursor.screen_pos + offset;

    let ndc_x = (screen_pt.x / max(u_cursor.viewport_size.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (screen_pt.y / max(u_cursor.viewport_size.y, 1.0)) * 2.0;

    var out: CursorVertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_px = offset;
    return out;
}

@fragment
fn fs_cursor(in: CursorVertexOut) -> @location(0) vec4<f32> {
    let cos_r = cos(-u_cursor.rotation);
    let sin_r = sin(-u_cursor.rotation);
    let unrot = vec2<f32>(
        in.local_px.x * cos_r - in.local_px.y * sin_r,
        in.local_px.x * sin_r + in.local_px.y * cos_r,
    );

    let aspect = max(u_cursor.aspect_ratio, 0.2);
    let rx = max(u_cursor.radius_px * aspect, 2.0);
    let ry = max(u_cursor.radius_px, 2.0);
    let norm = vec2<f32>(unrot.x / rx, unrot.y / ry);
    let d_norm = length(norm);
    let grad = length(vec2<f32>(norm.x / rx, norm.y / ry));
    let px_dist = (d_norm - 1.0) / max(grad, 1e-4);

    let white_ring = 1.0 - smoothstep(0.0, 0.9, abs(px_dist + 0.5));
    let dark_ring = 1.0 - smoothstep(0.0, 0.9, abs(px_dist - 0.6));

    let alpha = max(white_ring * 0.95, dark_ring * 0.78);
    if (alpha < 0.02) {
        discard;
    }
    let color = mix(vec3<f32>(0.05, 0.05, 0.05), vec3<f32>(1.0, 1.0, 1.0), white_ring / max(white_ring + dark_ring, 1e-4));
    return vec4<f32>(color, alpha);
}
