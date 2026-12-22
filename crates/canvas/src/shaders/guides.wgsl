// Zoom-independent 1px screen-space GPU overlay for:
// 1. Pixel Grid (major + minor subdivisions)
// 2. Symmetry Ruler axes (Vertical, Horizontal, Quadrant, N-spoke Radial)
// 3. Perspective Ruler (Horizon + 1-Point / 2-Point Vanishing Point fan rays)
// 4. Live canvas-space Raster Shape drag preview (Line, Rect, Ellipse)

struct GuidesUniforms {
    canvas_size: vec2<f32>,
    grid_spacing: f32,
    grid_subdiv: f32,
    view_proj: mat4x4<f32>,
    // flags: bit0=grid, bit1=symmetry, bit2=perspective, bit3=shape_active, bit4=shape_filled
    flags: u32,
    sym_mode: u32,
    sym_radial_count: u32,
    persp_mode: u32,
    sym_center: vec2<f32>,
    horizon_y_px: f32,
    persp_ray_count: f32,
    vp1_px: vec2<f32>,
    vp2_px: vec2<f32>,
    shape_start: vec2<f32>,
    shape_end: vec2<f32>,
    shape_kind: u32,
    shape_stroke_px: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u_g: GuidesUniforms;

struct GuidesOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) canvas_px: vec2<f32>,
};

@vertex
fn vs_guides(@builtin(vertex_index) vid: u32) -> GuidesOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = corners[vid];
    let canvas_px = uv * u_g.canvas_size;
    var out: GuidesOut;
    out.clip_pos = u_g.view_proj * vec4<f32>(canvas_px, 0.0, 1.0);
    out.canvas_px = canvas_px;
    return out;
}

fn over_blend(dst: vec4<f32>, src: vec4<f32>) -> vec4<f32> {
    let a = src.a + dst.a * (1.0 - src.a);
    if (a <= 1e-5) {
        return vec4<f32>(0.0);
    }
    let rgb = (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / a;
    return vec4<f32>(rgb, a);
}

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    if (l2 <= 1e-5) {
        return length(p - a);
    }
    let t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    return length(p - (a + ab * t));
}

fn perspective_fan_alpha(p: vec2<f32>, vp: vec2<f32>, ray_count: f32, px_size: f32) -> f32 {
    let d = p - vp;
    let r = length(d);
    // VP crosshair ring
    let ring = abs(r - 7.0 * px_size);
    if (ring < 1.2 * px_size) {
        return 0.92;
    }
    if (r < 2.5 * px_size) {
        return 0.92;
    }
    let ang = atan2(d.y, d.x);
    let step = 3.14159265 / max(ray_count, 4.0);
    let nearest = round(ang / step) * step;
    let perp_dist = abs(sin(ang - nearest)) * r;
    let line_cov = 1.0 - smoothstep(0.45 * px_size, 1.35 * px_size, perp_dist);
    return line_cov * 0.42;
}

@fragment
fn fs_guides(in: GuidesOut) -> @location(0) vec4<f32> {
    let p = in.canvas_px;
    // Canvas units per screen pixel (zoom-independent line thickness)
    let fw = fwidth(p);
    let px_size = max(max(fw.x, fw.y), 1e-4);

    var acc = vec4<f32>(0.0);

    // 1. Pixel Grid (major + minor subdivisions)
    if ((u_g.flags & 1u) != 0u) {
        let spacing = max(u_g.grid_spacing, 8.0);
        let subdiv = max(u_g.grid_subdiv, 1.0);
        let minor = spacing / subdiv;

        // Minor grid (auto-fade when tighter than 6 screen pixels)
        let minor_screen_px = minor / px_size;
        if (subdiv > 1.5 && minor_screen_px >= 6.0) {
            let gx = abs(fract(p.x / minor + 0.5) - 0.5) * minor;
            let gy = abs(fract(p.y / minor + 0.5) - 0.5) * minor;
            let d_min = min(gx, gy);
            let cov = (1.0 - smoothstep(0.35 * px_size, 1.1 * px_size, d_min)) * 0.22;
            if (cov > 0.005) {
                acc = over_blend(acc, vec4<f32>(0.35, 0.52, 0.72, cov));
            }
        }

        // Major grid
        let major_screen_px = spacing / px_size;
        if (major_screen_px >= 4.0) {
            let gx = abs(fract(p.x / spacing + 0.5) - 0.5) * spacing;
            let gy = abs(fract(p.y / spacing + 0.5) - 0.5) * spacing;
            let d_maj = min(gx, gy);
            let cov = (1.0 - smoothstep(0.45 * px_size, 1.25 * px_size, d_maj)) * 0.45;
            if (cov > 0.005) {
                acc = over_blend(acc, vec4<f32>(0.28, 0.48, 0.78, cov));
            }
        }
    }

    // 2. Perspective Ruler (Horizon + VP1 / VP2 fan rays)
    if ((u_g.flags & 4u) != 0u && u_g.persp_mode != 0u) {
        // Horizon line
        let d_hor = abs(p.y - u_g.horizon_y_px);
        let hor_cov = (1.0 - smoothstep(0.6 * px_size, 1.5 * px_size, d_hor)) * 0.80;
        if (hor_cov > 0.005) {
            acc = over_blend(acc, vec4<f32>(0.15, 0.78, 0.72, hor_cov));
        }

        let vp1_a = perspective_fan_alpha(p, u_g.vp1_px, u_g.persp_ray_count, px_size);
        if (vp1_a > 0.005) {
            acc = over_blend(acc, vec4<f32>(0.38, 0.55, 0.98, vp1_a));
        }

        if (u_g.persp_mode == 2u) {
            let vp2_a = perspective_fan_alpha(p, u_g.vp2_px, u_g.persp_ray_count, px_size);
            if (vp2_a > 0.005) {
                acc = over_blend(acc, vec4<f32>(0.68, 0.42, 0.98, vp2_a));
            }
        }
    }

    // 3. Symmetry Ruler Axes (Vertical, Horizontal, Quadrant, Radial)
    if ((u_g.flags & 2u) != 0u && u_g.sym_mode != 0u) {
        let c = u_g.sym_center;
        let rel = p - c;
        var d_axis = 1e9;
        if (u_g.sym_mode == 1u) {
            d_axis = abs(rel.x);
        } else if (u_g.sym_mode == 2u) {
            d_axis = abs(rel.y);
        } else if (u_g.sym_mode == 3u) {
            d_axis = min(abs(rel.x), abs(rel.y));
        } else if (u_g.sym_mode == 4u) {
            let n = max(f32(u_g.sym_radial_count), 2.0);
            let step = 6.2831853 / n;
            let ang = atan2(rel.y, rel.x);
            let nearest = round(ang / step) * step;
            d_axis = abs(sin(ang - nearest)) * length(rel);
        }

        let axis_cov = (1.0 - smoothstep(0.65 * px_size, 1.65 * px_size, d_axis)) * 0.82;
        if (axis_cov > 0.005) {
            acc = over_blend(acc, vec4<f32>(0.88, 0.25, 0.72, axis_cov));
        }

        // Center diamond handle
        let d_diamond = abs(rel.x) + abs(rel.y);
        let handle_ring = abs(d_diamond - 6.0 * px_size);
        let h_cov = (1.0 - smoothstep(0.5 * px_size, 1.4 * px_size, handle_ring)) * 0.95;
        if (h_cov > 0.005) {
            acc = over_blend(acc, vec4<f32>(1.0, 0.45, 0.85, h_cov));
        }
    }

    // 4. Live Canvas-Space Raster Shape Preview (Line, Rect, Ellipse)
    if ((u_g.flags & 8u) != 0u) {
        let a = u_g.shape_start;
        let b = u_g.shape_end;
        let filled = (u_g.flags & 16u) != 0u;
        let half_w = max(u_g.shape_stroke_px * 0.5, 1.0 * px_size);
        var edge_cov = 0.0;
        var fill_cov = 0.0;

        if (u_g.shape_kind == 0u) {
            // Line segment
            let d = dist_to_segment(p, a, b);
            edge_cov = 1.0 - smoothstep(max(half_w - px_size, 0.0), half_w + px_size, d);
        } else if (u_g.shape_kind == 1u) {
            // Rectangle
            let lo = min(a, b);
            let hi = max(a, b);
            let center = (lo + hi) * 0.5;
            let ext = max((hi - lo) * 0.5, vec2<f32>(0.5));
            let q = abs(p - center) - ext;
            let sd = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
            if (filled) {
                fill_cov = (1.0 - smoothstep(-0.5 * px_size, 0.5 * px_size, sd)) * 0.28;
                edge_cov = 1.0 - smoothstep(0.5 * px_size, 1.5 * px_size, abs(sd));
            } else {
                edge_cov = 1.0 - smoothstep(max(half_w - px_size, 0.0), half_w + px_size, abs(sd));
            }
        } else {
            // Ellipse
            let center = (a + b) * 0.5;
            let rad = max(abs(b - a) * 0.5, vec2<f32>(0.5));
            let np = (p - center) / rad;
            let k0 = length(np);
            let k1 = length(np / rad);
            let sd = select(-min(rad.x, rad.y), k0 * (k0 - 1.0) / max(k1, 1e-5), k0 > 1e-4);
            if (filled) {
                fill_cov = (1.0 - smoothstep(-0.5 * px_size, 0.5 * px_size, sd)) * 0.28;
                edge_cov = 1.0 - smoothstep(0.5 * px_size, 1.5 * px_size, abs(sd));
            } else {
                edge_cov = 1.0 - smoothstep(max(half_w - px_size, 0.0), half_w + px_size, abs(sd));
            }
        }

        if (fill_cov > 0.005) {
            acc = over_blend(acc, vec4<f32>(0.22, 0.62, 0.98, fill_cov));
        }
        if (edge_cov > 0.005) {
            acc = over_blend(acc, vec4<f32>(0.18, 0.65, 1.0, edge_cov * 0.88));
        }
    }

    if (acc.a <= 0.004) {
        discard;
    }
    return acc;
}
