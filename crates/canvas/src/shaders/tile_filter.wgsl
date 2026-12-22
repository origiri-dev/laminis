// GPU 16-bit Rgba16Float tile filter & color adjustment shader.
// Supports pointwise perceptual sRGB adjustments (HSL, Brightness/Contrast, Levels,
// Invert, Grayscale) and seamless padded 320x320 separable Gaussian Blur & Unsharp Mask.

struct FilterUniforms {
    // 0: HSL, 1: Brightness/Contrast, 2: Levels/Gamma,
    // 3: Blur Horizontal (320x320 -> 320x320),
    // 4: Blur Vertical (320x320 -> 256x256 center),
    // 5: Invert, 6: Grayscale,
    // 7: Unsharp Mask Vertical (pad_src + pad_tmp -> 256x256 center)
    mode: u32,
    sel_active: u32,
    _pad0: u32,
    _pad1: u32,
    // Mode-specific parameters
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    // Tile origin and canvas dimensions for selection mask lookup
    tile_origin: vec2<f32>,
    canvas_size: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_flt: FilterUniforms;
@group(0) @binding(1) var t_src: texture_2d<f32>;
@group(0) @binding(2) var t_aux: texture_2d<f32>;
@group(0) @binding(3) var s_flt: sampler;
@group(0) @binding(4) var t_sel_mask: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = uvs[vid];
    var out: VertexOutput;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn lin_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_lin_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn lin_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(lin_to_srgb_ch(rgb.r), lin_to_srgb_ch(rgb.g), lin_to_srgb_ch(rgb.b));
}

fn srgb_to_lin(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_lin_ch(rgb.r), srgb_to_lin_ch(rgb.g), srgb_to_lin_ch(rgb.b));
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let max_c = max(c.r, max(c.g, c.b));
    let min_c = min(c.r, min(c.g, c.b));
    let l = 0.5 * (max_c + min_c);
    let d = max_c - min_c;
    if (d <= 1e-5) {
        return vec3<f32>(0.0, 0.0, l);
    }
    let s = select(d / (2.0 - max_c - min_c), d / (max_c + min_c), l < 0.5);
    var h = 0.0;
    if (max_c == c.r) {
        h = (c.g - c.b) / d + select(0.0, 6.0, c.g < c.b);
    } else if (max_c == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return vec3<f32>(fract(h / 6.0), clamp(s, 0.0, 1.0), clamp(l, 0.0, 1.0));
}

fn hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    let t = fract(t_in);
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = hsl.x;
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    if (s <= 1e-5) {
        return vec3<f32>(l);
    }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p = 2.0 * l - q;
    return vec3<f32>(
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    );
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let world_px = u_flt.tile_origin + in.uv * 256.0;
    let sel_uv = clamp(world_px / max(u_flt.canvas_size, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
    let sel_mask = textureSampleLevel(t_sel_mask, s_flt, sel_uv, 0.0).r;

    // --- Mode 3: Horizontal Separable Gaussian Blur on 320x320 padded texture ---
    if (u_flt.mode == 3u) {
        let radius = clamp(u_flt.p0, 0.0, 28.0);
        if (radius <= 0.1) {
            return textureSampleLevel(t_src, s_flt, in.uv, 0.0);
        }
        let sigma = max(radius * 0.45, 0.5);
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let half_k = i32(ceil(radius));
        let texel_x = 1.0 / 320.0;
        var sum = vec4<f32>(0.0);
        var wsum = 0.0;
        for (var dx = -half_k; dx <= half_k; dx = dx + 1) {
            let fdx = f32(dx);
            let w = exp(-(fdx * fdx) * inv_2s2);
            let suv = vec2<f32>(clamp(in.uv.x + fdx * texel_x, 0.0, 1.0), in.uv.y);
            sum += textureSampleLevel(t_src, s_flt, suv, 0.0) * w;
            wsum += w;
        }
        return sum / max(wsum, 1e-5);
    }

    // --- Mode 4 (Gaussian Vertical) & Mode 7 (Unsharp Mask Vertical): 320x320 -> 256x256 center ---
    if (u_flt.mode == 4u || u_flt.mode == 7u) {
        let pad_uv = (in.uv * 256.0 + vec2<f32>(32.0, 32.0)) / 320.0;
        let orig = textureSampleLevel(t_src, s_flt, pad_uv, 0.0);
        let radius = clamp(u_flt.p0, 0.0, 28.0);
        var blurred = orig;
        if (radius > 0.1) {
            let sigma = max(radius * 0.45, 0.5);
            let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
            let half_k = i32(ceil(radius));
            let texel_y = 1.0 / 320.0;
            var sum = vec4<f32>(0.0);
            var wsum = 0.0;
            for (var dy = -half_k; dy <= half_k; dy = dy + 1) {
                let fdy = f32(dy);
                let w = exp(-(fdy * fdy) * inv_2s2);
                let suv = vec2<f32>(pad_uv.x, clamp(pad_uv.y + fdy * texel_y, 0.0, 1.0));
                sum += textureSampleLevel(t_aux, s_flt, suv, 0.0) * w;
                wsum += w;
            }
            blurred = sum / max(wsum, 1e-5);
        }

        var result = blurred;
        if (u_flt.mode == 7u) {
            // Unsharp Mask: orig + amount * (orig - blurred), clamped to valid premultiplied range
            let amount = clamp(u_flt.p1, 0.0, 4.0);
            let max_rgb = vec3<f32>(max(orig.a, 0.0));
            let sharp_rgb = clamp(orig.rgb + (orig.rgb - blurred.rgb) * amount, vec3<f32>(0.0), max_rgb);
            result = vec4<f32>(sharp_rgb, orig.a);
        }

        if (u_flt.sel_active != 0u) {
            return mix(orig, result, sel_mask);
        }
        return result;
    }

    // --- Pointwise Color Adjustments (256x256 -> 256x256) ---
    let orig = textureSampleLevel(t_src, s_flt, in.uv, 0.0);
    let a = clamp(orig.a, 0.0, 1.0);
    if (a <= 1e-6) {
        return orig;
    }

    let lin_rgb = orig.rgb / max(a, 1e-5);
    var out_lin = lin_rgb;

    if (u_flt.mode == 0u) {
        // Hue / Saturation / Lightness (p0 = hue_deg/360, p1 = sat_delta, p2 = light_delta)
        let srgb = lin_to_srgb(lin_rgb);
        var hsl = rgb_to_hsl(srgb);
        hsl.x = fract(hsl.x + u_flt.p0 + 1.0);
        hsl.y = clamp(hsl.y + u_flt.p1, 0.0, 1.0);
        hsl.z = clamp(hsl.z + u_flt.p2, 0.0, 1.0);
        out_lin = srgb_to_lin(hsl_to_rgb(hsl));
    } else if (u_flt.mode == 1u) {
        // Brightness / Contrast (p0 = brightness [-1..1], p1 = contrast [-1..1])
        var srgb = lin_to_srgb(lin_rgb);
        srgb = srgb + vec3<f32>(u_flt.p0 * 0.5);
        let factor = (1.0 + u_flt.p1) / max(1.0 - u_flt.p1 * 0.9, 0.05);
        srgb = (srgb - vec3<f32>(0.5)) * factor + vec3<f32>(0.5);
        out_lin = srgb_to_lin(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    } else if (u_flt.mode == 2u) {
        // Levels / Gamma (p0 = in_black, p1 = in_white, p2 = gamma)
        var srgb = lin_to_srgb(lin_rgb);
        let span = max(u_flt.p1 - u_flt.p0, 0.01);
        srgb = clamp((srgb - vec3<f32>(u_flt.p0)) / span, vec3<f32>(0.0), vec3<f32>(1.0));
        let inv_gamma = 1.0 / clamp(u_flt.p2, 0.1, 5.0);
        srgb = pow(srgb, vec3<f32>(inv_gamma));
        out_lin = srgb_to_lin(srgb);
    } else if (u_flt.mode == 5u) {
        // Invert Colors (perceptual sRGB)
        let srgb = vec3<f32>(1.0) - lin_to_srgb(lin_rgb);
        out_lin = srgb_to_lin(srgb);
    } else if (u_flt.mode == 6u) {
        // Rec.709 Grayscale (physically accurate linear luminance)
        let luma = dot(lin_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        out_lin = vec3<f32>(luma);
    }

    let filtered = vec4<f32>(max(out_lin, vec3<f32>(0.0)) * a, a);
    if (u_flt.sel_active != 0u) {
        return mix(orig, filtered, sel_mask);
    }
    return filtered;
}
