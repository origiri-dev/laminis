// The blend modes on premultiplied colors. The Rust twin is `blend.rs`: change
// both, the parity tests compare them.

fn hard_light_ch(d: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return 2.0 * d * s;
    }
    return 1.0 - 2.0 * (1.0 - d) * (1.0 - s);
}

fn overlay_ch(d: f32, s: f32) -> f32 {
    return hard_light_ch(s, d);
}

fn color_dodge_ch(d: f32, s: f32) -> f32 {
    if (d <= 0.0) {
        return 0.0;
    }
    if (s >= 0.9999) {
        return 1.0;
    }
    return min(1.0, d / max(1.0 - s, 1e-4));
}

fn color_burn_ch(d: f32, s: f32) -> f32 {
    if (d >= 1.0) {
        return 1.0;
    }
    if (s <= 0.0001) {
        return 0.0;
    }
    return 1.0 - min(1.0, (1.0 - d) / max(s, 1e-4));
}

fn soft_light_ch(d: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return d - (1.0 - 2.0 * s) * d * (1.0 - d);
    }
    var g = 0.0;
    if (d <= 0.25) {
        g = ((16.0 * d - 12.0) * d + 4.0) * d;
    } else {
        g = sqrt(max(d, 0.0));
    }
    return d + (2.0 * s - 1.0) * (g - d);
}

// `src` laid over `dst` with a blend mode (W3C Compositing and Blending).
fn composite(mode: u32, src: vec4<f32>, dst: vec4<f32>) -> vec4<f32> {
    let sa = clamp(src.a, 0.0, 1.0);
    if (sa <= 1e-6) {
        return dst;
    }

    let da = clamp(dst.a, 0.0, 1.0);
    let out_a = sa + da * (1.0 - sa);

    // 0: Normal (Source-Over)
    if (mode == 0u) {
        return vec4<f32>(src.rgb + dst.rgb * (1.0 - sa), out_a);
    }

    // 12: Add (Glow / Linear Dodge)
    if (mode == 12u) {
        return vec4<f32>(src.rgb + dst.rgb, clamp(out_a, 0.0, 1.0));
    }

    // Separable blend modes using exact W3C premultiplied composition:
    // C_out = (1 - da) * Cs_premul + (1 - sa) * Cd_premul + sa * da * B(Cd, Cs)
    let src_c = clamp(src.rgb / max(sa, 1e-5), vec3<f32>(0.0), vec3<f32>(1.0));
    let dst_c = clamp(dst.rgb / max(da, 1e-5), vec3<f32>(0.0), vec3<f32>(1.0));

    var blended = src_c;
    switch (mode) {
        case 1u: {
            // Multiply
            blended = dst_c * src_c;
        }
        case 2u: {
            // Screen
            blended = dst_c + src_c - dst_c * src_c;
        }
        case 3u: {
            // Overlay
            blended = vec3<f32>(
                overlay_ch(dst_c.r, src_c.r),
                overlay_ch(dst_c.g, src_c.g),
                overlay_ch(dst_c.b, src_c.b),
            );
        }
        case 4u: {
            // Darken
            blended = min(dst_c, src_c);
        }
        case 5u: {
            // Lighten
            blended = max(dst_c, src_c);
        }
        case 6u: {
            // Color Dodge
            blended = vec3<f32>(
                color_dodge_ch(dst_c.r, src_c.r),
                color_dodge_ch(dst_c.g, src_c.g),
                color_dodge_ch(dst_c.b, src_c.b),
            );
        }
        case 7u: {
            // Color Burn
            blended = vec3<f32>(
                color_burn_ch(dst_c.r, src_c.r),
                color_burn_ch(dst_c.g, src_c.g),
                color_burn_ch(dst_c.b, src_c.b),
            );
        }
        case 8u: {
            // Hard Light
            blended = vec3<f32>(
                hard_light_ch(dst_c.r, src_c.r),
                hard_light_ch(dst_c.g, src_c.g),
                hard_light_ch(dst_c.b, src_c.b),
            );
        }
        case 9u: {
            // Soft Light
            blended = vec3<f32>(
                soft_light_ch(dst_c.r, src_c.r),
                soft_light_ch(dst_c.g, src_c.g),
                soft_light_ch(dst_c.b, src_c.b),
            );
        }
        case 10u: {
            // Difference
            blended = abs(dst_c - src_c);
        }
        case 11u: {
            // Exclusion
            blended = dst_c + src_c - 2.0 * dst_c * src_c;
        }
        case 13u: {
            // Subtract
            blended = max(dst_c - src_c, vec3<f32>(0.0));
        }
        default: {
            blended = src_c;
        }
    }

    let out_rgb = (1.0 - da) * src.rgb + (1.0 - sa) * dst.rgb + (sa * da) * blended;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}
