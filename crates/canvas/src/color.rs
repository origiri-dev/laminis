//! Linear / sRGB color conversions and IEEE 754 binary16 (`f16`) pixel helpers
//! for `Rgba16Float` premultiplied tile buffers.

/// Converts a single sRGB channel `[0.0, 1.0]` to scene-linear light.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear light channel `[0.0, 1.0]` to sRGB.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Encodes an IEEE 754 binary32 `f32` into an IEEE 754 binary16 bit pattern (`u16`).
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(1);
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Overflow to Inf
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        // Subnormal half-float
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }

    // Normalized half-float with round-to-nearest
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let new_exp = half_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Decodes an IEEE 754 binary16 bit pattern (`u16`) into an `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal -> normalize
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_bits = sign | ((e as u32) << 23) | (m << 13);
        return f32::from_bits(f_bits);
    }
    if exp == 31 {
        let f_bits = sign | 0x7f80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    let f_bits = sign | f_exp | (mant << 13);
    f32::from_bits(f_bits)
}

/// Converts a single straight sRGB RGBA8 pixel into premultiplied linear `Rgba16Float` bits.
#[inline]
pub fn rgba8_srgb_to_f16_premul(rgba: [u8; 4]) -> [u16; 4] {
    let a = rgba[3] as f32 / 255.0;
    if a <= 0.0 {
        return [0, 0, 0, 0];
    }
    let r = srgb_to_linear(rgba[0] as f32 / 255.0) * a;
    let g = srgb_to_linear(rgba[1] as f32 / 255.0) * a;
    let b = srgb_to_linear(rgba[2] as f32 / 255.0) * a;
    [f32_to_f16(r), f32_to_f16(g), f32_to_f16(b), f32_to_f16(a)]
}

/// Converts a single premultiplied linear `Rgba16Float` pixel into straight sRGB RGBA8.
#[inline]
pub fn f16_premul_to_rgba8_srgb(f16_px: [u16; 4]) -> [u8; 4] {
    let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
    if a <= 1e-6 {
        return [0, 0, 0, 0];
    }
    let inv_a = 1.0 / a;
    let r = linear_to_srgb((f16_to_f32(f16_px[0]) * inv_a).clamp(0.0, 1.0));
    let g = linear_to_srgb((f16_to_f32(f16_px[1]) * inv_a).clamp(0.0, 1.0));
    let b = linear_to_srgb((f16_to_f32(f16_px[2]) * inv_a).clamp(0.0, 1.0));
    [
        (r * 255.0 + 0.5) as u8,
        (g * 255.0 + 0.5) as u8,
        (b * 255.0 + 0.5) as u8,
        (a * 255.0 + 0.5) as u8,
    ]
}

/// Converts a premultiplied linear `Rgba16Float` pixel into straight sRGB `[f32; 4]`.
#[inline]
pub fn f16_premul_to_srgb_f32(f16_px: [u16; 4]) -> [f32; 4] {
    let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
    if a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let inv_a = 1.0 / a;
    let r = linear_to_srgb((f16_to_f32(f16_px[0]) * inv_a).clamp(0.0, 1.0));
    let g = linear_to_srgb((f16_to_f32(f16_px[1]) * inv_a).clamp(0.0, 1.0));
    let b = linear_to_srgb((f16_to_f32(f16_px[2]) * inv_a).clamp(0.0, 1.0));
    [r, g, b, a]
}

/// Converts a single straight sRGB RGBA8 pixel into premultiplied linear `Rgba8Unorm` bytes.
#[inline]
pub fn rgba8_srgb_to_u8_premul(rgba: [u8; 4]) -> [u8; 4] {
    let a = rgba[3] as f32 / 255.0;
    if a <= 0.0 {
        return [0, 0, 0, 0];
    }
    let r = srgb_to_linear(rgba[0] as f32 / 255.0) * a;
    let g = srgb_to_linear(rgba[1] as f32 / 255.0) * a;
    let b = srgb_to_linear(rgba[2] as f32 / 255.0) * a;
    [
        (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        rgba[3],
    ]
}

/// Converts a single premultiplied linear `Rgba8Unorm` pixel into straight sRGB RGBA8.
#[inline]
pub fn u8_premul_to_rgba8_srgb(px: [u8; 4]) -> [u8; 4] {
    if px[3] == 0 {
        return [0, 0, 0, 0];
    }
    let a = px[3] as f32 / 255.0;
    let inv_a = 1.0 / a;
    let r = linear_to_srgb((px[0] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    let g = linear_to_srgb((px[1] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    let b = linear_to_srgb((px[2] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    [
        (r * 255.0 + 0.5) as u8,
        (g * 255.0 + 0.5) as u8,
        (b * 255.0 + 0.5) as u8,
        px[3],
    ]
}

/// Converts a premultiplied linear `Rgba8Unorm` pixel into straight sRGB `[f32; 4]`.
#[inline]
pub fn u8_premul_to_srgb_f32(px: [u8; 4]) -> [f32; 4] {
    if px[3] == 0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let a = px[3] as f32 / 255.0;
    let inv_a = 1.0 / a;
    let r = linear_to_srgb((px[0] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    let g = linear_to_srgb((px[1] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    let b = linear_to_srgb((px[2] as f32 / 255.0 * inv_a).clamp(0.0, 1.0));
    [r, g, b, a]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_common_values() {
        let samples = [0.0f32, -0.0, 1.0, -1.0, 0.5, 0.25, 0.125, 0.001, 12.5, 1000.0];
        for v in samples {
            let encoded = f32_to_f16(v);
            let decoded = f16_to_f32(encoded);
            let tol = (v.abs() * 1e-3).max(1e-5);
            assert!(
                (decoded - v).abs() <= tol,
                "f16 roundtrip mismatch for {v}: got {decoded}"
            );
        }
    }

    #[test]
    fn srgb_linear_roundtrip() {
        for i in 0..=255u8 {
            let s = i as f32 / 255.0;
            let lin = srgb_to_linear(s);
            let back = linear_to_srgb(lin);
            assert!((back - s).abs() < 1e-5, "sRGB roundtrip failed at {i}");
        }
    }

    #[test]
    fn rgba8_f16_premul_roundtrip() {
        let cases = [
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            [231, 76, 60, 255],
            [52, 152, 219, 128],
            [16, 200, 120, 64],
        ];
        for px in cases {
            let f16 = rgba8_srgb_to_f16_premul(px);
            let back = f16_premul_to_rgba8_srgb(f16);
            for ch in 0..4 {
                assert!(
                    (back[ch] as i32 - px[ch] as i32).abs() <= 2,
                    "pixel {px:?} channel {ch}: got {back:?}"
                );
            }
        }
    }
}
