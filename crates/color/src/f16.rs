//! IEEE 754 half floats, without a dependency.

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_round_trip() {
        for v in [
            0.0f32, -0.0, 1.0, -1.0, 0.5, 0.25, 0.125, 0.001, 12.5, 1000.0,
        ] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!(
                (back - v).abs() <= (v.abs() * 1e-3).max(1e-5),
                "{v}: {back}"
            );
        }
    }

    #[test]
    fn every_half_float_comes_back_unchanged() {
        for bits in (0..=u16::MAX).filter(|b| b & 0x7c00 != 0x7c00) {
            assert_eq!(f32_to_f16(f16_to_f32(bits)), bits);
        }
    }
}
