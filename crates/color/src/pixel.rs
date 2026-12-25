use std::sync::LazyLock;

use crate::space::unorm8;
use crate::{BlendSpace, f16_to_f32, f32_to_f16, linear_to_srgb, srgb_to_linear};

/// How precisely a channel is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    /// 8 bits, always sRGB-encoded: linear light in 8 bits has too few dark
    /// steps.
    #[default]
    U8,
    /// 16-bit floating point, in the blend space itself.
    F16,
}

impl Precision {
    pub const ALL: [Self; 2] = [Self::U8, Self::F16];

    /// Its name in files.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::F16 => "f16",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.tag() == tag)
    }
}

/// How a document's pixels are mixed and stored: premultiplied RGBA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PixelFormat {
    pub blend_space: BlendSpace,
    pub precision: Precision,
}

static LINEAR_OF_U8: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|n| srgb_to_linear(n as f32 / 255.0)));

impl PixelFormat {
    pub const fn new(blend_space: BlendSpace, precision: Precision) -> Self {
        Self {
            blend_space,
            precision,
        }
    }

    /// Every combination.
    pub fn all() -> impl Iterator<Item = Self> {
        BlendSpace::ALL
            .into_iter()
            .flat_map(|s| Precision::ALL.map(|p| Self::new(s, p)))
    }

    pub const fn bytes_per_pixel(self) -> usize {
        match self.precision {
            Precision::U8 => 4,
            Precision::F16 => 8,
        }
    }

    /// The working values of stored pixels.
    pub fn decode(self, bytes: &[u8]) -> Vec<[f32; 4]> {
        let unorm = |c: u8| f32::from(c) / 255.0;
        match (self.precision, self.blend_space) {
            (Precision::U8, BlendSpace::Srgb) => {
                let (pixels, _) = bytes.as_chunks::<4>();
                pixels.iter().map(|p| p.map(unorm)).collect()
            }
            (Precision::U8, BlendSpace::Linear) => {
                let linear = &*LINEAR_OF_U8;
                let (pixels, _) = bytes.as_chunks::<4>();
                pixels
                    .iter()
                    .map(|&[r, g, b, a]| {
                        let [r, g, b] = [r, g, b].map(|c| linear[usize::from(c)]);
                        [r, g, b, unorm(a)]
                    })
                    .collect()
            }
            (Precision::F16, _) => {
                let (pixels, _) = bytes.as_chunks::<8>();
                pixels
                    .iter()
                    .map(|p| {
                        std::array::from_fn(|c| {
                            f16_to_f32(u16::from_le_bytes([p[c * 2], p[c * 2 + 1]]))
                        })
                    })
                    .collect()
            }
        }
    }

    /// Working values as stored.
    pub fn encode(self, pixels: &[[f32; 4]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pixels.len() * self.bytes_per_pixel());
        for &[r, g, b, a] in pixels {
            match (self.precision, self.blend_space) {
                (Precision::U8, BlendSpace::Srgb) => out.extend([r, g, b, a].map(unorm8)),
                (Precision::U8, BlendSpace::Linear) => {
                    out.extend([r, g, b].map(|c| unorm8(linear_to_srgb(c))));
                    out.push(unorm8(a));
                }
                (Precision::F16, _) => {
                    for c in [r, g, b, a] {
                        out.extend(f32_to_f16(c).to_le_bytes());
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_opaque_8_bit_color_survives_every_format() {
        for format in PixelFormat::all() {
            let space = format.blend_space;
            for value in 0..=255u8 {
                let rgba = [value, value / 2, 255 - value, 255];
                let stored = format.encode(&[space.enter_u8(rgba)]);
                assert_eq!(
                    space.leave_u8(format.decode(&stored)[0]),
                    rgba,
                    "{format:?}"
                );
            }
        }
    }

    #[test]
    fn storing_what_was_stored_changes_nothing() {
        for format in PixelFormat::all().filter(|f| f.precision == Precision::U8) {
            let stored: Vec<u8> = (0..=255u8).flat_map(|v| [v, v, v, v]).collect();
            assert_eq!(format.encode(&format.decode(&stored)), stored, "{format:?}");
        }
    }
}
