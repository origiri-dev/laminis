/// The space colors are mixed in: what "half of each" means for layers,
/// antialiased edges, brushes, blurs and resampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendSpace {
    /// The sRGB values themselves, as painting programs, browsers and most
    /// UI toolkits do. The blend modes' formulas are made for it.
    #[default]
    Srgb,
    /// Linear light: colors mix as light does.
    Linear,
}

impl BlendSpace {
    pub const ALL: [Self; 2] = [Self::Srgb, Self::Linear];

    /// Its name in files.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Linear => "linear",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.tag() == tag)
    }

    pub fn from_srgb(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Srgb => rgb,
            Self::Linear => rgb.map(srgb_to_linear),
        }
    }

    pub fn to_srgb(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Srgb => rgb,
            Self::Linear => rgb.map(linear_to_srgb),
        }
    }

    /// The working value of a straight sRGB color.
    pub fn enter(self, [r, g, b, a]: [f32; 4]) -> [f32; 4] {
        let [r, g, b] = self.from_srgb([r, g, b]);
        [r * a, g * a, b * a, a]
    }

    /// The straight sRGB color of a working value.
    pub fn leave(self, [r, g, b, a]: [f32; 4]) -> [f32; 4] {
        if a <= 1e-5 {
            return [0.0; 4];
        }
        let straight = [r / a, g / a, b / a].map(|c| c.clamp(0.0, 1.0));
        let [r, g, b] = self.to_srgb(straight);
        [r, g, b, a.min(1.0)]
    }

    /// [`enter`](Self::enter) for 8-bit pixels.
    pub fn enter_u8(self, rgba: [u8; 4]) -> [f32; 4] {
        self.enter(rgba.map(|c| f32::from(c) / 255.0))
    }

    /// [`leave`](Self::leave) for 8-bit pixels.
    pub fn leave_u8(self, working: [f32; 4]) -> [u8; 4] {
        self.leave(working).map(unorm8)
    }
}

pub(crate) fn unorm8(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// One sRGB channel as linear light.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// One channel of linear light as sRGB.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_and_translucent_colors_come_back() {
        for space in BlendSpace::ALL {
            for value in 0..=255u8 {
                for alpha in [255u8, 128] {
                    let rgba = [value, 255 - value, 7, alpha];
                    assert_eq!(space.leave_u8(space.enter_u8(rgba)), rgba, "{space:?}");
                }
            }
            assert_eq!(space.leave([0.0; 4]), [0.0; 4]);
        }
    }

    #[test]
    fn tags_round_trip() {
        for space in BlendSpace::ALL {
            assert_eq!(BlendSpace::from_tag(space.tag()), Some(space));
        }
        assert_eq!(BlendSpace::from_tag("adobe"), None);
    }
}
