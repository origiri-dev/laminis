//! The blend modes on premultiplied colors. The GPU twin is `blend.wgsl`:
//! change both, the parity tests compare them.

/// How a layer is laid over what is below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Add,
    Subtract,
}

impl BlendMode {
    pub const ALL: [BlendMode; 14] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::HardLight,
        BlendMode::SoftLight,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Add,
        BlendMode::Subtract,
    ];

    /// Its number in [`BLEND_WGSL`](crate::BLEND_WGSL).
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(0) as u32
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Screen => "Screen",
            Self::Overlay => "Overlay",
            Self::Darken => "Darken",
            Self::Lighten => "Lighten",
            Self::ColorDodge => "Color Dodge",
            Self::ColorBurn => "Color Burn",
            Self::HardLight => "Hard Light",
            Self::SoftLight => "Soft Light",
            Self::Difference => "Difference",
            Self::Exclusion => "Exclusion",
            Self::Add => "Add (Glow)",
            Self::Subtract => "Subtract",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }

    pub fn next(&self) -> Self {
        let idx = Self::ALL.iter().position(|m| m == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

/// `src` over `dst`, both premultiplied.
pub fn over(src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    let rest = 1.0 - src[3].clamp(0.0, 1.0);
    std::array::from_fn(|c| src[c] + dst[c] * rest)
}

/// `src` laid over `dst` with a blend mode, both premultiplied (W3C
/// Compositing and Blending). The formulas apply to the colors as they are,
/// in whichever blend space that is.
pub fn composite(mode: BlendMode, src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    let (sa, da) = (src[3].clamp(0.0, 1.0), dst[3].clamp(0.0, 1.0));
    if sa <= 1e-6 {
        return dst;
    }
    let alpha = sa + da * (1.0 - sa);
    let rgb = |f: &dyn Fn(usize) -> f32| [f(0), f(1), f(2), alpha];
    match mode {
        BlendMode::Normal => rgb(&|c| src[c] + dst[c] * (1.0 - sa)),
        BlendMode::Add => rgb(&|c| src[c] + dst[c]),
        _ => rgb(&|c| {
            let s = (src[c] / sa.max(1e-5)).clamp(0.0, 1.0);
            let d = (dst[c] / da.max(1e-5)).clamp(0.0, 1.0);
            let mixed = (1.0 - da) * src[c] + (1.0 - sa) * dst[c] + sa * da * blend(mode, d, s);
            mixed.max(0.0)
        }),
    }
}

/// One channel of a separable mode, on straight colors.
fn blend(mode: BlendMode, d: f32, s: f32) -> f32 {
    let hard_light = |d: f32, s: f32| {
        if s <= 0.5 {
            2.0 * d * s
        } else {
            1.0 - 2.0 * (1.0 - d) * (1.0 - s)
        }
    };
    match mode {
        BlendMode::Normal | BlendMode::Add => s,
        BlendMode::Multiply => d * s,
        BlendMode::Screen => d + s - d * s,
        BlendMode::Overlay => hard_light(s, d),
        BlendMode::Darken => d.min(s),
        BlendMode::Lighten => d.max(s),
        BlendMode::ColorDodge => {
            if d <= 0.0 {
                0.0
            } else if s >= 0.9999 {
                1.0
            } else {
                (d / (1.0 - s).max(1e-4)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if d >= 1.0 {
                1.0
            } else if s <= 0.0001 {
                0.0
            } else {
                1.0 - ((1.0 - d) / s.max(1e-4)).min(1.0)
            }
        }
        BlendMode::HardLight => hard_light(d, s),
        BlendMode::SoftLight => {
            if s <= 0.5 {
                d - (1.0 - 2.0 * s) * d * (1.0 - d)
            } else {
                let g = if d <= 0.25 {
                    ((16.0 * d - 12.0) * d + 4.0) * d
                } else {
                    d.sqrt()
                };
                d + (2.0 * s - 1.0) * (g - d)
            }
        }
        BlendMode::Difference => (d - s).abs(),
        BlendMode::Exclusion => d + s - 2.0 * d * s,
        BlendMode::Subtract => (d - s).max(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlendSpace;

    #[test]
    fn overlay_of_middle_gray_on_itself_stays_in_srgb() {
        let mix = |space: BlendSpace| {
            let gray = space.enter_u8([128, 128, 128, 255]);
            space.leave_u8(composite(BlendMode::Overlay, gray, gray))[0]
        };
        assert_eq!(mix(BlendSpace::Srgb), 128);
        assert_eq!(mix(BlendSpace::Linear), 86);
    }

    #[test]
    fn half_black_on_white_depends_on_the_space() {
        let mix = |space: BlendSpace| {
            let black = space.enter([0.0, 0.0, 0.0, 0.5]);
            space.leave_u8(over(black, space.enter_u8([255; 4])))[0]
        };
        assert_eq!(mix(BlendSpace::Srgb), 128);
        assert_eq!(mix(BlendSpace::Linear), 188);
    }

    #[test]
    fn every_mode_over_nothing_is_the_source() {
        let src = [0.2, 0.1, 0.3, 0.5];
        for mode in BlendMode::ALL {
            let out = composite(mode, src, [0.0; 4]);
            assert!(
                out.iter().zip(src).all(|(a, b)| (a - b).abs() < 1e-6),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn names_round_trip() {
        for mode in BlendMode::ALL {
            assert_eq!(BlendMode::from_name(mode.name()), Some(mode));
        }
    }
}
