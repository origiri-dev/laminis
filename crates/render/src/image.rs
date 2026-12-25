use glam::Vec4;
use laminis_color::{BlendSpace, PixelFormat, Precision};

/// A picture to paint with: premultiplied 8-bit pixels stored as
/// `PixelFormat::new(space, Precision::U8)` says, with every mip level down
/// to 1x1.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    width: u32,
    height: u32,
    space: BlendSpace,
    levels: Vec<Vec<u8>>,
}

fn half(n: u32) -> u32 {
    (n / 2).max(1)
}

impl Image {
    /// From straight sRGB pixels, for targets mixing colors in `space`.
    pub fn new(width: u32, height: u32, straight: &[u8], space: BlendSpace) -> Self {
        assert!(width > 0 && height > 0, "an image has pixels");
        assert_eq!(straight.len(), width as usize * height as usize * 4);
        let format = PixelFormat::new(space, Precision::U8);
        let (pixels, _) = straight.as_chunks::<4>();
        let working: Vec<_> = pixels.iter().map(|p| space.enter_u8(*p)).collect();
        let mut levels = vec![format.encode(&working)];
        let (mut w, mut h) = (width, height);
        while w > 1 || h > 1 {
            let above = format.decode(&levels[levels.len() - 1]);
            let (nw, nh) = (half(w), half(h));
            let mut level = Vec::with_capacity(nw as usize * nh as usize);
            for y in 0..nh {
                for x in 0..nw {
                    let sum: Vec4 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .map(|(dx, dy)| {
                            let (x, y) = ((x * 2 + dx).min(w - 1), (y * 2 + dy).min(h - 1));
                            Vec4::from_array(above[(y * w + x) as usize])
                        })
                        .into_iter()
                        .sum();
                    level.push((sum / 4.0).to_array());
                }
            }
            levels.push(format.encode(&level));
            (w, h) = (nw, nh);
        }
        Self {
            width,
            height,
            space,
            levels,
        }
    }

    /// From levels made before, as [`levels`](Self::levels) gives them.
    /// `None` unless they are exactly the levels of an image of this size.
    pub fn from_levels(
        width: u32,
        height: u32,
        space: BlendSpace,
        levels: Vec<Vec<u8>>,
    ) -> Option<Self> {
        let count = width.max(height).checked_ilog2()? + 1;
        let image = Self {
            width,
            height,
            space,
            levels,
        };
        let fits = |level: usize| {
            let (w, h) = image.level_size(level);
            image.levels[level].len() == w as usize * h as usize * 4
        };
        let whole = width.min(height) > 0
            && image.levels.len() == count as usize
            && (0..image.levels.len()).all(fits);
        whole.then_some(image)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The space its pixels are prepared for.
    pub fn space(&self) -> BlendSpace {
        self.space
    }

    /// The stored pixels, the full size first.
    pub fn levels(&self) -> &[Vec<u8>] {
        &self.levels
    }

    pub fn level_size(&self, level: usize) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_go_down_to_one_pixel() {
        for space in BlendSpace::ALL {
            let image = Image::new(5, 2, &[200; 40], space);
            assert_eq!(image.levels().len(), 3);
            assert_eq!(image.level_size(2), (1, 1));
            let again = Image::from_levels(5, 2, space, image.levels().to_vec());
            assert_eq!(again, Some(image));
        }
        assert_eq!(
            Image::from_levels(5, 2, BlendSpace::Srgb, vec![vec![0; 40]]),
            None
        );
        assert_eq!(Image::from_levels(0, 0, BlendSpace::Srgb, vec![]), None);
    }

    #[test]
    fn smaller_levels_mix_in_the_space() {
        let half_white = [0, 0, 0, 255, 255, 255, 255, 255];
        let gray = |space| Image::new(2, 1, &half_white, space).levels()[1][0];
        assert_eq!(gray(BlendSpace::Srgb), 128);
        assert_eq!(gray(BlendSpace::Linear), 188);
    }
}
