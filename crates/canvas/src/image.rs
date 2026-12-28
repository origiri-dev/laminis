//! Images embedded in the document, and where an image layer shows one.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use glam::{Affine2, Mat2, Vec2};
use laminis_color::PixelFormat;

use crate::history::CanvasSize;
use crate::tile::{TileCoord, tiles_for_rect};
use crate::transform_pipeline::Cutout;

/// An image that is part of the document. Layers that show the same one share it.
pub struct EmbeddedImage {
    width: u32,
    height: u32,
    file: Arc<[u8]>,
    /// Its pixels, also smaller. The largest is itself smaller where the GPU has no texture of
    /// the image's size.
    pub(crate) pixels: Cutout,
}

impl EmbeddedImage {
    /// `rgba` is straight sRGB; `file` is what it was read from.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        [width, height]: [u32; 2],
        rgba: &[u8],
        file: Arc<[u8]>,
    ) -> Self {
        let largest = device.limits().max_texture_dimension_2d;
        Self {
            width,
            height,
            file,
            pixels: Cutout::with_levels(device, queue, format, &levels(format, [width, height], rgba, largest)),
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn size(&self) -> Vec2 {
        Vec2::new(self.width as f32, self.height as f32)
    }

    /// The file it was read from, unchanged.
    pub fn file(&self) -> &Arc<[u8]> {
        &self.file
    }
}

impl PartialEq for EmbeddedImage {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || self.file == other.file
    }
}

impl fmt::Debug for EmbeddedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EmbeddedImage({} x {}, {} bytes)", self.width, self.height, self.file.len())
    }
}

/// Where on the canvas an image or text is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// Where its middle is.
    pub center: Vec2,
    /// Its size on each of its axes, as a share of its own; negative where it is mirrored.
    pub scale: Vec2,
    /// In radians.
    pub rotation: f32,
    /// How far its upright sides lean: comes from sizing a turned image unevenly.
    pub skew: f32,
}

impl Default for Placement {
    fn default() -> Self {
        Self { center: Vec2::ZERO, scale: Vec2::ONE, rotation: 0.0, skew: 0.0 }
    }
}

/// Sizing, leaning and turning, in this order.
pub(crate) fn linear(scale: Vec2, rotation: f32, skew: f32) -> Mat2 {
    Mat2::from_angle(rotation) * Mat2::from_cols(Vec2::X * scale.x, Vec2::new(skew, 1.0) * scale.y)
}

impl Placement {
    /// The middle at `center`, in its own size, or smaller if it is larger than the canvas.
    pub(crate) fn fitting(image: &EmbeddedImage, center: Vec2, canvas: CanvasSize) -> Self {
        let room = Vec2::new(canvas.width as f32, canvas.height as f32) / image.size();
        Self {
            center,
            scale: Vec2::splat(room.min_element().min(1.0)),
            rotation: 0.0,
            skew: 0.0,
        }
    }

    /// Takes the pixels of an image of `size` to the canvas.
    pub(crate) fn onto_canvas(&self, size: Vec2) -> Affine2 {
        Affine2::from_mat2_translation(linear(self.scale, self.rotation, self.skew), self.center)
            * Affine2::from_translation(size * -0.5)
    }

    /// Takes the unit square to where an image of `size` is.
    pub fn frame(&self, size: Vec2) -> Affine2 {
        self.onto_canvas(size) * Affine2::from_scale(size)
    }

    /// Where it is once the canvas is `ratio` times as large.
    pub(crate) fn sized(&self, ratio: Vec2) -> Self {
        let center = self.center * ratio;
        if ratio.x == ratio.y {
            return Self { center, scale: self.scale * ratio, ..*self };
        }
        let now = Mat2::from_diagonal(ratio) * linear(self.scale, self.rotation, self.skew);
        let across = now.x_axis * self.scale.x.signum();
        let rotation = across.to_angle();
        let down = Mat2::from_angle(-rotation) * now.y_axis;
        Self {
            center,
            scale: Vec2::new(across.length() * self.scale.x.signum(), down.y),
            rotation,
            skew: if down.y == 0.0 { 0.0 } else { down.x / down.y },
        }
    }
}

/// The tiles of a canvas that what `frame` takes the unit square to lies on.
pub(crate) fn tiles_under(frame: Affine2, canvas_w: u32, canvas_h: u32) -> Vec<TileCoord> {
    let corners = [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE].map(|at| frame.transform_point2(at));
    let min = corners.into_iter().fold(Vec2::INFINITY, Vec2::min);
    let max = corners.into_iter().fold(Vec2::NEG_INFINITY, Vec2::max);
    let canvas = Vec2::new(canvas_w as f32, canvas_h as f32);
    let min = (min.floor() - 1.0).clamp(Vec2::ZERO, canvas);
    let max = (max.ceil() + 1.0).clamp(Vec2::ZERO, canvas);
    if min.cmpge(max).any() {
        return Vec::new();
    }
    tiles_for_rect(min.x, min.y, max.x, max.y, canvas_w, canvas_h)
}

/// Stored pixels, row by row.
pub(crate) struct Level {
    pub size: [u32; 2],
    pub bytes: Vec<u8>,
}

/// An image as it is stored and ever half as large, down to one pixel. Those with a side longer
/// than `largest` are left out.
fn levels(format: PixelFormat, size: [u32; 2], rgba: &[u8], largest: u32) -> Vec<Level> {
    let row = size[0] as usize * 4;
    let space = format.blend_space;
    let bytes = by_rows(size, format, |y| {
        let (pixels, _) = rgba[y as usize * row..][..row].as_chunks::<4>();
        pixels.iter().map(|&pixel| space.enter_u8(pixel)).collect()
    });
    let mut levels = vec![Level { size, bytes }];
    while let Some(last) = levels.last().filter(|last| last.size != [1, 1]) {
        let next = halved(format, last);
        if last.size.iter().any(|&side| side > largest) {
            levels.pop();
        }
        levels.push(next);
    }
    levels
}

/// The average of what each pixel stands for.
fn halved(format: PixelFormat, level: &Level) -> Level {
    let size = level.size.map(|side| (side / 2).max(1));
    // Which pixels a new one stands for, and how much of each: three where the side is odd.
    let parts = |at: u32, old: u32, new: u32| -> (Range<u32>, [f32; 3]) {
        let (from, to) = (at * old, (at + 1) * old);
        let first = from / new;
        let range = first..to.div_ceil(new);
        let mut shares = [0.0; 3];
        for n in range.clone() {
            let covered = to.min((n + 1) * new) - from.max(n * new);
            shares[(n - first) as usize] = covered as f32 / old as f32;
        }
        (range, shares)
    };
    let columns: Vec<_> = (0..size[0]).map(|x| parts(x, level.size[0], size[0])).collect();
    let row = level.size[0] as usize * format.bytes_per_pixel();
    let bytes = by_rows(size, format, |y| {
        let mut sums = vec![[0.0f32; 4]; size[0] as usize];
        let (rows, down) = parts(y, level.size[1], size[1]);
        for (old_y, down) in rows.zip(down) {
            let pixels = format.decode(&level.bytes[old_y as usize * row..][..row]);
            for (sum, (range, across)) in sums.iter_mut().zip(&columns) {
                for (old_x, across) in range.clone().zip(across) {
                    for (sum, c) in sum.iter_mut().zip(pixels[old_x as usize]) {
                        *sum += c * across * down;
                    }
                }
            }
        }
        sums
    });
    Level { size, bytes }
}

/// Stores the rows `make` makes, on all processors.
fn by_rows(
    [width, height]: [u32; 2],
    format: PixelFormat,
    make: impl Fn(u32) -> Vec<[f32; 4]> + Sync,
) -> Vec<u8> {
    let row = width as usize * format.bytes_per_pixel();
    let mut bytes = vec![0u8; row * height as usize];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let share = height.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (part, rows) in bytes.chunks_mut(row * share as usize).enumerate() {
            let make = &make;
            scope.spawn(move || {
                for (y, out) in rows.chunks_exact_mut(row).enumerate() {
                    out.copy_from_slice(&format.encode(&make(part as u32 * share + y as u32)));
                }
            });
        }
    });
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use laminis_color::{BlendSpace, Precision};

    #[test]
    fn a_level_is_the_average_of_the_one_before() {
        let format = PixelFormat::new(BlendSpace::Srgb, Precision::F16);
        // Three across: the middle one belongs half to nothing but the only pixel there is
        let rgba: Vec<u8> = [255, 0, 0].iter().flat_map(|&v| [v, v, v, 255]).collect();
        let made = levels(format, [3, 1], &rgba, 8192);
        assert_eq!(made.iter().map(|level| level.size).collect::<Vec<_>>(), [[3, 1], [1, 1]]);
        let [r, .., a] = format.decode(&made[1].bytes)[0];
        assert!((r - 1.0 / 3.0).abs() < 1e-3 && (a - 1.0).abs() < 1e-3);

        let white = vec![255u8; 37 * 21 * 4];
        let made = levels(format, [37, 21], &white, 16);
        assert_eq!(made[0].size, [9, 5], "larger ones are left out");
        for level in made {
            let pixels = format.decode(&level.bytes);
            assert!(pixels.iter().flatten().all(|c| (c - 1.0).abs() < 1e-2));
        }
    }

    #[test]
    fn a_turned_image_sized_unevenly_stays_on_the_canvas_it_was_on() {
        let was = Placement {
            center: Vec2::new(40.0, 70.0),
            scale: Vec2::new(-1.5, 0.5),
            rotation: 0.6,
            skew: 0.2,
        };
        let size = Vec2::new(30.0, 20.0);
        for ratio in [Vec2::new(2.0, 0.7), Vec2::splat(3.0)] {
            let now = was.sized(ratio);
            for corner in [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE] {
                let want = was.frame(size).transform_point2(corner) * ratio;
                assert!(now.frame(size).transform_point2(corner).distance(want) < 1e-3);
            }
        }
    }
}
