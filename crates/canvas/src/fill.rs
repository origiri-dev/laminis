//! Filling areas of the active layer or its mask: the common way there, areas drawn by hand,
//! and gradients.

use std::collections::HashSet;

use glam::Vec2;
use laminis_color::{Precision, over};

use crate::canvas::Canvas;
use crate::layer::{LayerPart, is_effectively_locked};
use crate::tile::{TileCoord, tiles_for_rect};

/// The form of a gradient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GradientKind {
    /// Along the line.
    #[default]
    Linear,
    /// In circles around the start of the line.
    Radial,
}

impl GradientKind {
    pub fn from_str_id(id: &str) -> Option<Self> {
        match id {
            "linear" => Some(Self::Linear),
            "radial" => Some(Self::Radial),
            _ => None,
        }
    }
}

/// A gradient over a line on the canvas. Beyond its ends, their colors go on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gradient {
    pub kind: GradientKind,
    pub start: Vec2,
    pub end: Vec2,
    /// Straight sRGB.
    pub from: [f32; 4],
    pub to: [f32; 4],
}

impl Gradient {
    /// How far along a point is: 0 at the start, 1 at the end.
    fn at(&self, point: Vec2) -> f32 {
        let line = self.end - self.start;
        let along = match self.kind {
            GradientKind::Linear => (point - self.start).dot(line) / line.length_squared(),
            GradientKind::Radial => (point - self.start).length() / line.length(),
        };
        along.clamp(0.0, 1.0)
    }
}

/// How much of each pixel in a box an area covers.
struct Coverage {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    values: Vec<f32>,
}

impl Coverage {
    /// Everything the closed outline `points` goes around, in either direction, within a canvas.
    fn of_outline(points: &[Vec2], canvas_w: u32, canvas_h: u32) -> Option<Self> {
        const LINES: u32 = 4;
        let first = *points.first()?;
        let (lo, hi) = points
            .iter()
            .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let limit = Vec2::new(canvas_w as f32, canvas_h as f32);
        let lo = lo.floor().clamp(Vec2::ZERO, limit).as_uvec2();
        let hi = hi.ceil().clamp(Vec2::ZERO, limit).as_uvec2();
        let (width, height) = (hi.x.saturating_sub(lo.x), hi.y.saturating_sub(lo.y));
        if points.len() < 3 || width == 0 || height == 0 {
            return None;
        }
        let mut values = vec![0.0f32; (width * height) as usize];
        // Where the outline crosses a line, and whether it goes down there
        let mut crossings: Vec<(f32, i32)> = Vec::new();
        for (y, row) in values.chunks_exact_mut(width as usize).enumerate() {
            for line in 0..LINES {
                let at = lo.y as f32 + y as f32 + (line as f32 + 0.5) / LINES as f32;
                crossings.clear();
                for (n, &a) in points.iter().enumerate() {
                    let b = points[(n + 1) % points.len()];
                    if (a.y <= at) != (b.y <= at) {
                        let x = a.x + (at - a.y) / (b.y - a.y) * (b.x - a.x);
                        crossings.push((x - lo.x as f32, if a.y < b.y { 1 } else { -1 }));
                    }
                }
                crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut winding = 0;
                for pair in crossings.windows(2) {
                    winding += pair[0].1;
                    if winding != 0 {
                        cover(row, pair[0].0, pair[1].0, 1.0 / LINES as f32);
                    }
                }
            }
        }
        Some(Self {
            x: lo.x,
            y: lo.y,
            width,
            height,
            values,
        })
    }

    fn at(&self, x: u32, y: u32) -> f32 {
        let (Some(x), Some(y)) = (x.checked_sub(self.x), y.checked_sub(self.y)) else {
            return 0.0;
        };
        if x < self.width && y < self.height {
            self.values[(y * self.width + x) as usize].min(1.0)
        } else {
            0.0
        }
    }
}

/// Adds a span of a line to a row of pixels.
fn cover(row: &mut [f32], from: f32, to: f32, weight: f32) {
    let (from, to) = (from.max(0.0), to.min(row.len() as f32));
    if from >= to {
        return;
    }
    let last = (to.ceil() as usize).min(row.len());
    for (x, value) in row.iter_mut().enumerate().take(last).skip(from as usize) {
        let x = x as f32;
        *value += (to.min(x + 1.0) - from.max(x)).max(0.0) * weight;
    }
}

/// A value from -0.5 to 0.5 for each pixel, without a pattern to see.
fn noise(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9e37_79b1) ^ y.wrapping_mul(0x85eb_ca77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65535.0 - 0.5
}

impl Canvas {
    /// Changes the pixels of the edited part of the active layer in `coords`: `edit` gets where
    /// they are and what they are, and is mixed in as far as the selection goes. One undo step.
    pub(crate) fn edit_area(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coords: Vec<TileCoord>,
        edit: impl Fn(u32, u32, [f32; 4]) -> [f32; 4],
    ) -> bool {
        let idx = self.active_layer_idx;
        if coords.is_empty() || is_effectively_locked(&self.layers, idx) {
            return false;
        }
        let part = self.target_part();
        let layer = &self.layers[idx];
        let Some(grid) = layer.grid(part) else {
            return false;
        };
        let (layer_id, snapshot) = (layer.id, grid.snapshot_tiles(&coords));

        let mut changed = false;
        for &coord in &coords {
            let mut pixels = self.layer_tile_pixels(device, queue, idx, part, coord);
            let mut touched = false;
            for (at, x, y) in self.tile_area(coord) {
                let selected = f32::from(self.selection.value_at(x, y)) / 255.0;
                if selected <= 0.0 {
                    continue;
                }
                let below = pixels[at];
                let new = edit(x, y, below);
                if new != below {
                    pixels[at] =
                        std::array::from_fn(|c| below[c] + (new[c] - below[c]) * selected);
                    touched = true;
                }
            }
            if touched {
                self.put_layer_tile(device, queue, idx, part, coord, &pixels);
                changed = true;
            }
        }
        if changed {
            self.history
                .push_tiles(layer_id, part, snapshot, &mut self.tile_pool);
        }
        changed
    }

    /// Lays paint (working values) over an area, or takes away as much as its alpha. On a mask,
    /// paint shows what was hidden, and taking away hides.
    pub(crate) fn paint_area(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coords: Vec<TileCoord>,
        erase: bool,
        paint: impl Fn(u32, u32) -> Option<[f32; 4]>,
    ) -> bool {
        let on_mask = self.target_part() == LayerPart::Mask;
        let keeps_alpha = self.keeps_alpha();
        if keeps_alpha && erase {
            return false;
        }
        self.edit_area(device, queue, coords, |x, y, below| {
            let Some(paint) = paint(x, y) else {
                return below;
            };
            let alpha = paint[3];
            if on_mask && erase {
                over([0.0, 0.0, 0.0, alpha], below)
            } else if on_mask || erase {
                below.map(|c| c * (1.0 - alpha))
            } else if keeps_alpha {
                let mut mixed = over(paint.map(|c| c * below[3]), below);
                for c in 0..3 {
                    mixed[c] = paint[c] * below[3] + below[c] * (1.0 - alpha);
                }
                mixed[3] = below[3];
                mixed
            } else {
                over(paint, below)
            }
        })
    }

    /// Fills everything the closed outline `points` goes around, with smooth edges, and its
    /// copies across the symmetry ruler.
    pub fn fill_outline(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        points: &[Vec2],
        color: [f32; 4],
        erase: bool,
    ) -> bool {
        let (width, height) = (self.width, self.height);
        let symmetry = self.guides.symmetry;
        let mut outlines: Vec<Vec<Vec2>> = Vec::new();
        if symmetry.is_active() {
            for &point in points {
                let copies = symmetry.inverse_points(point, width as f32, height as f32);
                outlines.resize(copies.len(), Vec::new());
                for (outline, copy) in outlines.iter_mut().zip(copies) {
                    outline.push(copy);
                }
            }
        } else {
            outlines.push(points.to_vec());
        }
        let areas: Vec<Coverage> = outlines
            .iter()
            .filter_map(|outline| Coverage::of_outline(outline, width, height))
            .collect();
        let coords: HashSet<TileCoord> = areas
            .iter()
            .flat_map(|area| {
                let (x, y) = (area.x as f32, area.y as f32);
                let (right, bottom) = (x + area.width as f32, y + area.height as f32);
                tiles_for_rect(x, y, right, bottom, width, height)
            })
            .collect();
        let mut coords: Vec<TileCoord> = coords.into_iter().collect();
        coords.sort_unstable();
        let paint = self.pixel_format.blend_space.enter(color);
        self.paint_area(device, queue, coords, erase, |x, y| {
            let coverage = areas.iter().map(|area| area.at(x, y)).fold(0.0, f32::max);
            (coverage > 0.0).then(|| paint.map(|c| c * coverage))
        })
    }

    /// Lays a gradient over the selection, or the whole layer. On a mask it goes from shown to
    /// hidden, whatever its colors, in place of what was there.
    pub fn draw_gradient(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gradient: &Gradient,
        erase: bool,
    ) -> bool {
        if gradient.start.distance_squared(gradient.end) < 1.0 {
            return false;
        }
        let space = self.pixel_format.blend_space;
        let (from, to) = (space.enter(gradient.from), space.enter(gradient.to));
        // In 8 bits, noise finer than a step hides the bands
        let range = (0..4).map(|c| (to[c] - from[c]).abs()).fold(0.0, f32::max);
        let dither = match self.pixel_format.precision {
            Precision::U8 if range > 0.0 => (1.0 / (255.0 * range)).min(0.05),
            _ => 0.0,
        };
        let gradient = *gradient;
        let along = move |x: u32, y: u32| {
            let t = gradient.at(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
            if t > 0.0 && t < 1.0 {
                (t + noise(x, y) * dither).clamp(0.0, 1.0)
            } else {
                t
            }
        };
        let coords = self.grid_coords();
        if self.target_part() == LayerPart::Mask {
            return self.edit_area(device, queue, coords, |x, y, _| {
                [0.0, 0.0, 0.0, along(x, y)]
            });
        }
        self.paint_area(device, queue, coords, erase, |x, y| {
            let t = along(x, y);
            Some(std::array::from_fn(|c| from[c] + (to[c] - from[c]) * t))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f32, y: f32, size: f32) -> Vec<Vec2> {
        let at = |dx, dy| Vec2::new(x + dx * size, y + dy * size);
        vec![at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)]
    }

    #[test]
    fn an_outline_covers_pixels_as_far_as_it_reaches() {
        let area = Coverage::of_outline(&square(2.5, 2.0, 4.0), 100, 100).unwrap();
        assert_eq!((area.at(2, 3), area.at(3, 3), area.at(6, 3)), (0.5, 1.0, 0.5));
        assert_eq!((area.at(1, 3), area.at(4, 6), area.at(90, 90)), (0.0, 0.0, 0.0));
        let across = Coverage::of_outline(&square(-5.0, -5.0, 10.0), 100, 100).unwrap();
        assert_eq!((across.at(0, 0), across.at(5, 0)), (1.0, 0.0));
        assert!(Coverage::of_outline(&square(200.0, 0.0, 9.0), 100, 100).is_none());
    }

    #[test]
    fn a_loop_within_a_loop_leaves_no_hole() {
        let mut points = square(0.0, 0.0, 20.0);
        points.push(Vec2::ZERO);
        points.extend(square(5.0, 5.0, 10.0));
        points.push(Vec2::new(5.0, 5.0));
        let area = Coverage::of_outline(&points, 100, 100).unwrap();
        assert_eq!((area.at(10, 10), area.at(2, 10)), (1.0, 1.0));
    }
}
