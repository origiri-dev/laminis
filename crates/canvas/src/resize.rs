//! Changing the size of the canvas, by adding and cutting at its edges or by scaling what is on
//! it. All layers change together, as one undo step.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{IVec2, Vec2};
use laminis_color::PixelFormat;

use crate::canvas::{Canvas, READBACK_TILES};
use crate::history::{CanvasSize, HistoryEntry, KindChange, SizeChange};
use crate::image::Placement;
use crate::layer::{LayerKind, LayerPart};
use crate::selection::{SelectionMask, StoredSelection};
use crate::smudge::ColorSmudgeEngine;
use crate::tile::{
    SparseTileGrid, TILE_PIXELS, TILE_SIZE, TileCoord, TileSlot, TileTexture, compress_raw_tile,
    tile_byte_size, tiles_for_rect,
};

/// The smallest and the largest side of a canvas.
const SIDES: std::ops::RangeInclusive<u32> = 16..=8192;

type RawTiles = HashMap<TileCoord, Vec<u8>>;

impl Canvas {
    /// Makes the canvas `width` by `height` pixels, with its old top left corner at `offset`.
    /// What is beyond the new edges is cut off.
    pub fn resize_canvas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        offset: IVec2,
    ) -> bool {
        let new = CanvasSize {
            width: width.clamp(*SIDES.start(), *SIDES.end()),
            height: height.clamp(*SIDES.start(), *SIDES.end()),
            dpi: self.dpi,
        };
        let (old, format) = (self.size(), self.pixel_format);
        if (new.width, new.height) == (old.width, old.height) && offset == IVec2::ZERO {
            return false;
        }
        let place = |was: Placement| Placement {
            center: was.center + offset.as_vec2(),
            ..was
        };
        self.change_size(device, queue, new, place, |tiles| {
            moved(tiles, format, old, new, offset)
        })
    }

    /// Cuts the canvas down to the box around the selection.
    pub fn crop_to_selection(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let Some((left, top, right, bottom)) = self.selection.bounds() else {
            return false;
        };
        let offset = -IVec2::new(left as i32, top as i32);
        self.resize_canvas(device, queue, right - left, bottom - top, offset)
    }

    /// Scales everything to a canvas of `width` by `height` pixels, at `dpi`.
    pub fn resize_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi: u32,
    ) -> bool {
        let new = CanvasSize {
            width: width.clamp(*SIDES.start(), *SIDES.end()),
            height: height.clamp(*SIDES.start(), *SIDES.end()),
            dpi: dpi.clamp(72, 1200),
        };
        let (old, format) = (self.size(), self.pixel_format);
        if new == old {
            return false;
        }
        let side = |new: u32, old: u32| new as f32 / old as f32;
        let ratio = Vec2::new(side(new.width, old.width), side(new.height, old.height));
        self.change_size(device, queue, new, |was: Placement| was.sized(ratio), |tiles| {
            if (new.width, new.height) == (old.width, old.height) {
                return tiles.clone();
            }
            scaled(tiles, format, old, new)
        })
    }

    /// Puts every grid of tiles through `change`, and the images where `place` has them.
    fn change_size(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        new: CanvasSize,
        place: impl Fn(Placement) -> Placement,
        change: impl Fn(&RawTiles) -> RawTiles,
    ) -> bool {
        if self.is_transforming() || self.is_filtering() || !self.scratch.is_empty() {
            return false;
        }
        let old = self.size();
        let format = self.pixel_format;
        let mut grids = Vec::new();
        let mut kinds = Vec::new();
        for idx in 0..self.layers.len() {
            for part in [LayerPart::Pixels, LayerPart::Mask] {
                if self.layers[idx].grid(part).is_none() {
                    continue;
                }
                // What is made of something else is made of it again
                let made = if part == LayerPart::Pixels {
                    let layer = &mut self.layers[idx];
                    let layer_id = layer.id;
                    if let Some(&placement) = layer.kind.placement() {
                        let now = layer.kind.clone().placed(place(placement));
                        let kind = std::mem::replace(&mut layer.kind, now);
                        kinds.push(KindChange { layer_id, kind });
                    }
                    let kind = layer.kind.clone();
                    self.made_tiles(device, queue, &kind, new)
                } else {
                    None
                };
                let layer = &mut self.layers[idx];
                // Tiles of one color take no room on the GPU
                if part == LayerPart::Pixels && let LayerKind::Fill { .. } = layer.kind {
                    let away = std::mem::replace(&mut layer.tiles, made.unwrap_or_default());
                    grids.push((layer.id, part, away));
                    continue;
                }
                let Some(grid) = self.layers[idx].grid(part) else {
                    continue;
                };
                let raw = self.read_grid(device, queue, grid);
                let changed = if made.is_none() { change(&raw) } else { RawTiles::new() };
                let mut resized = made.unwrap_or_default();
                for (coord, bytes) in changed {
                    let slot = match compress_raw_tile(format, &bytes) {
                        Some(TileSlot::Compressed(_)) => {
                            let tile = self.tile_pool.acquire_uninitialized(device);
                            tile.upload(queue, format, &bytes);
                            Some(TileSlot::Gpu(Arc::new(tile)))
                        }
                        slot => slot,
                    };
                    if let Some(slot) = slot {
                        resized.insert_slot(coord, slot);
                    }
                }
                // Every pixel of the old size is kept to undo this: not on the GPU
                let mut away = SparseTileGrid::new();
                for (coord, bytes) in raw {
                    if let Some(slot) = compress_raw_tile(format, &bytes) {
                        away.insert_slot(coord, slot);
                    }
                }
                let layer = &mut self.layers[idx];
                let id = layer.id;
                if let Some(grid) = layer.grid_mut(part) {
                    std::mem::replace(grid, resized).clear_into_pool(&mut self.tile_pool);
                }
                grids.push((id, part, away));
            }
        }
        self.record(HistoryEntry {
            size: Some(SizeChange { size: old, grids, kinds }),
            selection: self.selection.active.then(|| StoredSelection::of(&self.selection)),
            ..Default::default()
        });
        self.set_size(new, device, queue);
        true
    }

    /// The stored bytes of every tile of a grid.
    pub(crate) fn read_grid(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: &SparseTileGrid,
    ) -> RawTiles {
        let mut raw = RawTiles::new();
        let mut on_gpu: Vec<(TileCoord, &TileTexture)> = Vec::new();
        for (coord, slot) in grid.iter_slots() {
            if let TileSlot::Gpu(tile) = slot {
                on_gpu.push((coord, tile));
            } else {
                raw.insert(coord, self.read_slot_raw(device, queue, slot));
            }
        }
        for batch in on_gpu.chunks(READBACK_TILES) {
            let tiles: Vec<&TileTexture> = batch.iter().map(|(_, tile)| *tile).collect();
            let read = Self::read_tiles_bytes(self.pixel_format, device, queue, &tiles);
            raw.extend(batch.iter().map(|(coord, _)| *coord).zip(read));
        }
        raw
    }

    /// Adapts everything besides the layers to a new size.
    pub(crate) fn set_size(
        &mut self,
        size: CanvasSize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        (self.width, self.height, self.dpi) = (size.width, size.height, size.dpi);
        self.composite_tiles.clear_into_pool(&mut self.tile_pool);
        self.dirty_tiles.clear();
        self.smudge_engine =
            ColorSmudgeEngine::new(size.width, size.height, self.pixel_format.blend_space);
        self.selection = SelectionMask::new(size.width, size.height);
        self.sync_selection_gpu(device, queue);
        self.transform.canvas_size = Vec2::new(size.width as f32, size.height as f32);
        self.transform.fit_to_viewport();
        self.mark_all_occupied_dirty();
    }
}

/// The tiles at another place, cut to the old canvas and the new one: there may be paint in a
/// tile beyond the edge of its canvas.
fn moved(
    tiles: &RawTiles,
    format: PixelFormat,
    old: CanvasSize,
    new: CanvasSize,
    offset: IVec2,
) -> RawTiles {
    let bpp = format.bytes_per_pixel();
    let tile_size = IVec2::splat(TILE_SIZE as i32);
    let size = |size: CanvasSize| IVec2::new(size.width as i32, size.height as i32);
    let mut out = RawTiles::new();
    for (coord, bytes) in tiles {
        let corner = origin(*coord);
        // On the new canvas
        let lo = (corner + offset).max(IVec2::ZERO);
        let hi = ((corner + tile_size).min(size(old)) + offset).min(size(new));
        if lo.cmpge(hi).any() {
            continue;
        }
        let (from, to) = (lo.as_vec2(), hi.as_vec2());
        for target in tiles_for_rect(from.x, from.y, to.x, to.y, new.width, new.height) {
            let at = origin(target);
            let (lo, hi) = (lo.max(at), hi.min(at + tile_size));
            let put = out
                .entry(target)
                .or_insert_with(|| vec![0; tile_byte_size(format)]);
            let length = (hi.x - lo.x) as usize * bpp;
            for y in lo.y..hi.y {
                let start = |p: IVec2| (p.y * TILE_SIZE as i32 + p.x) as usize * bpp;
                let source = start(IVec2::new(lo.x, y) - offset - corner);
                let target = start(IVec2::new(lo.x, y) - at);
                put[target..target + length].copy_from_slice(&bytes[source..source + length]);
            }
        }
    }
    out
}

fn origin(coord: TileCoord) -> IVec2 {
    let (x, y) = coord.pixel_origin();
    IVec2::new(x as i32, y as i32)
}

/// Catmull-Rom: passes through the pixels, and keeps edges sharper than a straight line between
/// them.
fn catmull_rom(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// Which old pixels a new one is made of along one side: the first, and how much of each.
/// Beyond the edge, the last pixel goes on.
fn taps(at: u32, old: u32, new: u32) -> (u32, Vec<f32>) {
    let scale = old as f32 / new as f32;
    // Made smaller, a pixel is the average of all it stands for
    let stretch = scale.max(1.0);
    let center = (at as f32 + 0.5) * scale - 0.5;
    let first = (center - 2.0 * stretch).ceil() as i64;
    let last = (center + 2.0 * stretch).floor() as i64;
    let inside = |n: i64| n.clamp(0, i64::from(old) - 1);
    let start = inside(first);
    let mut weights = vec![0.0f32; (inside(last) - start + 1) as usize];
    for n in first..=last {
        weights[(inside(n) - start) as usize] += catmull_rom((n as f32 - center) / stretch);
    }
    let total: f32 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);
    (start as u32, weights)
}

/// Everything at another size.
fn scaled(tiles: &RawTiles, format: PixelFormat, old: CanvasSize, new: CanvasSize) -> RawTiles {
    let columns: Vec<_> = (0..new.width).map(|x| taps(x, old.width, new.width)).collect();
    let rows: Vec<_> = (0..new.height).map(|y| taps(y, old.height, new.height)).collect();
    let end = |tap: &(u32, Vec<f32>)| tap.0 + tap.1.len() as u32;

    let mut out = RawTiles::new();
    let (w, h) = (new.width as f32, new.height as f32);
    for target in tiles_for_rect(0.0, 0.0, w, h, new.width, new.height) {
        let (left, top) = target.pixel_origin();
        let columns = &columns[left as usize..new.width.min(left + TILE_SIZE) as usize];
        let rows = &rows[top as usize..new.height.min(top + TILE_SIZE) as usize];
        // The old pixels this tile is made of
        let (x0, x1) = (columns[0].0, columns.iter().map(end).max().unwrap_or(0));
        let (y0, y1) = (rows[0].0, rows.iter().map(end).max().unwrap_or(0));
        let bounds = (x0 as f32, y0 as f32, x1 as f32, y1 as f32);
        let sources: Vec<TileCoord> =
            tiles_for_rect(bounds.0, bounds.1, bounds.2, bounds.3, old.width, old.height)
                .into_iter()
                .filter(|coord| tiles.contains_key(coord))
                .collect();
        if sources.is_empty() {
            continue;
        }

        // Across first: as many rows as the old pixels have, as many columns as the tile
        let width = columns.len();
        let mut across = vec![[0.0f32; 4]; width * (y1 - y0) as usize];
        for coord in sources {
            let pixels = format.decode(&tiles[&coord]);
            let (ox, oy) = coord.pixel_origin();
            for y in oy.max(y0)..(oy + TILE_SIZE).min(y1) {
                let line = &pixels[((y - oy) * TILE_SIZE) as usize..][..TILE_SIZE as usize];
                let sums = &mut across[(y - y0) as usize * width..][..width];
                for (sum, (start, weights)) in sums.iter_mut().zip(columns) {
                    let from = ox.max(*start);
                    let to = (ox + TILE_SIZE).min(start + weights.len() as u32);
                    for x in from..to {
                        let weight = weights[(x - start) as usize];
                        for (sum, c) in sum.iter_mut().zip(line[(x - ox) as usize]) {
                            *sum += c * weight;
                        }
                    }
                }
            }
        }
        let mut pixels = vec![[0.0f32; 4]; TILE_PIXELS];
        for (y, (start, weights)) in rows.iter().enumerate() {
            for x in 0..width {
                let mut sum = [0.0f32; 4];
                for (n, weight) in weights.iter().enumerate() {
                    let row = (start - y0) as usize + n;
                    for (sum, c) in sum.iter_mut().zip(across[row * width + x]) {
                        *sum += c * weight;
                    }
                }
                // The curve overshoots at hard edges
                let alpha = sum[3].clamp(0.0, 1.0);
                let [r, g, b, _] = sum.map(|c| c.clamp(0.0, alpha));
                pixels[y * TILE_SIZE as usize + x] = [r, g, b, alpha];
            }
        }
        out.insert(target, format.encode(&pixels));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::taps;

    #[test]
    fn every_new_pixel_is_made_of_whole_ones() {
        for (old, new) in [(100, 100), (100, 37), (37, 100), (16, 8192), (8192, 16)] {
            for at in 0..new {
                let (start, weights) = taps(at, old, new);
                assert!(start + weights.len() as u32 <= old);
                assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            }
        }
        let (start, weights) = taps(5, 100, 100);
        assert_eq!(weights[(5 - start) as usize], 1.0);
    }
}
