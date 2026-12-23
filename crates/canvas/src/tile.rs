//! Sparse 256×256 GPU tile storage, recycling pool, and Copy-on-Write (CoW) grid.
//!
//! Every layer stores only the tiles that have actually been painted (`HashMap<TileCoord, Arc<TileTexture>>`).
//! Undo/redo snapshots hold `Arc<TileTexture>` references with zero GPU copies;
//! a tile is cloned on the GPU only if a subsequent write mutates a shared tile.

use std::collections::HashMap;
use std::sync::Arc;

/// Tile edge length in pixels (256 × 256).
///
/// With `Rgba16Float` (8 bytes/pixel), each row is `256 * 8 = 2048` bytes —
/// an exact multiple of `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256), requiring
/// zero row padding during GPU/CPU transfers.
pub const TILE_SIZE: u32 = 256;

/// Internal GPU texture format for all tiles and intermediate buffers:
/// 16-bit floating-point linear RGBA with premultiplied alpha.
pub const TILE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Bytes per pixel for `TILE_FORMAT` (`Rgba16Float`).
pub const TILE_BYTES_PER_PIXEL: u32 = 8;

/// Row byte stride for a single `Rgba16Float` tile (`256 * 8 = 2048`).
pub const TILE_BYTES_PER_ROW: u32 = TILE_SIZE * TILE_BYTES_PER_PIXEL;

/// Canvas color precision mode (`8-bit` standard vs `16-bit` high dynamic range).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CanvasColorDepth {
    /// 8-bit per channel linear premultiplied RGBA (`Rgba8Unorm`, 256 KB per tile).
    #[default]
    Rgba8,
    /// 16-bit floating-point per channel linear premultiplied RGBA (`Rgba16Float`, 512 KB per tile).
    Rgba16Float,
}

impl CanvasColorDepth {
    #[inline]
    pub const fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }

    #[inline]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16Float => 8,
        }
    }

    #[inline]
    pub const fn bytes_per_row(self) -> u32 {
        TILE_SIZE * self.bytes_per_pixel()
    }

    #[inline]
    pub const fn tile_byte_size(self) -> usize {
        (self.bytes_per_row() * TILE_SIZE) as usize
    }

    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Rgba8 => "rgba8",
            Self::Rgba16Float => "rgba16f",
        }
    }

    pub fn from_tag(tag: &str) -> Self {
        match tag {
            "rgba8" => Self::Rgba8,
            _ => Self::Rgba16Float,
        }
    }
}

/// Integer tile grid coordinate `(tx, ty)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileCoord {
    pub tx: u32,
    pub ty: u32,
}

impl TileCoord {
    #[inline]
    pub const fn new(tx: u32, ty: u32) -> Self {
        Self { tx, ty }
    }

    /// Top-left pixel origin of this tile in canvas coordinates.
    #[inline]
    pub const fn pixel_origin(&self) -> (u32, u32) {
        (self.tx * TILE_SIZE, self.ty * TILE_SIZE)
    }

    /// Returns the tile coordinate containing pixel `(x, y)`.
    #[inline]
    pub const fn from_pixel(x: u32, y: u32) -> Self {
        Self {
            tx: x / TILE_SIZE,
            ty: y / TILE_SIZE,
        }
    }
}

/// Number of tiles along `(x, y)` required to cover a canvas of `width × height`.
#[inline]
pub const fn tile_grid_dims(width: u32, height: u32) -> (u32, u32) {
    let gx = width.div_ceil(TILE_SIZE);
    let gy = height.div_ceil(TILE_SIZE);
    (if gx == 0 { 1 } else { gx }, if gy == 0 { 1 } else { gy })
}

/// Returns every `TileCoord` overlapped by the canvas-space rectangle `[min_x..max_x, min_y..max_y]`,
/// clamped to the canvas dimensions `(canvas_w, canvas_h)`.
pub fn tiles_for_rect(
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    canvas_w: u32,
    canvas_h: u32,
) -> Vec<TileCoord> {
    if canvas_w == 0 || canvas_h == 0 || max_x <= 0.0 || max_y <= 0.0 {
        return Vec::new();
    }
    let x0 = (min_x.floor() as i64).clamp(0, canvas_w as i64) as u32;
    let y0 = (min_y.floor() as i64).clamp(0, canvas_h as i64) as u32;
    let x1 = (max_x.ceil() as i64).clamp(0, canvas_w as i64) as u32;
    let y1 = (max_y.ceil() as i64).clamp(0, canvas_h as i64) as u32;

    if x1 <= x0 || y1 <= y0 {
        return Vec::new();
    }

    let tx0 = x0 / TILE_SIZE;
    let ty0 = y0 / TILE_SIZE;
    let tx1 = (x1 - 1) / TILE_SIZE;
    let ty1 = (y1 - 1) / TILE_SIZE;

    let mut out = Vec::with_capacity(((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize);
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            out.push(TileCoord::new(tx, ty));
        }
    }
    out
}

/// A single GPU-resident `256 × 256` tile texture.
pub struct TileTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl TileTexture {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Canvas Tile Texture (256x256)"),
            size: wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { texture, view }
    }

    /// Clears this tile to premultiplied transparent zeros `(0, 0, 0, 0)`.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        self.clear_color(encoder, wgpu::Color::TRANSPARENT);
    }

    /// Clears this tile to an arbitrary linear premultiplied `color`.
    pub fn clear_color(&self, encoder: &mut wgpu::CommandEncoder, color: wgpu::Color) {
        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Clear Tile"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
}

/// LZ4-compressed CPU-resident tile payload (zero GPU texture).
#[derive(Clone, Debug)]
pub struct CompressedTile {
    pub color_depth: CanvasColorDepth,
    pub compressed_bytes: Vec<u8>,
}

/// Storage slot for a sparse `256 × 256` tile.
#[derive(Clone)]
pub enum TileSlot {
    /// Active GPU-resident texture.
    Gpu(Arc<TileTexture>),
    /// Uniform linear premultiplied RGBA color (zero GPU texture).
    Solid([f32; 4]),
    /// LZ4-compressed CPU-resident tile (zero GPU texture).
    Compressed(Arc<CompressedTile>),
}

/// Classifies raw linear premultiplied tile bytes into `None` (all transparent),
/// `Some(TileSlot::Solid)` (all pixels identical), or `Some(TileSlot::Compressed)` (LZ4).
pub fn compress_raw_tile(color_depth: CanvasColorDepth, raw: &[u8]) -> Option<TileSlot> {
    if raw.iter().all(|&b| b == 0) {
        return None;
    }

    match color_depth {
        CanvasColorDepth::Rgba8 => {
            if let Some(first) = raw.get(0..4)
                && raw.chunks_exact(4).all(|px| px == first)
            {
                return Some(TileSlot::Solid([
                    first[0] as f32 / 255.0,
                    first[1] as f32 / 255.0,
                    first[2] as f32 / 255.0,
                    first[3] as f32 / 255.0,
                ]));
            }
        }
        CanvasColorDepth::Rgba16Float => {
            if let Some(first) = raw.get(0..8)
                && raw.chunks_exact(8).all(|px| px == first)
            {
                let u16s: &[u16] = bytemuck::cast_slice(first);
                return Some(TileSlot::Solid([
                    crate::color::f16_to_f32(u16s[0]),
                    crate::color::f16_to_f32(u16s[1]),
                    crate::color::f16_to_f32(u16s[2]),
                    crate::color::f16_to_f32(u16s[3]),
                ]));
            }
        }
    }

    let compressed_bytes = lz4_flex::compress_prepend_size(raw);
    Some(TileSlot::Compressed(Arc::new(CompressedTile {
        color_depth,
        compressed_bytes,
    })))
}

/// Decompresses an LZ4-compressed tile back into raw linear premultiplied bytes.
pub fn decompress_tile_raw(comp: &CompressedTile) -> Option<Vec<u8>> {
    lz4_flex::decompress_size_prepended(&comp.compressed_bytes).ok()
}

/// Recycling pool of `256 × 256` GPU tiles to avoid per-stroke allocation spikes.
pub struct TilePool {
    free: Vec<TileTexture>,
    max_pooled: usize,
    format: wgpu::TextureFormat,
}

impl TilePool {
    pub fn new(max_pooled: usize, format: wgpu::TextureFormat) -> Self {
        Self {
            free: Vec::new(),
            max_pooled,
            format,
        }
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Acquires a tile without clearing its contents (caller must overwrite all pixels).
    pub fn acquire_uninitialized(&mut self, device: &wgpu::Device) -> TileTexture {
        self.free
            .pop()
            .unwrap_or_else(|| TileTexture::new(device, self.format))
    }

    /// Acquires a transparent-cleared tile ready for rendering.
    pub fn acquire(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> TileTexture {
        let tile = self.acquire_uninitialized(device);
        tile.clear(encoder);
        tile
    }

    /// Returns a tile to the pool if this `Arc` is the last owner; otherwise just decrements its refcount.
    pub fn release(&mut self, tile: Arc<TileTexture>) {
        if let Ok(owned) = Arc::try_unwrap(tile) {
            if self.free.len() < self.max_pooled {
                self.free.push(owned);
            }
        }
    }

    /// Releases an optional tile handle.
    pub fn release_opt(&mut self, tile: Option<Arc<TileTexture>>) {
        if let Some(t) = tile {
            self.release(t);
        }
    }

    /// Releases a [`TileSlot`], returning its GPU texture to the pool if it was [`TileSlot::Gpu`].
    pub fn release_slot(&mut self, slot: TileSlot) {
        if let TileSlot::Gpu(t) = slot {
            self.release(t);
        }
    }

    /// Releases an optional [`TileSlot`].
    pub fn release_slot_opt(&mut self, slot: Option<TileSlot>) {
        if let Some(s) = slot {
            self.release_slot(s);
        }
    }

    pub fn pooled_count(&self) -> usize {
        self.free.len()
    }

    /// Drops pooled tiles beyond `max_keep` so their GPU memory is freed immediately.
    pub fn shrink_to(&mut self, max_keep: usize) {
        if self.free.len() > max_keep {
            self.free.truncate(max_keep);
        }
    }
}

/// Sparse map of `TileCoord -> TileSlot` supporting zero-copy CoW snapshots,
/// zero-texture solid tiles, and LZ4 CPU-offloaded tiles.
#[derive(Clone, Default)]
pub struct SparseTileGrid {
    tiles: HashMap<TileCoord, TileSlot>,
}

impl SparseTileGrid {
    pub fn new() -> Self {
        Self {
            tiles: HashMap::new(),
        }
    }

    pub fn get(&self, coord: TileCoord) -> Option<&Arc<TileTexture>> {
        match self.tiles.get(&coord) {
            Some(TileSlot::Gpu(t)) => Some(t),
            _ => None,
        }
    }

    pub fn get_slot(&self, coord: TileCoord) -> Option<&TileSlot> {
        self.tiles.get(&coord)
    }

    pub fn contains(&self, coord: TileCoord) -> bool {
        self.tiles.contains_key(&coord)
    }

    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    pub fn coords(&self) -> impl Iterator<Item = TileCoord> + '_ {
        self.tiles.keys().copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (TileCoord, &Arc<TileTexture>)> + '_ {
        self.tiles.iter().filter_map(|(&c, s)| match s {
            TileSlot::Gpu(t) => Some((c, t)),
            _ => None,
        })
    }

    pub fn iter_slots(&self) -> impl Iterator<Item = (TileCoord, &TileSlot)> + '_ {
        self.tiles.iter().map(|(&c, s)| (c, s))
    }

    pub fn insert(&mut self, coord: TileCoord, tile: Arc<TileTexture>) -> Option<Arc<TileTexture>> {
        match self.tiles.insert(coord, TileSlot::Gpu(tile)) {
            Some(TileSlot::Gpu(prev)) => Some(prev),
            _ => None,
        }
    }

    pub fn insert_slot(&mut self, coord: TileCoord, slot: TileSlot) -> Option<TileSlot> {
        self.tiles.insert(coord, slot)
    }

    pub fn remove(&mut self, coord: TileCoord) -> Option<Arc<TileTexture>> {
        match self.tiles.remove(&coord) {
            Some(TileSlot::Gpu(prev)) => Some(prev),
            _ => None,
        }
    }

    pub fn remove_slot(&mut self, coord: TileCoord) -> Option<TileSlot> {
        self.tiles.remove(&coord)
    }

    /// Ensures `coord` holds a uniquely owned (`strong_count == 1`) GPU tile so the
    /// caller can mutate it without affecting CoW history snapshots.
    ///
    /// - Missing tile -> acquires a transparent tile from `pool`.
    /// - `Solid(color)` -> acquires a tile from `pool` and clears it with `color`.
    /// - Shared `Gpu` tile (`strong_count > 1`) -> clones via GPU copy into a pooled tile.
    /// - Already uniquely owned `Gpu` tile -> returns it in place.
    pub fn make_writable(
        &mut self,
        coord: TileCoord,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut TilePool,
    ) -> &Arc<TileTexture> {
        enum Action {
            None,
            CloneGpu(Arc<TileTexture>),
            MaterializeSolid([f32; 4]),
            AllocateEmpty,
        }

        let action = match self.tiles.get(&coord) {
            Some(TileSlot::Gpu(existing)) => {
                if Arc::strong_count(existing) > 1 {
                    Action::CloneGpu(existing.clone())
                } else {
                    Action::None
                }
            }
            Some(TileSlot::Solid(color)) => Action::MaterializeSolid(*color),
            Some(TileSlot::Compressed(_)) => Action::AllocateEmpty,
            None => Action::AllocateEmpty,
        };

        match action {
            Action::None => {}
            Action::CloneGpu(src) => {
                let dst = pool.acquire_uninitialized(device);
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &src.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &dst.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: TILE_SIZE,
                        height: TILE_SIZE,
                        depth_or_array_layers: 1,
                    },
                );
                self.tiles.insert(coord, TileSlot::Gpu(Arc::new(dst)));
            }
            Action::MaterializeSolid(color) => {
                let tile = pool.acquire_uninitialized(device);
                tile.clear_color(
                    encoder,
                    wgpu::Color {
                        r: color[0] as f64,
                        g: color[1] as f64,
                        b: color[2] as f64,
                        a: color[3] as f64,
                    },
                );
                self.tiles.insert(coord, TileSlot::Gpu(Arc::new(tile)));
            }
            Action::AllocateEmpty => {
                let fresh = pool.acquire(device, encoder);
                self.tiles.insert(coord, TileSlot::Gpu(Arc::new(fresh)));
            }
        }

        match self.tiles.get(&coord) {
            Some(TileSlot::Gpu(t)) => t,
            _ => unreachable!("tile was just ensured as Gpu"),
        }
    }

    /// Takes a zero-copy CoW snapshot of `coords` (incrementing `Arc` refcounts only).
    pub fn snapshot_tiles(&self, coords: &[TileCoord]) -> Vec<(TileCoord, Option<TileSlot>)> {
        coords
            .iter()
            .map(|&c| (c, self.tiles.get(&c).cloned()))
            .collect()
    }

    /// Swaps the given tiles into this grid, returning the previous tiles for undo/redo.
    pub fn swap_tiles(
        &mut self,
        incoming: Vec<(TileCoord, Option<TileSlot>)>,
    ) -> Vec<(TileCoord, Option<TileSlot>)> {
        let mut previous = Vec::with_capacity(incoming.len());
        for (coord, new_tile) in incoming {
            let old = match new_tile {
                Some(t) => self.tiles.insert(coord, t),
                None => self.tiles.remove(&coord),
            };
            previous.push((coord, old));
        }
        previous
    }

    /// Releases all GPU tiles in this grid back to `pool` and clears all slots.
    pub fn clear_into_pool(&mut self, pool: &mut TilePool) {
        for (_, slot) in self.tiles.drain() {
            pool.release_slot(slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_grid_dims_rounds_up() {
        assert_eq!(tile_grid_dims(256, 256), (1, 1));
        assert_eq!(tile_grid_dims(257, 512), (2, 2));
        assert_eq!(tile_grid_dims(2048, 2048), (8, 8));
        assert_eq!(tile_grid_dims(4096, 3000), (16, 12));
    }

    #[test]
    fn tiles_for_rect_covers_expected_range() {
        let tiles = tiles_for_rect(250.0, 250.0, 260.0, 260.0, 2048, 2048);
        assert_eq!(
            tiles,
            vec![
                TileCoord::new(0, 0),
                TileCoord::new(1, 0),
                TileCoord::new(0, 1),
                TileCoord::new(1, 1),
            ]
        );
    }

    #[test]
    fn tiles_for_rect_clamps_to_canvas_bounds() {
        let tiles = tiles_for_rect(-50.0, -50.0, 10.0, 10.0, 512, 512);
        assert_eq!(tiles, vec![TileCoord::new(0, 0)]);

        let out = tiles_for_rect(600.0, 600.0, 700.0, 700.0, 512, 512);
        assert!(out.is_empty());
    }

    #[test]
    fn compress_raw_tile_handles_empty_solid_and_patterned_rgba8() {
        let depth = CanvasColorDepth::Rgba8;
        let len = depth.tile_byte_size();

        // 1. All-zero -> None (empty)
        let empty = vec![0u8; len];
        assert!(compress_raw_tile(depth, &empty).is_none());

        // 2. Uniform color -> Solid
        let mut solid = Vec::with_capacity(len);
        for _ in 0..(TILE_SIZE * TILE_SIZE) {
            solid.extend_from_slice(&[255, 0, 128, 255]);
        }
        match compress_raw_tile(depth, &solid) {
            Some(TileSlot::Solid(c)) => {
                assert!((c[0] - 1.0).abs() < 1e-3);
                assert!((c[1] - 0.0).abs() < 1e-3);
                assert!((c[3] - 1.0).abs() < 1e-3);
            }
            _ => panic!("expected Solid slot"),
        }

        // 3. Patterned -> Compressed + lossless LZ4 roundtrip
        let mut pat = vec![0u8; len];
        for i in 0..(TILE_SIZE * TILE_SIZE) as usize {
            pat[i * 4] = (i % 251) as u8;
            pat[i * 4 + 3] = 255;
        }
        match compress_raw_tile(depth, &pat) {
            Some(TileSlot::Compressed(comp)) => {
                assert!(comp.compressed_bytes.len() < len);
                let restored = decompress_tile_raw(&comp).expect("decompress succeeds");
                assert_eq!(restored, pat);
            }
            _ => panic!("expected Compressed slot"),
        }
    }
}
