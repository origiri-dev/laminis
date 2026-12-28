//! Central 2D GPU-first sparse-tile canvas orchestrator (`256×256` tiles + CoW undo).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use glam::{IVec2, Vec2};
use laminis_brush::{BrushEffect, BrushSettings, DabInstance};
use laminis_color::{BlendMode, PixelFormat, over};

use crate::ants::{Ants, AntsStyle, SelectionDraft};
use crate::composite_pipeline::{CompositePipeline, CursorOverlay};
use crate::dab_pipeline::DabPipeline;
use crate::filter::{
    FilterKind, FilterParams, FilterPipeline, FilterSession, expand_filter_coords,
};
use crate::flood_fill::{FillReference, FillSettings, compute_flood_fill_mask};
use crate::handles::HandleBox;
use crate::guides::{CanvasGuides, ShapeKind, generate_shape_outline_dabs};
use crate::history::{
    CanvasSize, Document, HistoryApplied, HistoryEntry, HistoryManager, KindChange, LayerOrder,
    MaskChange, OrderChange, TileChange,
};
use crate::image::EmbeddedImage;
use crate::layer::{
    Layer, LayerKind, LayerMetadata, LayerPart, effective_opacity, effective_visibility, is_effectively_locked,
};
use crate::retouch::{RetouchDab, RetouchTiles, dab_reach};
use crate::scratch::{ScratchBuffer, StrokeBlendMode, StrokeStyle};
use crate::selection::{SelectionMask, SelectionMode, StoredSelection};
use crate::smudge::ColorSmudgeEngine;
use crate::thumbnail::{LayerThumbnail, ThumbnailPipeline, reduction};
use crate::tile::{
    SparseTileGrid, TILE_PIXELS, TILE_SIZE, TileCoord, TilePool, TileSlot, TileTexture,
    compress_raw_tile, decompress_tile_raw, texture_format, tile_byte_size, tiles_for_rect,
};
use crate::transform::CanvasTransform;
use crate::transform_pipeline::{Cutout, Landing, TransformPipeline};
use crate::transform_session::{TransformParams, TransformSession};

/// How many tiles one readback buffer holds at most: 32 MiB of 16-bit tiles.
pub(crate) const READBACK_TILES: usize = 64;

/// Central 2D GPU-accelerated sparse-tile canvas engine.
///
/// - Pixels: sparse `256 × 256` premultiplied tiles in the document's [`PixelFormat`]. Everything
///   in here is computed on working values; only brush colors, images and fill colors enter
///   as sRGB, and only the screen, exports and the eyedropper leave as sRGB.
/// - Undo/Redo: zero-copy Copy-on-Write (`Arc<TileTexture>`) handle swaps.
/// - Composite cache: only visible dirty tiles are re-blended on each frame.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    pub(crate) pixel_format: PixelFormat,
    display_format: wgpu::TextureFormat,
    pub layers: Vec<Layer>,
    pub active_layer_idx: usize,
    pub next_layer_id: u32,
    pub scratch: ScratchBuffer,
    pub tile_pool: TilePool,
    pub history: HistoryManager,
    pub dab_pipeline: DabPipeline,
    pub composite_pipeline: CompositePipeline,
    pub filter_pipeline: FilterPipeline,
    pub(crate) transform_pipeline: TransformPipeline,
    thumbnail_pipeline: ThumbnailPipeline,
    pub transform: CanvasTransform,
    pub cursor: CursorOverlay,
    pub smudge_engine: ColorSmudgeEngine,
    pub selection: SelectionMask,
    /// The box around what is transformed, drawn over all but the cursor.
    pub handles: Option<HandleBox>,
    /// A selection being dragged, outlined as the selected one is.
    pub selection_draft: Option<SelectionDraft>,
    /// How far the selection is dragged: its outline is shown there.
    pub selection_offset: Option<Vec2>,
    pub ants_style: AntsStyle,
    pub ants_time: f32,
    pub transform_session: Option<TransformSession>,
    pub filter_session: Option<FilterSession>,
    pub guides: CanvasGuides,
    /// Cached per-tile composited results across all visible layers (+ active scratch).
    pub(crate) composite_tiles: SparseTileGrid,
    /// Tiles whose cached composite needs recomputation.
    pub(crate) dirty_tiles: HashSet<TileCoord>,
    /// The layer whose mask is edited instead of its pixels while it is the active one.
    pub(crate) mask_edited: Option<u32>,
    /// Tiles touched by the active in-flight stroke (for invalidation on cancel/commit).
    active_stroke_tiles: HashSet<TileCoord>,
    /// The images that layers show, also ones that only undoing brings back.
    pub(crate) images: Vec<Weak<EmbeddedImage>>,
    /// Where the last dab of a smear was, on each side of the symmetry ruler.
    smear_from: Vec<Vec2>,
}

impl Canvas {
    /// A document with one empty layer. How its colors are mixed and stored stays the
    /// same for its whole life.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        display_format: wgpu::TextureFormat,
        pixel_format: PixelFormat,
    ) -> Self {
        let base_layer = Layer::new(1, "Layer 1".into());
        let tile_pool = TilePool::new(64, texture_format(pixel_format));
        let history = HistoryManager::new(64);
        let dab_pipeline = DabPipeline::new(device, pixel_format);
        let composite_pipeline = CompositePipeline::new(device, pixel_format, display_format);
        let filter_pipeline = FilterPipeline::new(device, pixel_format);
        let transform_pipeline = TransformPipeline::new(device, pixel_format);
        let thumbnail_pipeline = ThumbnailPipeline::new(device, pixel_format);
        let transform = CanvasTransform::new(
            Vec2::new(width as f32, height as f32),
            Vec2::new(960.0, 640.0),
        );
        let smudge_engine = ColorSmudgeEngine::new(width, height, pixel_format.blend_space);

        Self {
            width,
            height,
            dpi: 350,
            pixel_format,
            display_format,
            layers: vec![base_layer],
            active_layer_idx: 0,
            next_layer_id: 2,
            scratch: ScratchBuffer::new(),
            tile_pool,
            history,
            dab_pipeline,
            composite_pipeline,
            filter_pipeline,
            transform_pipeline,
            thumbnail_pipeline,
            transform,
            cursor: CursorOverlay::default(),
            smudge_engine,
            selection: SelectionMask::new(width, height),
            handles: None,
            selection_draft: None,
            selection_offset: None,
            ants_style: AntsStyle::default(),
            ants_time: 0.0,
            transform_session: None,
            filter_session: None,
            guides: CanvasGuides::default(),
            composite_tiles: SparseTileGrid::new(),
            dirty_tiles: HashSet::new(),
            mask_edited: None,
            active_stroke_tiles: HashSet::new(),
            images: Vec::new(),
            smear_from: Vec::new(),
        }
    }

    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    pub fn active_layer(&self) -> &Layer {
        &self.layers[self.active_layer_idx]
    }

    pub fn active_layer_mut(&mut self) -> &mut Layer {
        &mut self.layers[self.active_layer_idx]
    }

    /// Uploads custom/built-in brush tip images and seamless paper grain textures to the GPU dab pipeline.
    pub fn load_brush_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tips: &[laminis_brush::GrayscaleTexture],
        grains: &[laminis_brush::GrayscaleTexture],
    ) {
        self.dab_pipeline.load_textures(device, queue, tips, grains);
    }

    /// Resolves a `BrushTipKind` to its GPU array layer index (`None` for procedural tips).
    pub fn resolve_tip_index(&self, tip: &laminis_brush::BrushTipKind) -> Option<u32> {
        match tip {
            laminis_brush::BrushTipKind::Textured { id } => self.dab_pipeline.tip_index(id),
            _ => None,
        }
    }

    /// Resolves a `PaperGrainKind` to its GPU array layer index (`None` for none/procedural).
    pub fn resolve_grain_index(&self, grain: &laminis_brush::PaperGrainKind) -> Option<u32> {
        match grain {
            laminis_brush::PaperGrainKind::Textured { id } => self.dab_pipeline.grain_index(id),
            _ => None,
        }
    }

    /// Marks every tile currently occupied by any layer or cached composite as dirty.
    pub fn mark_all_occupied_dirty(&mut self) {
        let mut coords: HashSet<TileCoord> = self.composite_tiles.coords().collect();
        for layer in &self.layers {
            coords.extend(layer.tiles.coords());
        }
        coords.extend(self.scratch.tiles.coords());
        self.dirty_tiles.extend(coords);
    }

    /// Marks the given tile coordinates dirty so they will be re-composited on demand.
    pub fn mark_tiles_dirty(&mut self, coords: impl IntoIterator<Item = TileCoord>) {
        self.dirty_tiles.extend(coords);
    }

    /// Whether painting can change the active layer: its mask if that is edited, else its pixels.
    pub fn can_paint_active_layer(&self) -> bool {
        match self.target_part() {
            LayerPart::Pixels => self.can_edit_pixels(),
            LayerPart::Mask => !is_effectively_locked(&self.layers, self.active_layer_idx),
        }
    }

    /// Whether the pixels of the active layer can be changed, whatever part of it is painted on.
    fn can_edit_pixels(&self) -> bool {
        self.active_layer().is_raster()
            && !is_effectively_locked(&self.layers, self.active_layer_idx)
    }

    fn layer_order(&self) -> LayerOrder {
        LayerOrder::of(&self.layers, self.active_layer_idx)
    }

    pub(crate) fn record(&mut self, entry: HistoryEntry) {
        self.history.push(entry, &mut self.tile_pool);
    }

    /// What painting changes on the active layer.
    pub(crate) fn target_part(&self) -> LayerPart {
        if self.is_editing_mask() {
            LayerPart::Mask
        } else {
            LayerPart::Pixels
        }
    }

    /// The tiles painting changes.
    fn target_grid(&self) -> &SparseTileGrid {
        let layer = &self.layers[self.active_layer_idx];
        layer.grid(self.target_part()).unwrap_or(&layer.tiles)
    }

    /// Whether painting keeps the outline of what is there. Only pixels have one.
    pub(crate) fn keeps_alpha(&self) -> bool {
        self.active_layer().alpha_lock && self.target_part() == LayerPart::Pixels
    }

    /// Makes what changed since `before` one undo step.
    fn record_layers(&mut self, before: LayerOrder, removed: Vec<Layer>) {
        self.record(HistoryEntry {
            order: Some(OrderChange {
                order: before,
                detached: removed,
            }),
            ..Default::default()
        });
    }

    /// Adds a new empty sparse raster layer above the active layer (or inside it if active is a folder).
    pub fn add_layer(&mut self, _device: &wgpu::Device, name: &str) -> u32 {
        self.insert_layer(LayerKind::Raster, SparseTileGrid::new(), name)
    }

    /// Adds a layer of a kind above the active one, or inside it if that is a folder, with the
    /// `tiles` that show it.
    pub(crate) fn insert_layer(&mut self, kind: LayerKind, tiles: SparseTileGrid, name: &str) -> u32 {
        let before = self.layer_order();
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let mut layer = Layer {
            kind,
            tiles,
            ..Layer::new(id, name.to_string())
        };
        let insert_idx = if let Some(active) = self.layers.get(self.active_layer_idx) {
            if active.is_folder() {
                layer.parent_id = Some(active.id);
                self.active_layer_idx
            } else {
                layer.parent_id = active.parent_id;
                (self.active_layer_idx + 1).min(self.layers.len())
            }
        } else {
            self.layers.len()
        };
        self.layers.insert(insert_idx, layer);
        self.active_layer_idx = insert_idx;
        self.record_layers(before, Vec::new());
        id
    }

    /// Adds a new organizational layer folder above the active layer.
    pub fn add_folder(&mut self, name: &str) -> u32 {
        let before = self.layer_order();
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let mut folder = Layer::new_folder(id, name.to_string());
        if let Some(active) = self.layers.get(self.active_layer_idx) {
            folder.parent_id = active.parent_id;
        }
        let insert_idx = (self.active_layer_idx + 1).min(self.layers.len());
        self.layers.insert(insert_idx, folder);
        self.active_layer_idx = insert_idx;
        self.record_layers(before, Vec::new());
        id
    }

    /// Collects `index` and all descendant indices if `layers[index]` is a folder.
    fn subtree_indices(&self, index: usize) -> Vec<usize> {
        let Some(root) = self.layers.get(index) else {
            return Vec::new();
        };
        if !root.is_folder() {
            return vec![index];
        }
        let mut folder_ids = HashSet::new();
        folder_ids.insert(root.id);
        // Iteratively expand descendant folder IDs
        loop {
            let prev_len = folder_ids.len();
            for l in &self.layers {
                if l.is_folder() {
                    if let Some(pid) = l.parent_id {
                        if folder_ids.contains(&pid) {
                            folder_ids.insert(l.id);
                        }
                    }
                }
            }
            if folder_ids.len() == prev_len {
                break;
            }
        }
        self.layers
            .iter()
            .enumerate()
            .filter(|&(i, l)| {
                i == index || l.parent_id.is_some_and(|pid| folder_ids.contains(&pid))
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn remove_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() {
            return false;
        }
        let to_remove: HashSet<usize> = self.subtree_indices(index).into_iter().collect();
        let remaining_rasters = self
            .layers
            .iter()
            .enumerate()
            .filter(|(i, l)| !to_remove.contains(i) && !l.is_folder())
            .count();
        if remaining_rasters == 0 {
            return false;
        }

        let mut indices_desc: Vec<usize> = to_remove.into_iter().collect();
        indices_desc.sort_unstable_by(|a, b| b.cmp(a));
        let before = self.layer_order();
        let mut removed = Vec::with_capacity(indices_desc.len());
        for idx in indices_desc {
            let layer = self.layers.remove(idx);
            self.dirty_tiles.extend(layer.tiles.coords());
            removed.push(layer);
        }
        if self.active_layer_idx >= self.layers.len() {
            self.active_layer_idx = self.layers.len() - 1;
        }
        self.record_layers(before, removed);
        self.mark_all_occupied_dirty();
        true
    }

    /// O(1) zero-copy CoW duplication of a raster layer (or entire folder subtree).
    pub fn duplicate_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() {
            return false;
        }
        let subtree = self.subtree_indices(index);
        if subtree.is_empty() {
            return false;
        }

        // Map original IDs inside the subtree to newly allocated IDs
        let mut id_map = std::collections::HashMap::new();
        for &i in &subtree {
            let new_id = self.next_layer_id;
            self.next_layer_id += 1;
            id_map.insert(self.layers[i].id, new_id);
        }

        let mut clones = Vec::with_capacity(subtree.len());
        for &i in &subtree {
            let src = &self.layers[i];
            let new_id = id_map[&src.id];
            let new_parent = src
                .parent_id
                .map(|pid| id_map.get(&pid).copied().unwrap_or(pid));
            let name = if i == index {
                format!("{} Copy", src.name)
            } else {
                src.name.clone()
            };
            clones.push(Layer {
                id: new_id,
                name,
                kind: src.kind.clone(),
                parent_id: new_parent,
                visible: src.visible,
                opacity: src.opacity,
                blend_mode: src.blend_mode,
                alpha_lock: src.alpha_lock,
                clip_to_below: src.clip_to_below,
                reference: false,
                locked: src.locked,
                tiles: src.tiles.clone(), // O(1) Arc refcount increment per tile!
                mask: src.mask.clone(),
            });
        }

        let before = self.layer_order();
        let insert_pos = (*subtree.iter().max().unwrap_or(&index) + 1).min(self.layers.len());
        for (offset, cloned) in clones.into_iter().enumerate() {
            self.layers.insert(insert_pos + offset, cloned);
        }
        self.active_layer_idx = (insert_pos + subtree.len() - 1).min(self.layers.len() - 1);
        self.record_layers(before, Vec::new());
        self.mark_all_occupied_dirty();
        true
    }

    /// GPU-merges raster layer `index` down onto the raster layer immediately below (`index - 1`),
    /// preserving blend mode, opacity, and clipping mask. One undo step brings both layers back.
    pub fn merge_down(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> bool {
        if index == 0 || index >= self.layers.len() {
            return false;
        }
        if self.layers[index].is_folder() || self.layers[index - 1].is_folder() {
            return false;
        }
        if is_effectively_locked(&self.layers, index - 1) {
            return false;
        }

        let before = self.layer_order();
        // Both masks become part of the pixels; undo brings back the layers with them.
        let upper_with_mask = self.layers[index].clone();
        self.hydrate_layer(index, device, queue);
        // Below, a tile of one color stays one where nothing is put on it
        self.hydrate(index - 1, false, device, queue);
        // Whatever it was, pixels are what it is now
        let lower = &mut self.layers[index - 1];
        let lower_kind = (!lower.is_raster()).then(|| KindChange {
            layer_id: lower.id,
            kind: std::mem::replace(&mut lower.kind, LayerKind::Raster),
        });
        self.bake_mask(index, device, queue);
        self.layers[index].mask = None;
        let lower = &self.layers[index - 1];
        let mut lower_coords: HashSet<TileCoord> = self.layers[index].tiles.coords().collect();
        if lower.hiding().is_some() {
            lower_coords.extend(lower.tiles.coords());
        }
        let lower_coords: Vec<TileCoord> = lower_coords.into_iter().collect();
        let lower_change = TileChange {
            layer_id: lower.id,
            part: LayerPart::Pixels,
            tiles: lower.tiles.snapshot_tiles(&lower_coords),
        };
        self.bake_mask(index - 1, device, queue);
        let lower_mask = self.layers[index - 1].mask.take().map(|mask| MaskChange {
            layer_id: self.layers[index - 1].id,
            mask: Some(mask),
        });
        let upper_opacity = self.layers[index].opacity;
        let upper_blend = self.layers[index].blend_mode;
        let upper_clipped = self.layers[index].clip_to_below;
        let upper_coords: Vec<TileCoord> = self.layers[index].tiles.coords().collect();

        if !upper_coords.is_empty() && upper_opacity > 0.001 {
            // GPU-blend each occupied upper tile onto the lower layer in a dedicated encoder
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Merge Down Encoder"),
            });
            for &coord in &upper_coords {
                if upper_clipped && !self.layers[index - 1].tiles.contains(coord) {
                    continue;
                }
                let Some(src_arc) = self.layers[index].tiles.get(coord).cloned() else {
                    continue;
                };
                let dst_tile = self.layers[index - 1].tiles.make_writable(
                    coord,
                    device,
                    &mut encoder,
                    &mut self.tile_pool,
                );
                self.composite_pipeline.merge_tile_pair(
                    device,
                    queue,
                    &mut encoder,
                    dst_tile.as_ref(),
                    src_arc.as_ref(),
                    upper_blend,
                    upper_opacity,
                    upper_clipped,
                );
            }
            queue.submit(Some(encoder.finish()));
        }

        self.layers.remove(index).release(&mut self.tile_pool);
        self.active_layer_idx = index - 1;
        self.record(HistoryEntry {
            order: Some(OrderChange {
                order: before,
                detached: vec![upper_with_mask],
            }),
            mask: lower_mask,
            kind: lower_kind,
            tiles: Some(lower_change),
            ..Default::default()
        });
        self.mark_all_occupied_dirty();
        true
    }

    /// Flattens all currently visible raster layers into a single new top raster layer ("Merged").
    pub fn merge_visible(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> u32 {
        let mut all_coords: HashSet<TileCoord> = HashSet::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.is_folder() && effective_visibility(&self.layers, i) {
                all_coords.extend(layer.tiles.coords());
            }
        }
        let mut sorted_coords: Vec<TileCoord> = all_coords.into_iter().collect();
        sorted_coords.sort_unstable();

        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let mut merged = Layer::new(id, "Merged".to_string());

        if !sorted_coords.is_empty() {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Merge Visible Encoder"),
            });
            for &coord in &sorted_coords {
                merged
                    .tiles
                    .make_writable(coord, device, &mut encoder, &mut self.tile_pool);
            }
            let targets: Vec<(TileCoord, &TileTexture)> = sorted_coords
                .iter()
                .filter_map(|&c| merged.tiles.get(c).map(|t| (c, t.as_ref())))
                .collect();
            let empty_scratch = ScratchBuffer::new();
            self.composite_pipeline.composite_tiles_batch(
                device,
                queue,
                &mut encoder,
                &targets,
                &self.layers,
                usize::MAX,
                &empty_scratch,
            );
            queue.submit(Some(encoder.finish()));
        }

        let before = self.layer_order();
        self.layers.push(merged);
        self.active_layer_idx = self.layers.len() - 1;
        self.record_layers(before, Vec::new());
        self.mark_all_occupied_dirty();
        id
    }

    /// Reorders layer `from_index` (plus descendants if it is a folder) to stack position `to_index`.
    pub fn reorder_layer(&mut self, from_index: usize, to_index: usize) -> bool {
        if from_index >= self.layers.len()
            || to_index >= self.layers.len()
            || from_index == to_index
        {
            return false;
        }
        let subtree = self.subtree_indices(from_index);
        if subtree.contains(&to_index) {
            return false;
        }

        let before = self.layer_order();
        let active_id = self.layers[self.active_layer_idx].id;
        let target_id = self.layers[to_index].id;
        let moving_up = to_index > from_index;

        // Determine new parent_id from the target slot context
        let new_parent_id = if self.layers[to_index].is_folder() && !moving_up {
            // Dropped directly beneath a folder in top-to-bottom UI -> place inside that folder
            Some(self.layers[to_index].id)
        } else {
            self.layers[to_index].parent_id
        };

        // Extract subtree preserving relative order
        let subtree_set: HashSet<usize> = subtree.iter().copied().collect();
        let mut extracted = Vec::with_capacity(subtree.len());
        let mut remaining = Vec::with_capacity(self.layers.len() - subtree.len());
        for (i, mut layer) in self.layers.drain(..).enumerate() {
            if subtree_set.contains(&i) {
                if i == from_index {
                    // Avoid parent cycles if moving a folder
                    if new_parent_id != Some(layer.id) {
                        layer.parent_id = new_parent_id;
                    }
                }
                extracted.push(layer);
            } else {
                remaining.push(layer);
            }
        }

        let target_pos = remaining
            .iter()
            .position(|l| l.id == target_id)
            .unwrap_or(remaining.len());
        let insert_pos = if moving_up {
            (target_pos + 1).min(remaining.len())
        } else {
            target_pos
        };

        for (offset, item) in extracted.into_iter().enumerate() {
            remaining.insert(insert_pos + offset, item);
        }
        self.layers = remaining;

        if let Some(new_active) = self.layers.iter().position(|l| l.id == active_id) {
            self.active_layer_idx = new_active;
        }
        self.record_layers(before, Vec::new());
        self.mark_all_occupied_dirty();
        true
    }

    pub fn rename_layer(&mut self, index: usize, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(layer) = self.layers.get_mut(index) {
            layer.name = trimmed.to_string();
            true
        } else {
            false
        }
    }

    /// Clears all pixels on raster layer `index` with full CoW undo history support.
    pub fn clear_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() || is_effectively_locked(&self.layers, index) {
            return false;
        }
        if index == self.active_layer_idx && self.is_editing_mask() {
            return self.hide_all();
        }
        if !self.layers[index].is_raster() {
            return false;
        }
        let coords: Vec<TileCoord> = self.layers[index].tiles.coords().collect();
        if coords.is_empty() {
            return false;
        }
        let layer_id = self.layers[index].id;
        let snapshot = self.layers[index].tiles.snapshot_tiles(&coords);
        self.history
            .push_tiles(layer_id, LayerPart::Pixels, snapshot, &mut self.tile_pool);
        self.layers[index].clear(&mut self.tile_pool);
        self.mark_tiles_dirty(coords);
        true
    }

    pub fn select_layer(&mut self, index: usize) {
        if index < self.layers.len() {
            self.active_layer_idx = index;
        }
    }

    pub fn set_layer_visibility(&mut self, index: usize, visible: bool) {
        if let Some(layer) = self.layers.get_mut(index) {
            if layer.visible != visible {
                layer.visible = visible;
                self.mark_all_occupied_dirty();
            }
        }
    }

    pub fn set_layer_opacity(&mut self, index: usize, opacity: f32) {
        if let Some(layer) = self.layers.get_mut(index) {
            let clamped = opacity.clamp(0.0, 1.0);
            if (layer.opacity - clamped).abs() > 1e-5 {
                layer.opacity = clamped;
                self.mark_all_occupied_dirty();
            }
        }
    }

    pub fn set_layer_blend_mode(&mut self, index: usize, mode: BlendMode) {
        if let Some(layer) = self.layers.get_mut(index) {
            if layer.blend_mode != mode {
                layer.blend_mode = mode;
                self.mark_all_occupied_dirty();
            }
        }
    }

    pub fn toggle_layer_alpha_lock(&mut self, index: usize) {
        if let Some(layer) = self.layers.get_mut(index) {
            if layer.is_raster() {
                layer.alpha_lock = !layer.alpha_lock;
            }
        }
    }

    pub fn toggle_layer_clip_to_below(&mut self, index: usize) {
        if let Some(layer) = self.layers.get_mut(index) {
            if !layer.is_folder() {
                layer.clip_to_below = !layer.clip_to_below;
                self.mark_all_occupied_dirty();
            }
        }
    }

    pub fn toggle_layer_reference(&mut self, index: usize) {
        if let Some(layer) = self.layers.get_mut(index) {
            if !layer.is_folder() {
                layer.reference = !layer.reference;
            }
        }
    }

    pub fn toggle_layer_locked(&mut self, index: usize) {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.locked = !layer.locked;
        }
    }

    pub fn toggle_folder_expanded(&mut self, index: usize) {
        if let Some(layer) = self.layers.get_mut(index) {
            if layer.is_folder() {
                let next = !layer.is_expanded();
                layer.set_expanded(next);
            }
        }
    }

    pub fn layers_metadata(&self) -> Vec<LayerMetadata> {
        self.layers.iter().map(|l| l.metadata()).collect()
    }

    /// Starts a stroke, on the active layer's mask if that is edited: there, painting shows
    /// what the mask hid, and erasing hides.
    pub fn begin_stroke(&mut self, mut style: StrokeStyle) {
        self.scratch.part = self.target_part();
        if self.scratch.part == LayerPart::Mask {
            style.mode = match style.mode {
                StrokeBlendMode::Normal => StrokeBlendMode::Erase,
                StrokeBlendMode::Erase => StrokeBlendMode::Normal,
                StrokeBlendMode::Retouch => StrokeBlendMode::Retouch,
            };
            style.wet_edge = 0.0;
        }
        self.scratch.style = style;
        self.smudge_engine.clear();
        self.smear_from.clear();
    }

    /// Renders incoming dabs of a stroke of `brush`, whatever its effect. A stroke that erases
    /// only takes away.
    pub fn render_brush(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
        brush: &BrushSettings,
    ) {
        match self.scratch.style.mode {
            StrokeBlendMode::Erase => self.render_dabs(device, queue, encoder, dabs),
            // A mask has no color to mix with
            StrokeBlendMode::Normal if self.scratch.part == LayerPart::Mask => {
                self.render_dabs(device, queue, encoder, dabs);
            }
            StrokeBlendMode::Retouch => {
                self.render_retouch(device, queue, encoder, dabs, brush.effect);
            }
            StrokeBlendMode::Normal => {
                let (smudge_rate, color_rate) = (brush.smudge_rate, brush.color_rate);
                self.render_dabs_with_smudge(
                    device, queue, encoder, dabs, smudge_rate, color_rate,
                );
            }
        }
    }

    /// Smears or blurs the active layer under incoming dabs.
    fn render_retouch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
        effect: BrushEffect,
    ) {
        if dabs.is_empty() || !self.can_paint_active_layer() {
            return;
        }
        self.hydrate_layer(self.active_layer_idx, device, queue);

        let mut retouches = Vec::with_capacity(dabs.len());
        for dab in dabs {
            for (side, dab) in self
                .with_symmetry(std::slice::from_ref(dab))
                .into_iter()
                .enumerate()
            {
                let at = Vec2::from(dab.position);
                if side == self.smear_from.len() {
                    self.smear_from.push(at);
                }
                let from = std::mem::replace(&mut self.smear_from[side], at);
                retouches.push(RetouchDab { dab, from });
            }
        }

        // The stroke's tiles start as the layer's
        let stamps: Vec<DabInstance> = retouches.iter().map(|r| r.dab).collect();
        let coords = self.dab_tiles(&stamps);
        for &coord in &coords {
            if self.scratch.tiles.contains(coord) {
                continue;
            }
            let layer_tile = self.target_grid().get(coord).cloned();
            let tile =
                self.scratch
                    .tiles
                    .make_writable(coord, device, encoder, &mut self.tile_pool);
            if let Some(layer_tile) = layer_tile {
                encoder.copy_texture_to_texture(
                    layer_tile.texture.as_image_copy(),
                    tile.texture.as_image_copy(),
                    layer_tile.texture.size(),
                );
            }
        }
        self.active_stroke_tiles.extend(&coords);
        self.dirty_tiles.extend(&coords);

        let alpha_lock = self.keeps_alpha();
        let layer = &self.layers[self.active_layer_idx];
        let targets: Vec<(TileCoord, &TileTexture)> = coords
            .iter()
            .filter_map(|&c| self.scratch.tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();
        self.dab_pipeline.retouch_tiles(
            device,
            encoder,
            &RetouchTiles {
                scratch: &self.scratch.tiles,
                layer: layer.grid(self.scratch.part).unwrap_or(&layer.tiles),
                targets: &targets,
            },
            &retouches,
            effect,
            alpha_lock,
            (self.width, self.height),
        );
    }

    /// Renders incoming stroke dabs into the affected sparse scratch tiles.
    pub fn render_dabs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
    ) {
        let dabs = self.with_symmetry(dabs);
        self.draw_dabs(device, queue, encoder, &dabs);
    }

    /// The dabs and their copies across the symmetry ruler.
    fn with_symmetry(&self, dabs: &[DabInstance]) -> Vec<DabInstance> {
        self.guides
            .symmetry
            .expand_dabs(dabs, self.width as f32, self.height as f32)
    }

    /// The tiles `dabs` may touch, in order.
    fn dab_tiles(&self, dabs: &[DabInstance]) -> Vec<TileCoord> {
        let touched: HashSet<TileCoord> = dabs
            .iter()
            .flat_map(|dab| {
                let max_r = dab_reach(dab);
                let [x, y] = dab.position;
                tiles_for_rect(
                    x - max_r,
                    y - max_r,
                    x + max_r,
                    y + max_r,
                    self.width,
                    self.height,
                )
            })
            .collect();
        let mut coords: Vec<TileCoord> = touched.into_iter().collect();
        coords.sort_unstable();
        coords
    }

    fn draw_dabs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
    ) {
        if dabs.is_empty() || !self.can_paint_active_layer() {
            return;
        }
        self.hydrate_layer(self.active_layer_idx, device, queue);

        let sorted_coords = self.dab_tiles(dabs);
        if sorted_coords.is_empty() {
            return;
        }

        // Ensure writable scratch tiles exist for every touched coordinate
        for &coord in &sorted_coords {
            self.scratch
                .tiles
                .make_writable(coord, device, encoder, &mut self.tile_pool);
            self.active_stroke_tiles.insert(coord);
            self.dirty_tiles.insert(coord);
        }

        let targets: Vec<(TileCoord, &TileTexture)> = sorted_coords
            .iter()
            .filter_map(|&c| self.scratch.tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        self.dab_pipeline.draw_to_tiles(
            device,
            queue,
            encoder,
            &targets,
            dabs,
            self.width,
            self.height,
        );
    }

    /// Renders incoming stroke dabs that mix with the paint already on the active layer
    /// ([`ColorSmudgeEngine`]). Erasing and brushes of pure color do not mix.
    pub fn render_dabs_with_smudge(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
        smudge_rate: f32,
        color_rate: f32,
    ) {
        if self.scratch.style.mode == StrokeBlendMode::Erase || (smudge_rate <= 0.0 && color_rate >= 1.0)
        {
            self.render_dabs(device, queue, encoder, dabs);
            return;
        }
        if dabs.is_empty() || !self.can_paint_active_layer() {
            return;
        }

        let mut dabs = self.with_symmetry(dabs);
        self.load_paint(device, queue, encoder, &dabs);
        let alpha_lock = self.active_layer().alpha_lock;
        for dab in &mut dabs {
            self.smudge_engine
                .blend_dab(dab, smudge_rate, color_rate, alpha_lock, &self.selection);
        }
        self.draw_dabs(device, queue, encoder, &dabs);
    }

    /// Gives the smudge engine the active layer's pixels under `dabs`, where the stroke has not
    /// been yet.
    fn load_paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
    ) {
        let layer = &self.layers[self.active_layer_idx];
        let mut on_gpu: Vec<(TileCoord, Arc<TileTexture>)> = Vec::new();
        for coord in self.dab_tiles(dabs) {
            if self.smudge_engine.has_tile(coord) {
                continue;
            }
            let pixels = match layer.tiles.get_slot(coord) {
                Some(TileSlot::Gpu(tile)) => {
                    on_gpu.push((coord, tile.clone()));
                    continue;
                }
                Some(slot) => self.slot_pixels(device, queue, slot),
                None => vec![[0.0; 4]; TILE_PIXELS],
            };
            self.smudge_engine.load_tile(coord, pixels);
        }
        if on_gpu.is_empty() {
            return;
        }

        // What `encoder` recorded so far, such as the stroke before, is part of what is read.
        let recorded = std::mem::replace(
            encoder,
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Canvas Encoder After Paint Pickup"),
            }),
        );
        queue.submit([recorded.finish()]);
        for batch in on_gpu.chunks(READBACK_TILES) {
            let tiles: Vec<&TileTexture> = batch.iter().map(|(_, tile)| tile.as_ref()).collect();
            let read = Self::read_tiles_bytes(self.pixel_format, device, queue, &tiles);
            for ((coord, _), bytes) in batch.iter().zip(read) {
                self.smudge_engine
                    .load_tile(*coord, self.pixel_format.decode(&bytes));
            }
        }
    }

    /// Commits the in-flight stroke from sparse scratch tiles into the active layer using
    /// zero-copy CoW history snapshots, then returns scratch tiles to the pool.
    pub fn commit_stroke(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        self.smudge_engine.clear();
        if self.active_stroke_tiles.is_empty() {
            self.scratch.clear(&mut self.tile_pool);
            return;
        }

        let mut coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        coords.sort_unstable();

        let style = self.scratch.style;
        let mode = style.mode;
        let alpha_lock = self.keeps_alpha();
        let part = self.scratch.part;
        if (alpha_lock && mode == StrokeBlendMode::Erase) || !self.can_paint_active_layer() {
            self.scratch.clear(&mut self.tile_pool);
            return;
        }
        let layer_id = self.layers[self.active_layer_idx].id;

        // 1. Zero-copy CoW snapshot of pre-stroke tiles into undo history
        let snapshot = self.target_grid().snapshot_tiles(&coords);
        self.history
            .push_tiles(layer_id, part, snapshot, &mut self.tile_pool);

        // 2. Bake each scratch tile into a uniquely owned layer tile
        for &coord in &coords {
            let Some(scratch_tile) = self.scratch.tiles.get(coord) else {
                continue;
            };
            // Erasing or alpha-locked painting on an already-empty tile is a no-op
            if (mode == StrokeBlendMode::Erase || alpha_lock)
                && !self.target_grid().contains(coord)
            {
                continue;
            }
            let Some(grid) = self.layers[self.active_layer_idx].grid_mut(part) else {
                continue;
            };
            let layer_tile = grid.make_writable(coord, device, encoder, &mut self.tile_pool);
            self.composite_pipeline.commit_scratch_tile(
                device,
                encoder,
                scratch_tile.as_ref(),
                layer_tile.as_ref(),
                style,
                alpha_lock,
            );
            self.dirty_tiles.insert(coord);
        }

        // 3. Return scratch tiles to the pool
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Cancels the in-flight stroke and returns scratch tiles to the pool.
    pub fn cancel_stroke(&mut self) {
        self.smudge_engine.clear();
        let coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        self.dirty_tiles.extend(coords);
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Undoes the latest step: swaps back tiles, masks, the size of the canvas, and layers
    /// that were added, removed or moved.
    /// Not during a stroke, a transform or a filter.
    pub fn undo(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.is_editing() {
            return false;
        }
        let document = Document {
            size: self.size(),
            layers: &mut self.layers,
            active_idx: &mut self.active_layer_idx,
            selection: &mut self.selection,
        };
        let applied = self.history.undo(document);
        self.show_applied(applied, device, queue)
    }

    /// Redoes the latest undone step, as [`Self::undo`] does.
    pub fn redo(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.is_editing() {
            return false;
        }
        let document = Document {
            size: self.size(),
            layers: &mut self.layers,
            active_idx: &mut self.active_layer_idx,
            selection: &mut self.selection,
        };
        let applied = self.history.redo(document);
        self.show_applied(applied, device, queue)
    }

    /// Whether an edit is in progress on the active layer.
    fn is_editing(&self) -> bool {
        self.filter_session.is_some()
            || self.transform_session.is_some()
            || !self.active_stroke_tiles.is_empty()
    }

    pub(crate) fn size(&self) -> CanvasSize {
        CanvasSize {
            width: self.width,
            height: self.height,
            dpi: self.dpi,
        }
    }

    fn show_applied(
        &mut self,
        applied: Option<HistoryApplied>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        let Some(applied) = applied else {
            return false;
        };
        if let Some(size) = applied.size {
            // Another size begins without a selection; this one had its own.
            let selection = std::mem::replace(&mut self.selection, SelectionMask::new(0, 0));
            self.set_size(size, device, queue);
            if applied.selection_changed {
                self.selection = selection;
            }
        }
        if applied.selection_changed {
            self.sync_selection_gpu(device, queue);
        }
        self.dirty_tiles.extend(applied.tiles);
        if applied.layers_changed {
            self.mark_all_occupied_dirty();
        }
        true
    }

    /// Releases all idle pooled GPU tiles (e.g. when moving a document tab to the background).
    pub fn trim_memory(&mut self) {
        self.tile_pool.shrink_to(0);
    }

    /// Brings every tile of a layer onto the GPU. Whatever edits or reads a
    /// layer's textures calls this first.
    pub fn hydrate_layer(&mut self, layer_idx: usize, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.hydrate(layer_idx, true, device, queue);
    }

    /// Makes every visible layer ready for compositing, which takes tiles of
    /// one color as they are.
    pub fn hydrate_visible_layers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for i in 0..self.layers.len() {
            if effective_visibility(&self.layers, i) {
                self.hydrate(i, false, device, queue);
            }
        }
    }

    fn hydrate(
        &mut self,
        layer_idx: usize,
        solids: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        self.restore_tiles(layer_idx, device, queue, |slot| match slot {
            TileSlot::Gpu(_) => false,
            TileSlot::Solid(_) => solids,
            TileSlot::Compressed(_) => true,
        });
    }

    /// Brings the tiles of a layer and its mask onto the GPU that `wanted` says.
    fn restore_tiles(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        wanted: impl Fn(&TileSlot) -> bool,
    ) {
        for part in [LayerPart::Pixels, LayerPart::Mask] {
            let Some(grid) = self.layers.get(layer_idx).and_then(|l| l.grid(part)) else {
                continue;
            };
            let away: Vec<(TileCoord, TileSlot)> = grid
                .iter_slots()
                .filter(|(_, slot)| wanted(slot))
                .map(|(coord, slot)| (coord, slot.clone()))
                .collect();
            let restored: Vec<(TileCoord, TileSlot)> = away
                .into_iter()
                .map(|(coord, slot)| {
                    let bytes = self.read_slot_raw(device, queue, &slot);
                    let tile = self.tile_pool.acquire_uninitialized(device);
                    tile.upload(queue, self.pixel_format, &bytes);
                    (coord, TileSlot::Gpu(Arc::new(tile)))
                })
                .collect();
            self.store_differently(layer_idx, part, restored.into_iter().map(|(c, s)| (c, Some(s))));
        }
    }

    /// Puts the same pixels into a layer in another form; `None` for transparent ones.
    fn store_differently(
        &mut self,
        layer_idx: usize,
        part: LayerPart,
        slots: impl Iterator<Item = (TileCoord, Option<TileSlot>)>,
    ) {
        let Some(grid) = self.layers[layer_idx].grid_mut(part) else {
            return;
        };
        let version = grid.version();
        for (coord, slot) in slots {
            let old = match slot {
                Some(slot) => grid.insert_slot(coord, slot),
                None => grid.remove_slot(coord),
            };
            self.tile_pool.release_slot_opt(old);
        }
        grid.keep_version(version);
    }

    /// The GPU tiles of a part of a layer, as they would be stored away from it.
    fn stored_away(
        &self,
        layer_idx: usize,
        part: LayerPart,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<(TileCoord, Option<TileSlot>)> {
        let grid = self.layers.get(layer_idx).and_then(|l| l.grid(part));
        grid.into_iter()
            .flat_map(|grid| grid.iter())
            .map(|(coord, tile)| {
                let raw = self.read_tile_raw(device, queue, tile.as_ref());
                (coord, compress_raw_tile(self.pixel_format, &raw))
            })
            .collect()
    }

    /// Offloads all GPU tiles on `layer_idx` into `Empty`, `Solid`, or LZ4 `Compressed` CPU slots.
    pub fn offload_layer(&mut self, layer_idx: usize, device: &wgpu::Device, queue: &wgpu::Queue) {
        for part in [LayerPart::Pixels, LayerPart::Mask] {
            let stored = self.stored_away(layer_idx, part, device, queue);
            if !stored.is_empty() {
                self.store_differently(layer_idx, part, stored.into_iter());
            }
        }
    }

    /// Offloads every layer and shrinks the tile pool (for background document tabs).
    pub fn offload_all_layers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for i in 0..self.layers.len() {
            self.offload_layer(i, device, queue);
        }
        self.composite_tiles.clear_into_pool(&mut self.tile_pool);
        self.history
            .offload_old_with(0, &mut self.tile_pool, |tex| {
                let raw = Self::read_tile_bytes(self.pixel_format, device, queue, tex);
                compress_raw_tile(self.pixel_format, &raw)
            });
        self.tile_pool.shrink_to(0);
    }

    /// Prunes empty/solid GPU tiles on `layer_idx` without compressing non-uniform tiles.
    pub fn prune_layer_tiles(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        for part in [LayerPart::Pixels, LayerPart::Mask] {
            let mut stored = self.stored_away(layer_idx, part, device, queue);
            stored.retain(|(_, slot)| !matches!(slot, Some(TileSlot::Compressed(_))));
            if !stored.is_empty() {
                self.store_differently(layer_idx, part, stored.into_iter());
            }
        }
    }

    /// Offloads hidden layers and older undo history to LZ4-compressed CPU memory,
    /// then trims the idle GPU tile pool.
    pub fn optimize_memory(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for i in 0..self.layers.len() {
            if !effective_visibility(&self.layers, i) {
                self.offload_layer(i, device, queue);
            }
        }
        let format = self.pixel_format;
        self.history
            .offload_old_with(128, &mut self.tile_pool, |tex| {
                let raw = Self::read_tile_bytes(format, device, queue, tex);
                compress_raw_tile(format, &raw)
            });
        self.tile_pool.shrink_to(16);
    }

    /// Checks whether any visible layer or active scratch has data at `coord`.
    fn tile_has_content(&self, coord: TileCoord) -> bool {
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.is_folder()
                || !effective_visibility(&self.layers, i)
                || effective_opacity(&self.layers, i) <= 0.001
            {
                continue;
            }
            if layer.tiles.contains(coord) {
                return true;
            }
            if i == self.active_layer_idx && self.scratch.tiles.contains(coord) {
                return true;
            }
        }
        false
    }

    /// The color of a tile that only one layer is on, in one color. It needs no texture.
    fn lone_color(&self, coord: TileCoord) -> Option<[f32; 4]> {
        if self.scratch.tiles.contains(coord) {
            return None;
        }
        let mut lone = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let opacity = effective_opacity(&self.layers, i);
            if layer.is_folder() || !effective_visibility(&self.layers, i) || opacity <= 0.001 {
                continue;
            }
            let Some(slot) = layer.tiles.get_slot(coord) else {
                continue;
            };
            let TileSlot::Solid(color) = slot else {
                return None;
            };
            let shows = match layer.hiding().and_then(|mask| mask.get_slot(coord)) {
                None => 1.0,
                Some(TileSlot::Solid(hidden)) => 1.0 - hidden[3],
                Some(_) => return None,
            };
            // Whatever way it is blended, over nothing it is itself
            if layer.clip_to_below || lone.replace(color.map(|c| c * opacity * shows)).is_some() {
                return None;
            }
        }
        lone
    }

    /// Re-composites the given tile coordinates into `self.composite_tiles`.
    fn update_composite_tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        coords: &[TileCoord],
    ) {
        if coords.is_empty() {
            return;
        }

        let mut to_blend = Vec::new();
        for &coord in coords {
            self.dirty_tiles.remove(&coord);
            if let Some(color) = self.lone_color(coord) {
                let old = self.composite_tiles.insert_slot(coord, TileSlot::Solid(color));
                self.tile_pool.release_slot_opt(old);
            } else if self.tile_has_content(coord) {
                self.composite_tiles
                    .make_writable(coord, device, encoder, &mut self.tile_pool);
                to_blend.push(coord);
            } else if let Some(old) = self.composite_tiles.remove(coord) {
                self.tile_pool.release(old);
            }
        }

        if to_blend.is_empty() {
            return;
        }

        let targets: Vec<(TileCoord, &TileTexture)> = to_blend
            .iter()
            .filter_map(|&c| self.composite_tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        self.composite_pipeline.composite_tiles_batch(
            device,
            queue,
            encoder,
            &targets,
            &self.layers,
            self.active_layer_idx,
            &self.scratch,
        );
    }

    /// Re-composites visible dirty tiles and renders the canvas + brush cursor onto `display_view`.
    pub fn composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        display_view: &wgpu::TextureView,
    ) {
        self.hydrate_visible_layers(device, queue);
        let (min_pt, max_pt) = self.transform.visible_canvas_bounds();
        let visible_coords = tiles_for_rect(
            min_pt.x,
            min_pt.y,
            max_pt.x,
            max_pt.y,
            self.width,
            self.height,
        );

        // Only re-composite dirty tiles that are actually visible in the viewport
        let dirty_visible: Vec<TileCoord> = visible_coords
            .iter()
            .copied()
            .filter(|c| self.dirty_tiles.contains(c))
            .collect();
        self.update_composite_tiles(device, queue, encoder, &dirty_visible);

        let visible_tiles: Vec<(TileCoord, &TileSlot)> = visible_coords
            .iter()
            .filter_map(|&c| Some((c, self.composite_tiles.get_slot(c)?)))
            .collect();

        let cursor_opt = if self.cursor.visible {
            Some(&self.cursor)
        } else {
            None
        };

        let ants = Ants {
            style: self.ants_style,
            time: self.ants_time,
            mask: self
                .dab_pipeline
                .active_selection_view()
                .filter(|_| self.shows_selected()),
            offset: self.selection_offset.unwrap_or_default(),
            draft: self.selection_draft.as_ref(),
        };

        self.composite_pipeline.draw_display(
            device,
            queue,
            encoder,
            display_view,
            &visible_tiles,
            &self.transform,
            cursor_opt,
            self.shows_ants().then_some(&ants),
            self.handles.as_ref(),
            Some(&self.guides),
        );
    }

    /// Renders a GPU-composited full-canvas miniature (without brush cursor) into `thumb_view`
    /// for the Navigator panel. Must be submitted in its own command encoder after `composite()`
    /// so dynamic uniform writes do not overlap.
    pub fn render_thumbnail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        thumb_view: &wgpu::TextureView,
        thumb_w: u32,
        thumb_h: u32,
    ) {
        if self.width == 0 || self.height == 0 || thumb_w == 0 || thumb_h == 0 {
            return;
        }
        // Flush any dirty tiles across the entire canvas so the miniature is always up to date
        if !self.dirty_tiles.is_empty() {
            let dirty_all: Vec<TileCoord> = self.dirty_tiles.iter().copied().collect();
            self.update_composite_tiles(device, queue, encoder, &dirty_all);
        }

        let all_tiles: Vec<(TileCoord, &TileSlot)> = self.composite_tiles.iter_slots().collect();

        let cw = self.width as f32;
        let ch = self.height as f32;
        let tw = thumb_w as f32;
        let th = thumb_h as f32;
        let scale = (tw / cw).min(th / ch);
        let thumb_transform = CanvasTransform {
            canvas_size: Vec2::new(cw, ch),
            viewport_size: Vec2::new(tw, th),
            pan: Vec2::ZERO,
            zoom: scale,
            rotation: 0.0,
            flip_x: false,
            flip_y: false,
        };

        self.composite_pipeline.draw_display(
            device,
            queue,
            encoder,
            thumb_view,
            &all_tiles,
            &thumb_transform,
            None,
            None,
            None,
            None,
        );
    }

    /// Pictures of layers by themselves, without their opacity, blending and mask, or of their
    /// masks, no larger than
    /// `max_size` pixels: every pixel is the average of those of the canvas it stands for. Waits
    /// for the GPU once. What a layer looks like changes with its tiles' version only.
    pub fn layer_thumbnails(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        parts: &[(usize, LayerPart)],
        max_size: u32,
    ) -> Vec<LayerThumbnail> {
        let reduction = reduction(self.width, self.height, max_size);
        let mut borrowed: Vec<Arc<TileTexture>> = Vec::new();
        // One tile for all that are the same color
        let mut solids: Vec<([f32; 4], Arc<TileTexture>)> = Vec::new();
        let mut layers = Vec::with_capacity(parts.len());
        for &(index, part) in parts {
            let mut tiles = Vec::new();
            let grid = self.layers[index].grid(part);
            for (coord, slot) in grid.into_iter().flat_map(|grid| grid.iter_slots()) {
                let known = match slot {
                    TileSlot::Gpu(tile) => Some(tile),
                    TileSlot::Solid(color) => solids.iter().find(|(c, _)| c == color).map(|(_, t)| t),
                    TileSlot::Compressed(_) => None,
                };
                let tile = if let Some(tile) = known {
                    tile.clone()
                } else {
                    // Put away: brought back for as long as it takes
                    let bytes = self.read_slot_raw(device, queue, slot);
                    let tile = Arc::new(self.tile_pool.acquire_uninitialized(device));
                    tile.upload(queue, self.pixel_format, &bytes);
                    match slot {
                        TileSlot::Solid(color) => solids.push((*color, tile.clone())),
                        _ => borrowed.push(tile.clone()),
                    }
                    tile
                };
                tiles.push((coord, tile));
            }
            layers.push(tiles);
        }
        let size = (self.width.div_ceil(reduction), self.height.div_ceil(reduction));
        let thumbnails = self
            .thumbnail_pipeline
            .render(device, queue, &layers, size, reduction);
        drop(layers);
        for tile in borrowed.into_iter().chain(solids.into_iter().map(|(_, tile)| tile)) {
            self.tile_pool.release(tile);
        }
        thumbnails
    }

    /// Returns the currently visible canvas region normalized to `[0.0, 1.0]` as `[x, y, w, h]`
    /// for rendering the viewport rectangle inside the Navigator panel.
    pub fn navigator_viewport_rect(&self) -> [f32; 4] {
        let cw = self.width.max(1) as f32;
        let ch = self.height.max(1) as f32;
        let (min_pt, max_pt) = self.transform.visible_canvas_bounds();
        let x0 = (min_pt.x / cw).clamp(0.0, 1.0);
        let y0 = (min_pt.y / ch).clamp(0.0, 1.0);
        let x1 = (max_pt.x / cw).clamp(0.0, 1.0);
        let y1 = (max_pt.y / ch).clamp(0.0, 1.0);
        [x0, y0, (x1 - x0).max(0.02), (y1 - y0).max(0.02)]
    }

    /// Centers the canvas viewport on the normalized canvas coordinate `(norm_x, norm_y) ∈ [0, 1]`.
    pub fn pan_to_normalized(&mut self, norm_x: f32, norm_y: f32) {
        let target_canvas = Vec2::new(
            norm_x.clamp(0.0, 1.0) * self.width as f32,
            norm_y.clamp(0.0, 1.0) * self.height as f32,
        );
        // Compute where target_canvas would appear with pan == ZERO, then shift pan so it lands on viewport center
        let mut zero_pan = self.transform;
        zero_pan.pan = Vec2::ZERO;
        let screen_at_zero = zero_pan.canvas_to_screen(target_canvas);
        let view_center = self.transform.viewport_size * 0.5;
        self.transform.pan = view_center - screen_at_zero;
    }

    /// The straight sRGB color `[r, g, b, a]` of the picture at canvas pixel `pos`; without alpha
    /// where nothing is.
    pub fn sample_color_at(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: Vec2,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let x = (pos.x.round() as i64).clamp(0, (self.width - 1) as i64) as u32;
        let y = (pos.y.round() as i64).clamp(0, (self.height - 1) as i64) as u32;
        let coord = TileCoord::from_pixel(x, y);

        if self.dirty_tiles.contains(&coord) {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Eyedropper Tile Update"),
            });
            self.update_composite_tiles(device, queue, &mut enc, &[coord]);
            queue.submit(Some(enc.finish()));
        }

        let space = self.pixel_format.blend_space;
        let tile = match self.composite_tiles.get_slot(coord) {
            Some(TileSlot::Gpu(tile)) => tile,
            Some(TileSlot::Solid(color)) => return space.leave(*color),
            _ => return [0.0; 4],
        };

        let local_x = x % TILE_SIZE;
        let local_y = y % TILE_SIZE;
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eyedropper Readback Buffer"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Eyedropper Readback Encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: local_x,
                    y: local_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                let pixel = self
                    .pixel_format
                    .decode(&view[..self.pixel_format.bytes_per_pixel()])[0];
                drop(view);
                staging_buf.unmap();
                return space.leave(pixel);
            }
        }
        [0.0; 4]
    }

    /// The working values of a stored tile, wherever it is kept.
    pub(crate) fn slot_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &TileSlot,
    ) -> Vec<[f32; 4]> {
        match slot {
            TileSlot::Solid(color) => vec![*color; TILE_PIXELS],
            slot => self
                .pixel_format
                .decode(&self.read_slot_raw(device, queue, slot)),
        }
    }

    /// The working values of one tile of a layer; transparent where it has none.
    pub(crate) fn layer_tile_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        part: LayerPart,
        coord: TileCoord,
    ) -> Vec<[f32; 4]> {
        match self.layers[layer_idx].grid(part).and_then(|g| g.get_slot(coord)) {
            Some(slot) => self.slot_pixels(device, queue, slot),
            None => vec![[0.0; 4]; TILE_PIXELS],
        }
    }

    /// The working values of one tile of a layer as its mask leaves them.
    pub(crate) fn shown_tile_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        coord: TileCoord,
    ) -> Vec<[f32; 4]> {
        let mut pixels = self.layer_tile_pixels(device, queue, layer_idx, LayerPart::Pixels, coord);
        let hiding = self.layers[layer_idx].hiding();
        if let Some(slot) = hiding.and_then(|grid| grid.get_slot(coord)) {
            for (pixel, mask) in pixels.iter_mut().zip(self.slot_pixels(device, queue, slot)) {
                *pixel = pixel.map(|c| c * (1.0 - mask[3]));
            }
        }
        pixels
    }

    /// Replaces one tile of a layer. A transparent tile is not kept.
    pub(crate) fn put_layer_tile(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        part: LayerPart,
        coord: TileCoord,
        pixels: &[[f32; 4]],
    ) {
        let slot = if pixels.iter().any(|p| p[3] > 0.0) {
            let tile = self.tile_pool.acquire_uninitialized(device);
            tile.upload(queue, self.pixel_format, &self.pixel_format.encode(pixels));
            Some(TileSlot::Gpu(Arc::new(tile)))
        } else {
            None
        };
        if let Some(grid) = self.layers[layer_idx].grid_mut(part) {
            let old = match slot {
                Some(slot) => grid.insert_slot(coord, slot),
                None => grid.remove_slot(coord),
            };
            self.tile_pool.release_slot_opt(old);
        }
        self.dirty_tiles.insert(coord);
    }

    /// Where a tile's pixels are on the canvas: `(index in the tile, x, y)`,
    /// without the part of the tile past the canvas's edges.
    pub(crate) fn tile_area(&self, coord: TileCoord) -> impl Iterator<Item = (usize, u32, u32)> + use<> {
        let (ox, oy) = coord.pixel_origin();
        let w = self.width.saturating_sub(ox).min(TILE_SIZE);
        let h = self.height.saturating_sub(oy).min(TILE_SIZE);
        (0..h)
            .flat_map(move |y| (0..w).map(move |x| ((y * TILE_SIZE + x) as usize, ox + x, oy + y)))
    }

    /// Exports the flattened composite canvas as straight sRGB RGBA8 pixels.
    pub fn export_preview_pixels(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        self.hydrate_visible_layers(device, queue);
        // Ensure every occupied dirty tile is composited
        let mut all_dirty: Vec<TileCoord> = self.dirty_tiles.iter().copied().collect();
        for layer in &self.layers {
            if layer.visible && layer.opacity > 0.001 {
                for c in layer.tiles.coords() {
                    if !self.composite_tiles.contains(c) && !all_dirty.contains(&c) {
                        all_dirty.push(c);
                    }
                }
            }
        }
        if !all_dirty.is_empty() {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Export Composite Update"),
            });
            self.update_composite_tiles(device, queue, &mut enc, &all_dirty);
            queue.submit(Some(enc.finish()));
        }

        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        let coords: Vec<TileCoord> = self.composite_tiles.coords().collect();
        let space = self.pixel_format.blend_space;
        for coord in coords {
            let Some(slot) = self.composite_tiles.get_slot(coord) else {
                continue;
            };
            let pixels = self.slot_pixels(device, queue, slot);
            for (at, x, y) in self.tile_area(coord) {
                let idx = ((y * self.width + x) * 4) as usize;
                out[idx..idx + 4].copy_from_slice(&space.leave_u8(pixels[at]));
            }
        }
        out
    }

    /// Reads an individual layer back as straight sRGB RGBA8 pixels, as its mask leaves them.
    pub fn read_layer_pixels(
        &self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        let Some(layer) = self.layers.get(layer_idx) else {
            return out;
        };
        let space = self.pixel_format.blend_space;
        for coord in layer.tiles.coords() {
            let pixels = self.shown_tile_pixels(device, queue, layer_idx, coord);
            for (at, x, y) in self.tile_area(coord) {
                let idx = ((y * self.width + x) * 4) as usize;
                out[idx..idx + 4].copy_from_slice(&space.leave_u8(pixels[at]));
            }
        }
        out
    }

    /// Uploads straight sRGB RGBA8 pixels into an individual sparse layer (skipping fully transparent tiles).
    pub fn write_layer_pixels(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba_data: &[u8],
    ) {
        if layer_idx >= self.layers.len() {
            return;
        }
        let expected_len = (self.width * self.height * 4) as usize;
        if rgba_data.len() < expected_len {
            return;
        }

        let old_coords: Vec<TileCoord> = self.layers[layer_idx].tiles.coords().collect();
        self.layers[layer_idx].clear(&mut self.tile_pool);
        self.dirty_tiles.extend(old_coords);

        let space = self.pixel_format.blend_space;
        let mut pixels = vec![[0.0f32; 4]; TILE_PIXELS];
        for coord in self.grid_coords() {
            pixels.fill([0.0; 4]);
            for (at, x, y) in self.tile_area(coord) {
                let idx = ((y * self.width + x) * 4) as usize;
                let rgba = std::array::from_fn(|c| rgba_data[idx + c]);
                pixels[at] = space.enter_u8(rgba);
            }
            self.put_layer_tile(device, queue, layer_idx, LayerPart::Pixels, coord, &pixels);
        }
    }

    /// Every tile of the canvas.
    pub(crate) fn grid_coords(&self) -> Vec<TileCoord> {
        let (width, height) = (self.width as f32, self.height as f32);
        tiles_for_rect(0.0, 0.0, width, height, self.width, self.height)
    }

    // -------------------------------------------------------------------------
    // Phase 5: Selection Mask, Flood Fill (Bucket), & Interactive Transform
    // -------------------------------------------------------------------------

    /// Uploads `self.selection` to the GPU `R8Unorm` mask texture shared by `DabPipeline`
    /// and `CompositePipeline`'s Marching Ants pass.
    pub fn sync_selection_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.selection.active && !self.selection.data.is_empty() {
            self.dab_pipeline.set_selection_mask(
                device,
                queue,
                Some((self.width, self.height, &self.selection.data)),
            );
        } else {
            self.dab_pipeline.set_selection_mask(device, queue, None);
        }
    }

    /// While its pixels are transformed a box says where they are, unless they
    /// are only moved along with it.
    fn shows_selected(&self) -> bool {
        self.selection.active && (self.transform_session.is_none() || self.selection_offset.is_some())
    }

    /// Whether there is an outline of a selection to keep moving.
    pub fn shows_ants(&self) -> bool {
        self.shows_selected() || self.selection_draft.is_some()
    }

    /// Changes what is selected, as one undo step if it is another then.
    fn change_selection(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        change: impl FnOnce(&mut SelectionMask),
    ) {
        let before = self.selection.clone();
        change(&mut self.selection);
        if self.selection == before {
            return;
        }
        self.record(HistoryEntry {
            selection: Some(StoredSelection::of(&before)),
            ..Default::default()
        });
        self.sync_selection_gpu(device, queue);
    }

    /// Moves what is selected, but none of the pixels in it.
    pub fn move_selection(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, by: IVec2) {
        self.change_selection(device, queue, |selection| *selection = selection.moved(by));
    }

    pub fn select_rect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p0: Vec2,
        p1: Vec2,
        mode: SelectionMode,
    ) {
        self.change_selection(device, queue, |selection| selection.select_rect(p0, p1, mode));
    }

    pub fn select_ellipse(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p0: Vec2,
        p1: Vec2,
        mode: SelectionMode,
    ) {
        self.change_selection(device, queue, |selection| selection.select_ellipse(p0, p1, mode));
    }

    pub fn select_lasso(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        points: &[Vec2],
        mode: SelectionMode,
    ) {
        self.change_selection(device, queue, |selection| selection.select_lasso(points, mode));
    }

    pub fn select_magic_wand(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        canvas_pos: Vec2,
        tolerance: f32,
        reference: FillReference,
        mode: SelectionMode,
    ) {
        let x = canvas_pos.x.floor() as i64;
        let y = canvas_pos.y.floor() as i64;
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let ref_rgba = self.read_reference_rgba(device, queue, reference);
        self.change_selection(device, queue, |selection| {
            selection.select_magic_wand(&ref_rgba, x as u32, y as u32, tolerance, mode);
        });
    }

    pub fn select_all(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.change_selection(device, queue, |selection| selection.select_all());
    }

    pub fn deselect(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.change_selection(device, queue, |selection| selection.deselect());
    }

    pub fn invert_selection(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.change_selection(device, queue, |selection| selection.invert());
    }

    /// Clears all pixels inside the active selection (or the whole layer if no selection is active)
    /// with full CoW undo history support.
    pub fn clear_selected_pixels(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if !self.can_paint_active_layer() {
            return false;
        }
        if !self.selection.active {
            return self.clear_layer(self.active_layer_idx);
        }
        // On a mask, what is deleted is hidden
        let (coords, deleted) = match self.target_part() {
            LayerPart::Pixels => (self.active_layer().tiles.coords().collect(), [0.0; 4]),
            LayerPart::Mask => (self.grid_coords(), [0.0, 0.0, 0.0, 1.0]),
        };
        self.edit_area(device, queue, coords, |_, _, _| deleted)
    }

    /// Reads an RGBA8 buffer for Flood Fill / Magic Wand boundary detection.
    fn read_reference_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reference: FillReference,
    ) -> Vec<u8> {
        match reference {
            FillReference::ActiveLayer => {
                self.read_layer_pixels(self.active_layer_idx, device, queue)
            }
            FillReference::ReferenceLayers => {
                let ref_indices: Vec<usize> = self
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|&(i, l)| {
                        !l.is_folder() && l.reference && effective_visibility(&self.layers, i)
                    })
                    .map(|(i, _)| i)
                    .collect();
                if ref_indices.is_empty() {
                    // Fall back to AllVisibleLayers when no reference layer is flagged
                    self.read_visible_layers_rgba_no_bg(device, queue, None)
                } else if ref_indices.len() == 1 {
                    self.read_layer_pixels(ref_indices[0], device, queue)
                } else {
                    let set: HashSet<usize> = ref_indices.into_iter().collect();
                    self.read_visible_layers_rgba_no_bg(device, queue, Some(&set))
                }
            }
            FillReference::AllVisibleLayers => {
                self.read_visible_layers_rgba_no_bg(device, queue, None)
            }
        }
    }

    /// Composites visible layers (optionally filtered to `only_indices`) onto transparent
    /// black and returns RGBA8 sRGB pixels. A fill layer that shows everywhere is left out: it has
    /// no edge to stop at, and over it, edges of its color would not be found.
    fn read_visible_layers_rgba_no_bg(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        only_indices: Option<&HashSet<usize>>,
    ) -> Vec<u8> {
        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        let mut active_indices = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            if l.is_folder() || !effective_visibility(&self.layers, i) {
                continue;
            }
            if matches!(l.kind, LayerKind::Fill { .. }) && l.hiding().is_none() {
                continue;
            }
            if let Some(filter) = only_indices {
                if !filter.contains(&i) {
                    continue;
                }
            }
            active_indices.push(i);
        }
        if active_indices.is_empty() {
            return out;
        }
        let space = self.pixel_format.blend_space;
        for coord in self.grid_coords() {
            let mut stack = vec![[0.0f32; 4]; TILE_PIXELS];
            let mut occupied = false;
            for &li in &active_indices {
                if !self.layers[li].tiles.contains(coord) {
                    continue;
                }
                occupied = true;
                let opacity = effective_opacity(&self.layers, li);
                let pixels = self.shown_tile_pixels(device, queue, li, coord);
                for (below, pixel) in stack.iter_mut().zip(pixels) {
                    *below = over(pixel.map(|c| c * opacity), *below);
                }
            }
            if occupied {
                for (at, x, y) in self.tile_area(coord) {
                    let idx = ((y * self.width + x) * 4) as usize;
                    out[idx..idx + 4].copy_from_slice(&space.leave_u8(stack[at]));
                }
            }
        }
        out
    }

    /// Executes a Flood Fill (Bucket tool) at `canvas_pos` with `fill_color` (sRGB `[r, g, b, a]`),
    /// respecting `FillSettings`, `SelectionMask`, `alpha_lock`, `locked`, and recording CoW Undo.
    pub fn flood_fill(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        canvas_pos: Vec2,
        fill_color: [f32; 4],
        settings: &FillSettings,
    ) -> bool {
        if !self.can_paint_active_layer() {
            return false;
        }
        let sx = canvas_pos.x.floor() as i64;
        let sy = canvas_pos.y.floor() as i64;
        if sx < 0 || sy < 0 || sx >= self.width as i64 || sy >= self.height as i64 {
            return false;
        }

        let ref_rgba = self.read_reference_rgba(device, queue, settings.reference);
        let sel_ref = if self.selection.active {
            Some(&self.selection)
        } else {
            None
        };
        let Some(mask) = compute_flood_fill_mask(
            &ref_rgba,
            self.width,
            self.height,
            sx as u32,
            sy as u32,
            settings,
            sel_ref,
        ) else {
            return false;
        };

        // Collect all tile coordinates touched by the fill mask so CoW Undo snapshots only those tiles
        let tiles_x = self.width.div_ceil(TILE_SIZE);
        let tiles_y = self.height.div_ceil(TILE_SIZE);
        let mut affected_coords = Vec::new();
        for ty in 0..tiles_y {
            let y0 = ty * TILE_SIZE;
            let y1 = (y0 + TILE_SIZE).min(self.height);
            for tx in 0..tiles_x {
                let x0 = tx * TILE_SIZE;
                let x1 = (x0 + TILE_SIZE).min(self.width);
                let mut any_hit = false;
                'tile_scan: for y in y0..y1 {
                    let row = (y * self.width) as usize;
                    for x in x0..x1 {
                        if mask[row + x as usize] > 0 {
                            any_hit = true;
                            break 'tile_scan;
                        }
                    }
                }
                if any_hit {
                    affected_coords.push(TileCoord::new(tx, ty));
                }
            }
        }
        if affected_coords.is_empty() {
            return false;
        }

        // A color without opacity takes away what is there
        let [r, g, b, a] = fill_color;
        let paint = self.pixel_format.blend_space.enter([r, g, b, 1.0]);
        let width = self.width;
        self.paint_area(device, queue, affected_coords, a <= 0.0, |x, y| {
            (mask[(y * width + x) as usize] > 0).then_some(paint)
        })
    }

    pub fn is_transforming(&self) -> bool {
        self.transform_session.is_some()
    }

    /// Starts an interactive Transform Session (`Ctrl+T`) on the active raster layer
    /// (lifting only pixels inside the active selection if a selection exists).
    ///
    /// On an image or text layer it is where that is that changes, whatever is selected: the
    /// session's `params` begin with that.
    pub fn begin_transform(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.begin_placing(device, queue) {
            return true;
        }
        if self.transform_session.is_some() || !self.can_edit_pixels() {
            return false;
        }
        let idx = self.active_layer_idx;
        if self.layers[idx].tiles.is_empty() {
            return false;
        }
        // Solid and compressed tiles are drawn on as textures too
        self.hydrate_layer(idx, device, queue);
        let format = self.pixel_format;
        let bpp = format.bytes_per_pixel();
        // The last quarter of a pixel is its alpha, in every format
        let covers = |pixel: &[u8]| pixel[bpp / 4 * 3..].iter().any(|&b| b != 0);

        // The box around the pixels to lift, and the tiles they are in
        let mut tiles = self.read_grid(device, queue, &self.layers[idx].tiles);
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (self.width, self.height, 0, 0);
        tiles.retain(|&coord, bytes| {
            let mut lifts = false;
            for (at, x, y) in self.tile_area(coord) {
                if covers(&bytes[at * bpp..][..bpp]) && self.lifts(x, y) {
                    (min_x, min_y) = (min_x.min(x), min_y.min(y));
                    (max_x, max_y) = (max_x.max(x + 1), max_y.max(y + 1));
                    lifts = true;
                }
            }
            lifts
        });
        if tiles.is_empty() {
            return false;
        }

        let (cutout_w, cutout_h) = (max_x - min_x, max_y - min_y);
        let mut cutout = vec![0u8; cutout_w as usize * cutout_h as usize * bpp];
        let mut base = HashMap::new();
        for (coord, mut bytes) in tiles {
            for (at, x, y) in self.tile_area(coord) {
                let pixel = &mut bytes[at * bpp..][..bpp];
                if covers(pixel) && self.lifts(x, y) {
                    let to = (y - min_y) as usize * cutout_w as usize + (x - min_x) as usize;
                    cutout[to * bpp..][..bpp].copy_from_slice(pixel);
                    pixel.fill(0);
                }
            }
            let stays = bytes.iter().any(|&b| b != 0).then(|| {
                let tile = self.tile_pool.acquire_uninitialized(device);
                tile.upload(queue, format, &bytes);
                Arc::new(tile)
            });
            base.insert(coord, stays);
        }
        let cutout = Cutout::new(device, queue, format, [cutout_w, cutout_h], &cutout);

        // Every tile of the grid, so undo and cancel also clear new ones
        let original_tiles = self.layers[idx].tiles.snapshot_tiles(&self.grid_coords());
        self.transform_session = Some(TransformSession {
            layer_index: idx,
            layer_id: self.layers[idx].id,
            original_tiles,
            base,
            cutout,
            is_placing: false,
            corner: Vec2::new(min_x as f32, min_y as f32),
            size: Vec2::new(cutout_w as f32, cutout_h as f32),
            canvas_w: self.width,
            canvas_h: self.height,
            params: TransformParams::default(),
            drawn: HashMap::new(),
            spare: Vec::new(),
        });
        true
    }

    /// Whether an edit of the active layer takes the pixel at `(x, y)`.
    pub(crate) fn lifts(&self, x: u32, y: u32) -> bool {
        !self.selection.active || self.selection.is_selected(x, y)
    }

    /// Shows the transform as `params` have it. The layer has it from then on:
    /// committing changes no pixel any more.
    pub fn update_transform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: TransformParams,
    ) -> bool {
        let Some(mut session) = self.transform_session.take() else {
            return false;
        };
        session.params = params;
        let back = session.back();
        let landing: HashSet<TileCoord> = match back {
            Some(_) => session.landing_tiles().into_iter().collect(),
            None => HashSet::new(),
        };
        let original: HashMap<TileCoord, &TileSlot> = session
            .original_tiles
            .iter()
            .filter_map(|(coord, slot)| Some((*coord, slot.as_ref()?)))
            .collect();
        // What is at a tile without the lifted pixels
        let below = |coord: TileCoord| match session.base.get(&coord) {
            _ if session.is_placing => None,
            Some(base) => base.clone(),
            None => match original.get(&coord) {
                Some(TileSlot::Gpu(tile)) => Some(tile.clone()),
                _ => None,
            },
        };

        // Where they no longer are, that is all there is
        let left: HashSet<TileCoord> = session
            .drawn
            .keys()
            .chain(session.base.keys())
            .filter(|coord| !landing.contains(coord))
            .copied()
            .collect();
        let mut slots: Vec<(TileCoord, Option<TileSlot>)> = Vec::new();
        for coord in left {
            session.spare.extend(session.drawn.remove(&coord));
            slots.push((coord, below(coord).map(TileSlot::Gpu)));
        }
        for &coord in &landing {
            let tile = session.drawn.entry(coord).or_insert_with(|| {
                let spare = session.spare.pop();
                spare.unwrap_or_else(|| Arc::new(self.tile_pool.acquire_uninitialized(device)))
            });
            slots.push((coord, Some(TileSlot::Gpu(tile.clone()))));
        }
        if let Some(back) = back {
            let bases: Vec<_> = landing.iter().map(|&coord| (coord, below(coord))).collect();
            let tiles: Vec<Landing> = bases
                .iter()
                .map(|(coord, base)| Landing {
                    coord: *coord,
                    base: base.as_deref(),
                    onto: &session.drawn[coord],
                })
                .collect();
            self.transform_pipeline
                .draw(device, queue, &session.cutout, back, &tiles);
        }

        for (coord, slot) in slots {
            if let Some(layer) = self.layers.get_mut(session.layer_index) {
                let old = match slot {
                    Some(slot) => layer.tiles.insert_slot(coord, slot),
                    None => layer.tiles.remove_slot(coord),
                };
                self.tile_pool.release_slot_opt(old);
            }
            self.dirty_tiles.insert(coord);
        }
        self.transform_session = Some(session);
        true
    }

    /// Commits the active Transform Session, pushing the pre-transform CoW snapshot to Undo history.
    pub fn commit_transform(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let Some(session) = self.transform_session.take() else {
            return false;
        };
        if session.is_placing {
            self.commit_placing(device, queue, session);
            return true;
        }
        // What is selected goes along with its pixels.
        let selection = self.selection.active.then(|| {
            let moved = self.selection.transformed(session.map());
            StoredSelection::of(&std::mem::replace(&mut self.selection, moved))
        });
        if selection.is_some() {
            self.sync_selection_gpu(device, queue);
        }
        let tiles = TileChange {
            layer_id: session.layer_id,
            part: LayerPart::Pixels,
            tiles: session.original_tiles,
        };
        let entry = HistoryEntry {
            tiles: Some(tiles),
            selection,
            ..Default::default()
        };
        self.history.push(entry, &mut self.tile_pool);
        self.mark_all_occupied_dirty();
        true
    }

    /// Cancels the active Transform Session and restores the pre-transform tiles in O(1).
    pub fn cancel_transform(&mut self) -> bool {
        let Some(session) = self.transform_session.take() else {
            return false;
        };
        if let Some(layer) = self.layers.get_mut(session.layer_index) {
            let discarded = layer.tiles.swap_tiles(session.original_tiles);
            for (_, tile) in discarded {
                self.tile_pool.release_slot_opt(tile);
            }
        }
        self.mark_all_occupied_dirty();
        true
    }

    // -------------------------------------------------------------------------
    // M2-Phase 2: GPU Tile-Shader Filters & Color Adjustments
    // -------------------------------------------------------------------------

    pub fn is_filtering(&self) -> bool {
        self.filter_session.is_some()
    }

    pub fn active_filter_params(&self) -> Option<FilterParams> {
        self.filter_session.as_ref().map(|s| s.params)
    }

    /// Starts a live non-destructive GPU filter preview session on the active raster layer.
    pub fn begin_filter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kind: FilterKind,
    ) -> bool {
        if self.filter_session.is_some()
            || self.transform_session.is_some()
            || !self.can_edit_pixels()
        {
            return false;
        }
        let idx = self.active_layer_idx;
        if self.layers[idx].tiles.is_empty() {
            return false;
        }
        self.hydrate_layer(idx, device, queue);

        let occupied: Vec<TileCoord> = self.layers[idx].tiles.coords().collect();
        let target_coords =
            expand_filter_coords(&occupied, kind.is_spatial(), self.width, self.height);
        let original_snapshot = self.layers[idx].tiles.snapshot_tiles(&target_coords);
        let source_tiles: HashMap<TileCoord, Arc<TileTexture>> = self.layers[idx]
            .tiles
            .iter()
            .map(|(c, t)| (c, Arc::clone(t)))
            .collect();
        let default_params = FilterParams::default_for(kind);

        self.filter_session = Some(FilterSession {
            layer_index: idx,
            layer_id: self.layers[idx].id,
            params: default_params,
            source_tiles,
            original_snapshot,
            target_coords,
        });

        self.update_filter(device, queue, default_params);
        true
    }

    /// Re-runs the active GPU filter against the immutable pre-filter source tiles.
    pub fn update_filter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: FilterParams,
    ) -> bool {
        let Self {
            filter_session,
            filter_pipeline,
            dab_pipeline,
            tile_pool,
            layers,
            dirty_tiles,
            width,
            height,
            ..
        } = self;

        let Some(session) = filter_session.as_mut() else {
            return false;
        };
        session.params = params;

        let results = filter_pipeline.apply_to_tiles(
            device,
            queue,
            params,
            &session.target_coords,
            &session.source_tiles,
            dab_pipeline.active_selection_view(),
            *width,
            *height,
            tile_pool,
        );

        if let Some(layer) = layers.get_mut(session.layer_index) {
            for (coord, tile) in results {
                if let Some(old) = layer.tiles.insert(coord, tile) {
                    tile_pool.release(old);
                }
                dirty_tiles.insert(coord);
            }
        }
        true
    }

    /// Commits the active filter preview, pushing the pre-filter CoW snapshot to Undo history.
    pub fn commit_filter(&mut self) -> bool {
        let Some(session) = self.filter_session.take() else {
            return false;
        };
        self.history.push_tiles(
            session.layer_id,
            LayerPart::Pixels,
            session.original_snapshot,
            &mut self.tile_pool,
        );
        self.dirty_tiles.extend(session.target_coords);
        true
    }

    /// Cancels the active filter preview and restores the pre-filter tiles in O(1).
    pub fn cancel_filter(&mut self) -> bool {
        let Some(session) = self.filter_session.take() else {
            return false;
        };
        if let Some(layer) = self.layers.get_mut(session.layer_index) {
            let discarded = layer.tiles.swap_tiles(session.original_snapshot);
            for (_, tile) in discarded {
                self.tile_pool.release_slot_opt(tile);
            }
        }
        self.dirty_tiles.extend(session.target_coords);
        true
    }

    /// Applies a one-shot filter (Invert / Grayscale) directly with CoW Undo support.
    pub fn apply_instant_filter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kind: FilterKind,
    ) -> bool {
        if self.begin_filter(device, queue, kind) {
            self.commit_filter()
        } else {
            false
        }
    }

    // -------------------------------------------------------------------------
    // M2-Phase 3: Raster Shape Tools (Line, Rectangle, Ellipse)
    // -------------------------------------------------------------------------

    /// Draws an outlined (active GPU brush dabs) or anti-aliased SDF filled raster shape
    /// onto the active layer, honoring Selection Mask, Alpha Lock, Symmetry Ruler, and CoW Undo.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_raster_shape(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kind: ShapeKind,
        start: Vec2,
        end: Vec2,
        filled: bool,
        brush_settings: &BrushSettings,
        erase: bool,
    ) -> bool {
        if self.filter_session.is_some()
            || self.transform_session.is_some()
            || !self.can_paint_active_layer()
        {
            return false;
        }

        // Outlines (and all Lines) go directly through the GPU dab pipeline for brush texture fidelity
        if !filled || kind == ShapeKind::Line {
            let mut s = brush_settings.clone();
            if erase {
                s.color = [1.0, 1.0, 1.0, 1.0];
            }
            let dabs = generate_shape_outline_dabs(kind, start, end, &s);
            if dabs.is_empty() {
                return false;
            }
            // A shape is painted, whatever the brush does
            s.effect = BrushEffect::Paint;
            self.begin_stroke(StrokeStyle::of(&s, erase));
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Raster Shape Outline Encoder"),
            });
            self.render_dabs(device, queue, &mut encoder, &dabs);
            self.commit_stroke(device, &mut encoder);
            queue.submit(Some(encoder.finish()));
            return true;
        }

        // Filled Rectangle / Ellipse: analytical anti-aliased SDF fill on touched tiles
        let lo = Vec2::new(start.x.min(end.x), start.y.min(end.y));
        let hi = Vec2::new(start.x.max(end.x), start.y.max(end.y));
        let center = (lo + hi) * 0.5;
        let half_ext = ((hi - lo) * 0.5).max(Vec2::splat(0.5));
        if (hi.x - lo.x) < 0.5 && (hi.y - lo.y) < 0.5 {
            return false;
        }

        let w_f = self.width as f32;
        let h_f = self.height as f32;

        // Compute tile coordinates covering the primary shape and all symmetry copies
        let corners = [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)];
        let mut affected_set = HashSet::new();
        let sym = self.guides.symmetry;
        if sym.is_active() {
            // Collect bounding box of all symmetry transforms of the 4 corners
            let mut min_x = f32::MAX;
            let mut min_y = f32::MAX;
            let mut max_x = f32::MIN;
            let mut max_y = f32::MIN;
            for corner in corners {
                for p in sym.inverse_points(corner, w_f, h_f) {
                    min_x = min_x.min(p.x);
                    min_y = min_y.min(p.y);
                    max_x = max_x.max(p.x);
                    max_y = max_y.max(p.y);
                }
            }
            // For radial symmetry, also expand by bounding radius around symmetry center
            if sym.mode == crate::guides::SymmetryMode::Radial {
                let sc = sym.center_px(w_f, h_f);
                let max_r = corners
                    .iter()
                    .map(|c| (*c - sc).length())
                    .fold(0.0f32, f32::max);
                min_x = min_x.min(sc.x - max_r);
                min_y = min_y.min(sc.y - max_r);
                max_x = max_x.max(sc.x + max_r);
                max_y = max_y.max(sc.y + max_r);
            }
            affected_set.extend(tiles_for_rect(
                min_x - 2.0,
                min_y - 2.0,
                max_x + 2.0,
                max_y + 2.0,
                self.width,
                self.height,
            ));
        } else {
            affected_set.extend(tiles_for_rect(
                lo.x - 2.0,
                lo.y - 2.0,
                hi.x + 2.0,
                hi.y + 2.0,
                self.width,
                self.height,
            ));
        }
        if affected_set.is_empty() {
            return false;
        }

        let mut affected_coords: Vec<TileCoord> = affected_set.into_iter().collect();
        affected_coords.sort_unstable();

        let [r, g, b, a] = brush_settings.color;
        let opacity = (a * brush_settings.opacity).clamp(0.0, 1.0);
        let paint = self.pixel_format.blend_space.enter([r, g, b, 1.0]);
        self.paint_area(device, queue, affected_coords, erase, |cx, cy| {
                let pt = Vec2::new(cx as f32 + 0.5, cy as f32 + 0.5);
                let mut min_sd = f32::MAX;
                for q_pt in sym.inverse_points(pt, w_f, h_f) {
                    let sd = match kind {
                        ShapeKind::Rect => {
                            let q = (q_pt - center).abs() - half_ext;
                            q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
                        }
                        ShapeKind::Ellipse => {
                            let np = (q_pt - center) / half_ext;
                            let k0 = np.length();
                            let k1 = (np / half_ext).length();
                            if k0 > 1e-4 {
                                k0 * (k0 - 1.0) / k1.max(1e-5)
                            } else {
                                -half_ext.x.min(half_ext.y)
                            }
                        }
                        ShapeKind::Line => f32::MAX,
                    };
                    min_sd = min_sd.min(sd);
                }

                let coverage = (0.5 - min_sd).clamp(0.0, 1.0);
                (coverage > 0.001).then(|| paint.map(|c| c * coverage * opacity))
        })
    }

    // -------------------------------------------------------------------------
    // Phase 6: Document Reset & Lossless 16-bit Tile Serialization Helpers
    // -------------------------------------------------------------------------

    /// Resets the canvas to a fresh blank document of `(width, height)` at `dpi`: an empty layer,
    /// over a fill layer if there is a `background` (straight sRGB). Its colors are
    /// mixed and stored as `pixel_format` says.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_document(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi: u32,
        background: Option<[f32; 4]>,
        pixel_format: PixelFormat,
    ) {
        let w = width.clamp(16, 8192);
        let h = height.clamp(16, 8192);
        self.transform_session = None;
        self.filter_session = None;
        self.guides.shape_preview.active = false;
        self.history.clear(&mut self.tile_pool);
        self.scratch.clear(&mut self.tile_pool);
        self.active_stroke_tiles.clear();
        self.mask_edited = None;
        self.images.clear();
        for layer in self.layers.drain(..) {
            layer.release(&mut self.tile_pool);
        }
        self.composite_tiles.clear_into_pool(&mut self.tile_pool);
        self.dirty_tiles.clear();
        if self.pixel_format != pixel_format {
            self.pixel_format = pixel_format;
            self.tile_pool = TilePool::new(64, texture_format(pixel_format));
            self.dab_pipeline = DabPipeline::new(device, pixel_format);
            self.composite_pipeline =
                CompositePipeline::new(device, pixel_format, self.display_format);
            self.filter_pipeline = FilterPipeline::new(device, pixel_format);
            self.transform_pipeline = TransformPipeline::new(device, pixel_format);
            self.thumbnail_pipeline = ThumbnailPipeline::new(device, pixel_format);
        }

        self.width = w;
        self.height = h;
        self.dpi = dpi.clamp(72, 1200);
        self.next_layer_id = 1;
        let background = background.map(|color| ("Background", LayerKind::Fill { color }));
        for (name, kind) in background.into_iter().chain([("Layer 1", LayerKind::Raster)]) {
            let layer = self.new_layer(device, queue, self.next_layer_id, kind, name);
            self.dirty_tiles.extend(layer.tiles.coords());
            self.layers.push(layer);
            self.next_layer_id += 1;
        }
        self.active_layer_idx = self.layers.len() - 1;
        self.smudge_engine = ColorSmudgeEngine::new(w, h, self.pixel_format.blend_space);
        self.selection = SelectionMask::new(w, h);
        self.selection_draft = None;
        self.selection_offset = None;
        self.handles = None;
        self.sync_selection_gpu(device, queue);

        self.transform.canvas_size = Vec2::new(w as f32, h as f32);
        self.transform.flip_x = false;
        self.transform.flip_y = false;
        self.transform.fit_to_viewport();
    }

    /// Reads raw tile bytes (`256 × 256 × bpp`) from one GPU tile for archives.
    pub fn read_tile_raw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &TileTexture,
    ) -> Vec<u8> {
        Self::read_tile_bytes(self.pixel_format, device, queue, tile)
    }

    /// Reads raw tile bytes from any [`TileSlot`] (GPU, Solid, or Compressed) without forcing a GPU upload.
    pub fn read_slot_raw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &TileSlot,
    ) -> Vec<u8> {
        match slot {
            TileSlot::Gpu(t) => self.read_tile_raw(device, queue, t.as_ref()),
            TileSlot::Compressed(comp) => decompress_tile_raw(comp)
                .unwrap_or_else(|| vec![0u8; tile_byte_size(self.pixel_format)]),
            TileSlot::Solid(color) => self.pixel_format.encode(&vec![*color; TILE_PIXELS]),
        }
    }

    fn read_tile_bytes(
        format: PixelFormat,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &TileTexture,
    ) -> Vec<u8> {
        Self::read_tiles_bytes(format, device, queue, &[tile])
            .pop()
            .unwrap_or_default()
    }

    /// Reads several tiles back, waiting for the GPU once.
    pub(crate) fn read_tiles_bytes(
        format: PixelFormat,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tiles: &[&TileTexture],
    ) -> Vec<Vec<u8>> {
        let tile_size = tile_byte_size(format);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Raw Readback Buffer"),
            size: (tile_size * tiles.len()) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tile Raw Readback Encoder"),
        });
        for (i, tile) in tiles.iter().enumerate() {
            encoder.copy_texture_to_buffer(
                tile.texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: (tile_size * i) as u64,
                        bytes_per_row: Some(TILE_SIZE * format.bytes_per_pixel() as u32),
                        rows_per_image: Some(TILE_SIZE),
                    },
                },
                wgpu::Extent3d {
                    width: TILE_SIZE,
                    height: TILE_SIZE,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        let mut out = vec![vec![0u8; tile_size]; tiles.len()];
        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                for (i, bytes) in out.iter_mut().enumerate() {
                    bytes.copy_from_slice(&view[tile_size * i..tile_size * (i + 1)]);
                }
            }
            staging.unmap();
        }
        out
    }

    /// Uploads raw tile bytes (`256 × 256 × bpp`) directly into a part of `layer_idx` at `coord`.
    pub fn write_tile_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        part: LayerPart,
        coord: TileCoord,
        raw_bytes: &[u8],
    ) {
        if layer_idx >= self.layers.len() || raw_bytes.len() != tile_byte_size(self.pixel_format) {
            return;
        }
        let tile = self.tile_pool.acquire_uninitialized(device);
        tile.upload(queue, self.pixel_format, raw_bytes);
        if let Some(grid) = self.layers[layer_idx].grid_mut(part)
            && let Some(old) = grid.insert(coord, Arc::new(tile))
        {
            self.tile_pool.release(old);
        }
        self.dirty_tiles.insert(coord);
    }

    /// Imports an RGBA8 image into a brand-new raster layer centered on the canvas.
    pub fn import_image_as_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        img_w: u32,
        img_h: u32,
        img_rgba: &[u8],
    ) {
        if img_w == 0 || img_h == 0 || img_rgba.len() < (img_w * img_h * 4) as usize {
            return;
        }
        self.add_layer(device, name);
        let idx = self.active_layer_idx;
        let mut canvas_rgba = vec![0u8; (self.width * self.height * 4) as usize];
        let off_x = ((self.width as i64 - img_w as i64) / 2).max(0) as u32;
        let off_y = ((self.height as i64 - img_h as i64) / 2).max(0) as u32;
        let copy_w = img_w.min(self.width.saturating_sub(off_x));
        let copy_h = img_h.min(self.height.saturating_sub(off_y));
        for y in 0..copy_h {
            let src_start = (y * img_w * 4) as usize;
            let dst_start = (((off_y + y) * self.width + off_x) * 4) as usize;
            let row_bytes = (copy_w * 4) as usize;
            canvas_rgba[dst_start..dst_start + row_bytes]
                .copy_from_slice(&img_rgba[src_start..src_start + row_bytes]);
        }
        self.write_layer_pixels(idx, device, queue, &canvas_rgba);
        self.mark_all_occupied_dirty();
    }
}
