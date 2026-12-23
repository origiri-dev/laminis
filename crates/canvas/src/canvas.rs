//! Central 2D GPU-first sparse-tile canvas orchestrator (`256×256` `Rgba16Float` linear + CoW undo).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::Vec2;
use laminis_brush::{BrushSettings, DabInstance};

use crate::color::{
    f16_premul_to_rgba8_srgb, f16_premul_to_srgb_f32, f16_to_f32, f32_to_f16, linear_to_srgb,
    rgba8_srgb_to_f16_premul, srgb_to_linear,
};
use crate::composite_pipeline::{CanvasBackground, CompositePipeline, CursorOverlay};
use crate::dab_pipeline::DabPipeline;
use crate::filter::{FilterKind, FilterParams, FilterPipeline, FilterSession, expand_filter_coords};
use crate::flood_fill::{FillReference, FillSettings, compute_flood_fill_mask};
use crate::guides::{CanvasGuides, ShapeKind, generate_shape_outline_dabs};
use crate::history::HistoryManager;
use crate::layer::{
    BlendMode, Layer, LayerMetadata, effective_opacity, effective_visibility,
    is_effectively_locked,
};
use crate::scratch::{ScratchBuffer, StrokeBlendMode};
use crate::selection::{SelectionMask, SelectionMode};
use crate::smudge::ColorSmudgeEngine;
use crate::tile::{
    CanvasColorDepth, SparseTileGrid, TILE_SIZE, TileCoord, TilePool, TileSlot, TileTexture,
    compress_raw_tile, decompress_tile_raw,
    tiles_for_rect,
};
use crate::transform::CanvasTransform;
use crate::transform_session::{TransformParams, TransformSession};

/// Central 2D GPU-accelerated sparse-tile canvas engine.
///
/// - Internal pixel representation: `256 × 256` sparse `Rgba16Float` linear premultiplied tiles.
/// - Undo/Redo: zero-copy Copy-on-Write (`Arc<TileTexture>`) handle swaps.
/// - Composite cache: only visible dirty tiles are re-blended on each frame.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    pub color_depth: CanvasColorDepth,
    pub format: wgpu::TextureFormat,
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
    pub transform: CanvasTransform,
    pub background: CanvasBackground,
    pub cursor: CursorOverlay,
    pub smudge_engine: ColorSmudgeEngine,
    pub selection: SelectionMask,
    pub ants_time: f32,
    pub transform_session: Option<TransformSession>,
    pub filter_session: Option<FilterSession>,
    pub guides: CanvasGuides,
    /// Cached per-tile composited results across all visible layers (+ active scratch).
    composite_tiles: SparseTileGrid,
    /// Tiles whose cached composite needs recomputation.
    dirty_tiles: HashSet<TileCoord>,
    /// Tiles touched by the active in-flight stroke (for invalidation on cancel/commit).
    active_stroke_tiles: HashSet<TileCoord>,
}

impl Canvas {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        display_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_with_depth(
            device,
            width,
            height,
            display_format,
            CanvasColorDepth::Rgba16Float,
        )
    }

    pub fn new_with_depth(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        display_format: wgpu::TextureFormat,
        color_depth: CanvasColorDepth,
    ) -> Self {
        let tile_format = color_depth.wgpu_format();
        let base_layer = Layer::new(1, "Layer 1".into());
        let tile_pool = TilePool::new(64, tile_format);
        let history = HistoryManager::new(64);
        let dab_pipeline = DabPipeline::new(device, tile_format);
        let composite_pipeline = CompositePipeline::new(device, tile_format, display_format);
        let filter_pipeline = FilterPipeline::new(device, tile_format);
        let transform = CanvasTransform::new(
            Vec2::new(width as f32, height as f32),
            Vec2::new(960.0, 640.0),
        );
        let smudge_engine = ColorSmudgeEngine::new(width, height);

        Self {
            width,
            height,
            dpi: 350,
            color_depth,
            format: tile_format,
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
            transform,
            background: CanvasBackground::White,
            cursor: CursorOverlay::default(),
            smudge_engine,
            selection: SelectionMask::new(width, height),
            ants_time: 0.0,
            transform_session: None,
            filter_session: None,
            guides: CanvasGuides::default(),
            composite_tiles: SparseTileGrid::new(),
            dirty_tiles: HashSet::new(),
            active_stroke_tiles: HashSet::new(),
        }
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

    /// Returns true if the active layer can receive brush strokes (raster & unlocked).
    pub fn can_paint_active_layer(&self) -> bool {
        !is_effectively_locked(&self.layers, self.active_layer_idx)
    }

    /// Adds a new empty sparse raster layer above the active layer (or inside it if active is a folder).
    pub fn add_layer(&mut self, _device: &wgpu::Device, name: &str) -> u32 {
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let mut layer = Layer::new(id, name.to_string());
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
        id
    }

    /// Adds a new organizational layer folder above the active layer.
    pub fn add_folder(&mut self, name: &str) -> u32 {
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let mut folder = Layer::new_folder(id, name.to_string());
        if let Some(active) = self.layers.get(self.active_layer_idx) {
            folder.parent_id = active.parent_id;
        }
        let insert_idx = (self.active_layer_idx + 1).min(self.layers.len());
        self.layers.insert(insert_idx, folder);
        self.active_layer_idx = insert_idx;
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
        for idx in indices_desc {
            let mut removed = self.layers.remove(idx);
            let affected: Vec<TileCoord> = removed.tiles.coords().collect();
            self.history.prune_layer(removed.id, &mut self.tile_pool);
            removed.clear(&mut self.tile_pool);
            self.mark_tiles_dirty(affected);
        }
        if self.active_layer_idx >= self.layers.len() {
            self.active_layer_idx = self.layers.len() - 1;
        }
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
                kind: src.kind,
                parent_id: new_parent,
                visible: src.visible,
                opacity: src.opacity,
                blend_mode: src.blend_mode,
                alpha_lock: src.alpha_lock,
                clip_to_below: src.clip_to_below,
                reference: false,
                locked: src.locked,
                tiles: src.tiles.clone(), // O(1) Arc refcount increment per tile!
            });
        }

        let insert_pos = (*subtree.iter().max().unwrap_or(&index) + 1).min(self.layers.len());
        for (offset, cloned) in clones.into_iter().enumerate() {
            self.layers.insert(insert_pos + offset, cloned);
        }
        self.active_layer_idx = (insert_pos + subtree.len() - 1).min(self.layers.len() - 1);
        self.mark_all_occupied_dirty();
        true
    }

    /// GPU-merges raster layer `index` down onto the raster layer immediately below (`index - 1`),
    /// preserving blend mode, opacity, and clipping mask, with CoW undo snapshot on the target layer.
    pub fn merge_down(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
    ) -> bool {
        if index == 0 || index >= self.layers.len() {
            return false;
        }
        if self.layers[index].is_folder() || self.layers[index - 1].is_folder() {
            return false;
        }
        self.hydrate_layer(index, device, queue);
        self.hydrate_layer(index - 1, device, queue);
        if is_effectively_locked(&self.layers, index - 1) {
            return false;
        }

        let upper_opacity = self.layers[index].opacity;
        let upper_blend = self.layers[index].blend_mode;
        let upper_clipped = self.layers[index].clip_to_below;
        let upper_coords: Vec<TileCoord> = self.layers[index].tiles.coords().collect();

        if !upper_coords.is_empty() && upper_opacity > 0.001 {
            // 1. Record CoW undo snapshot on the lower target layer
            let lower_id = self.layers[index - 1].id;
            let snapshot = self.layers[index - 1].tiles.snapshot_tiles(&upper_coords);
            self.history
                .push_tiles(lower_id, snapshot, &mut self.tile_pool);

            // 2. GPU-blend each occupied upper tile onto the lower layer in a dedicated encoder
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

        // 3. Remove upper layer
        let mut removed = self.layers.remove(index);
        self.history.prune_layer(removed.id, &mut self.tile_pool);
        removed.clear(&mut self.tile_pool);
        self.active_layer_idx = index - 1;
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

        self.layers.push(merged);
        self.active_layer_idx = self.layers.len() - 1;
        self.mark_all_occupied_dirty();
        id
    }

    /// Reorders layer `from_index` (plus descendants if it is a folder) to stack position `to_index`.
    pub fn reorder_layer(&mut self, from_index: usize, to_index: usize) -> bool {
        if from_index >= self.layers.len() || to_index >= self.layers.len() || from_index == to_index {
            return false;
        }
        let subtree = self.subtree_indices(from_index);
        if subtree.contains(&to_index) {
            return false;
        }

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
        let coords: Vec<TileCoord> = self.layers[index].tiles.coords().collect();
        if coords.is_empty() {
            return false;
        }
        let layer_id = self.layers[index].id;
        let snapshot = self.layers[index].tiles.snapshot_tiles(&coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);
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
            if !layer.is_folder() {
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

    /// Configures the stroke blend mode (`Normal` or `Erase`) at stroke start.
    pub fn begin_stroke(&mut self, mode: StrokeBlendMode) {
        self.scratch.mode = mode;
    }

    /// Renders incoming stroke dabs into the affected sparse scratch tiles.
    pub fn render_dabs(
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

        let expanded_storage;
        let effective_dabs: &[DabInstance] = if self.guides.symmetry.is_active() {
            expanded_storage =
                self.guides
                    .symmetry
                    .expand_dabs(dabs, self.width as f32, self.height as f32);
            &expanded_storage
        } else {
            dabs
        };

        let mut touched: HashSet<TileCoord> = HashSet::new();
        for dab in effective_dabs {
            let max_r = dab.radius * dab.aspect_ratio.max(1.0) + 2.0;
            let coords = tiles_for_rect(
                dab.position[0] - max_r,
                dab.position[1] - max_r,
                dab.position[0] + max_r,
                dab.position[1] + max_r,
                self.width,
                self.height,
            );
            touched.extend(coords);

            if self.scratch.mode == StrokeBlendMode::Normal {
                self.smudge_engine.stamp_shadow(dab);
            }
        }

        if touched.is_empty() {
            return;
        }

        let mut sorted_coords: Vec<TileCoord> = touched.into_iter().collect();
        sorted_coords.sort_unstable();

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
            effective_dabs,
            self.width,
            self.height,
        );
    }

    /// Renders incoming stroke dabs with real-time canvas color pickup and smudge blending
    /// (bypassed when erasing).
    pub fn render_dabs_with_smudge(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dabs: &[DabInstance],
        smudge_rate: f32,
        color_rate: f32,
    ) {
        if dabs.is_empty() {
            return;
        }

        if self.scratch.mode == StrokeBlendMode::Erase
            || (smudge_rate <= 0.0 && color_rate >= 1.0)
        {
            self.render_dabs(device, queue, encoder, dabs);
            return;
        }

        let mut blended_dabs = dabs.to_vec();
        for dab in &mut blended_dabs {
            self.smudge_engine.blend_dab(dab, smudge_rate, color_rate);
        }

        self.render_dabs(device, queue, encoder, &blended_dabs);
    }

    /// Commits the in-flight stroke from sparse scratch tiles into the active layer using
    /// zero-copy CoW history snapshots, then returns scratch tiles to the pool.
    pub fn commit_stroke(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.active_stroke_tiles.is_empty() {
            self.scratch.clear(&mut self.tile_pool);
            return;
        }

        let mut coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        coords.sort_unstable();

        let mode = self.scratch.mode;
        let alpha_lock = self.layers[self.active_layer_idx].alpha_lock;
        if (alpha_lock && mode == StrokeBlendMode::Erase) || !self.can_paint_active_layer() {
            self.scratch.clear(&mut self.tile_pool);
            return;
        }
        let layer_id = self.layers[self.active_layer_idx].id;

        // 1. Zero-copy CoW snapshot of pre-stroke tiles into undo history
        let snapshot = self.layers[self.active_layer_idx]
            .tiles
            .snapshot_tiles(&coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);

        // 2. Bake each scratch tile into a uniquely owned layer tile
        for &coord in &coords {
            let Some(scratch_tile) = self.scratch.tiles.get(coord) else {
                continue;
            };
            // Erasing or alpha-locked painting on an already-empty tile is a no-op
            if (mode == StrokeBlendMode::Erase || alpha_lock)
                && !self.layers[self.active_layer_idx].tiles.contains(coord)
            {
                continue;
            }
            let layer_tile = self.layers[self.active_layer_idx].tiles.make_writable(
                coord,
                device,
                encoder,
                &mut self.tile_pool,
            );
            self.composite_pipeline.commit_scratch_tile(
                device,
                encoder,
                scratch_tile.as_ref(),
                layer_tile.as_ref(),
                mode,
                alpha_lock,
            );
            self.dirty_tiles.insert(coord);
        }

        // 3. Return scratch tiles to the pool
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Cancels the in-flight stroke and returns scratch tiles to the pool.
    pub fn cancel_stroke(&mut self) {
        let coords: Vec<TileCoord> = self.active_stroke_tiles.drain().collect();
        self.dirty_tiles.extend(coords);
        self.scratch.clear(&mut self.tile_pool);
    }

    /// Zero-copy CoW Undo: swaps pre-edit tile handles back into the target layer.
    pub fn undo(&mut self) -> bool {
        if self.filter_session.is_some() || self.transform_session.is_some() {
            return false;
        }
        if let Some(affected) = self.history.undo(&mut self.layers) {
            self.dirty_tiles.extend(affected);
            true
        } else {
            false
        }
    }

    /// Zero-copy CoW Redo: swaps post-edit tile handles back into the target layer.
    pub fn redo(&mut self) -> bool {
        if self.filter_session.is_some() || self.transform_session.is_some() {
            return false;
        }
        if let Some(affected) = self.history.redo(&mut self.layers) {
            self.dirty_tiles.extend(affected);
            true
        } else {
            false
        }
    }

    /// Releases all idle pooled GPU tiles (e.g. when moving a document tab to the background).
    pub fn trim_memory(&mut self) {
        self.tile_pool.shrink_to(0);
    }

    /// Ensures every [`TileSlot::Compressed`] on `layer_idx` is decompressed into a GPU tile.
    pub fn hydrate_layer(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let Some(layer) = self.layers.get_mut(layer_idx) else {
            return;
        };
        let to_hydrate: Vec<(TileCoord, Arc<crate::tile::CompressedTile>)> = layer
            .tiles
            .iter_slots()
            .filter_map(|(c, s)| match s {
                TileSlot::Compressed(comp) => Some((c, comp.clone())),
                _ => None,
            })
            .collect();
        if to_hydrate.is_empty() {
            return;
        }
        let bytes_per_row = self.color_depth.bytes_per_row();
        for (coord, comp) in to_hydrate {
            if let Some(raw) = decompress_tile_raw(&comp) {
                let tile = self.tile_pool.acquire_uninitialized(device);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tile.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &raw,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(TILE_SIZE),
                    },
                    wgpu::Extent3d {
                        width: TILE_SIZE,
                        height: TILE_SIZE,
                        depth_or_array_layers: 1,
                    },
                );
                if let Some(old) = layer.tiles.insert_slot(coord, TileSlot::Gpu(Arc::new(tile))) {
                    self.tile_pool.release_slot(old);
                }
            }
        }
    }

    /// Hydrates all currently visible layers so compositing never encounters compressed tiles.
    pub fn hydrate_visible_layers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for i in 0..self.layers.len() {
            if effective_visibility(&self.layers, i) {
                self.hydrate_layer(i, device, queue);
            }
        }
    }

    /// Offloads all GPU tiles on `layer_idx` into `Empty`, `Solid`, or LZ4 `Compressed` CPU slots.
    pub fn offload_layer(
        &mut self,
        layer_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if layer_idx >= self.layers.len() {
            return;
        }
        let gpu_coords: Vec<(TileCoord, Arc<TileTexture>)> = self.layers[layer_idx]
            .tiles
            .iter()
            .map(|(c, t)| (c, t.clone()))
            .collect();
        for (coord, tile) in gpu_coords {
            let raw = self.read_tile_raw(device, queue, tile.as_ref());
            let replacement = compress_raw_tile(self.color_depth, &raw);
            let old = match replacement {
                Some(slot) => self.layers[layer_idx].tiles.insert_slot(coord, slot),
                None => self.layers[layer_idx].tiles.remove_slot(coord),
            };
            self.tile_pool.release_slot_opt(old);
        }
    }

    /// Offloads every layer and shrinks the tile pool (for background document tabs).
    pub fn offload_all_layers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for i in 0..self.layers.len() {
            self.offload_layer(i, device, queue);
        }
        self.composite_tiles.clear_into_pool(&mut self.tile_pool);
        self.history.offload_old_with(0, &mut self.tile_pool, |tex| {
            let raw = Self::read_tile_raw_with_depth(self.color_depth, device, queue, tex);
            compress_raw_tile(self.color_depth, &raw)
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
        if layer_idx >= self.layers.len() {
            return;
        }
        let gpu_coords: Vec<(TileCoord, Arc<TileTexture>)> = self.layers[layer_idx]
            .tiles
            .iter()
            .map(|(c, t)| (c, t.clone()))
            .collect();
        for (coord, tile) in gpu_coords {
            let raw = self.read_tile_raw(device, queue, tile.as_ref());
            match compress_raw_tile(self.color_depth, &raw) {
                None => {
                    let old = self.layers[layer_idx].tiles.remove_slot(coord);
                    self.tile_pool.release_slot_opt(old);
                }
                Some(TileSlot::Solid(c)) => {
                    let old = self.layers[layer_idx].tiles.insert_slot(coord, TileSlot::Solid(c));
                    self.tile_pool.release_slot_opt(old);
                }
                Some(TileSlot::Compressed(_)) | Some(TileSlot::Gpu(_)) => {}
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
        let depth = self.color_depth;
        self.history.offload_old_with(128, &mut self.tile_pool, |tex| {
            let raw = Self::read_tile_raw_with_depth(depth, device, queue, tex);
            compress_raw_tile(depth, &raw)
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
            if self.tile_has_content(coord) {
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
        let visible_coords =
            tiles_for_rect(min_pt.x, min_pt.y, max_pt.x, max_pt.y, self.width, self.height);

        // Only re-composite dirty tiles that are actually visible in the viewport
        let dirty_visible: Vec<TileCoord> = visible_coords
            .iter()
            .copied()
            .filter(|c| self.dirty_tiles.contains(c))
            .collect();
        self.update_composite_tiles(device, queue, encoder, &dirty_visible);

        let visible_tiles: Vec<(TileCoord, &TileTexture)> = visible_coords
            .iter()
            .filter_map(|&c| self.composite_tiles.get(c).map(|t| (c, t.as_ref())))
            .collect();

        let cursor_opt = if self.cursor.visible {
            Some(&self.cursor)
        } else {
            None
        };

        let ants_opt = self
            .dab_pipeline
            .active_selection_view()
            .map(|v| (v, self.ants_time));

        self.composite_pipeline.draw_display(
            device,
            queue,
            encoder,
            display_view,
            &visible_tiles,
            &self.transform,
            self.background,
            cursor_opt,
            ants_opt,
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

        let all_tiles: Vec<(TileCoord, &TileTexture)> = self
            .composite_tiles
            .iter()
            .map(|(c, t)| (c, t.as_ref()))
            .collect();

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
            self.background,
            None,
            None,
            None,
        );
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

    /// Samples the displayed sRGB color `[r, g, b, a]` at canvas pixel `pos` (composited over background).
    pub fn sample_color_at(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pos: Vec2,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0, 0.0, 0.0, 1.0];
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

        let bg_lin = self.background.linear_rgb_at(x, y);
        let Some(tile) = self.composite_tiles.get(coord) else {
            return [
                linear_to_srgb(bg_lin[0]),
                linear_to_srgb(bg_lin[1]),
                linear_to_srgb(bg_lin[2]),
                1.0,
            ];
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
                let f16_px = [
                    u16::from_le_bytes([view[0], view[1]]),
                    u16::from_le_bytes([view[2], view[3]]),
                    u16::from_le_bytes([view[4], view[5]]),
                    u16::from_le_bytes([view[6], view[7]]),
                ];
                drop(view);
                staging_buf.unmap();

                let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
                let lr = f16_to_f32(f16_px[0]) + bg_lin[0] * (1.0 - a);
                let lg = f16_to_f32(f16_px[1]) + bg_lin[1] * (1.0 - a);
                let lb = f16_to_f32(f16_px[2]) + bg_lin[2] * (1.0 - a);
                return [linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb), 1.0];
            }
        }
        let _ = f16_premul_to_srgb_f32([0, 0, 0, 0]);
        [
            linear_to_srgb(bg_lin[0]),
            linear_to_srgb(bg_lin[1]),
            linear_to_srgb(bg_lin[2]),
            1.0,
        ]
    }

    /// Reads one `256 × 256` GPU tile back to CPU as `Vec<[u16; 4]>` (converting `Rgba8` -> `f16` if needed).
    fn read_tile_f16(
        &self,
        tile: &TileTexture,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<[u16; 4]> {
        let raw = self.read_tile_raw(device, queue, tile);
        let mut pixels = vec![[0u16; 4]; (TILE_SIZE * TILE_SIZE) as usize];
        match self.color_depth {
            CanvasColorDepth::Rgba16Float => {
                let u16_slice: &[u16] = bytemuck::cast_slice(&raw);
                for (dst, chunk) in pixels.iter_mut().zip(u16_slice.chunks_exact(4)) {
                    *dst = [chunk[0], chunk[1], chunk[2], chunk[3]];
                }
            }
            CanvasColorDepth::Rgba8 => {
                for (dst, chunk) in pixels.iter_mut().zip(raw.chunks_exact(4)) {
                    *dst = [
                        f32_to_f16(chunk[0] as f32 / 255.0),
                        f32_to_f16(chunk[1] as f32 / 255.0),
                        f32_to_f16(chunk[2] as f32 / 255.0),
                        f32_to_f16(chunk[3] as f32 / 255.0),
                    ];
                }
            }
        }
        pixels
    }

    /// Uploads `Vec<[u16; 4]>` linear premultiplied pixels into `tile`, converting to `Rgba8` when needed.
    fn write_tile_from_f16(
        &self,
        queue: &wgpu::Queue,
        tile: &TileTexture,
        pixels: &[[u16; 4]],
    ) {
        let bytes_per_row = self.color_depth.bytes_per_row();
        let u8_buf;
        let payload: &[u8] = match self.color_depth {
            CanvasColorDepth::Rgba16Float => bytemuck::cast_slice(pixels),
            CanvasColorDepth::Rgba8 => {
                let mut tmp = Vec::with_capacity(pixels.len() * 4);
                for px in pixels {
                    tmp.push((f16_to_f32(px[0]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    tmp.push((f16_to_f32(px[1]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    tmp.push((f16_to_f32(px[2]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    tmp.push((f16_to_f32(px[3]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
                u8_buf = tmp;
                &u8_buf
            }
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            payload,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(TILE_SIZE),
            },
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Exports the flattened composite canvas as sRGB RGBA8 pixels (with canvas background applied).
    pub fn export_preview_pixels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<u8> {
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
        // Pre-fill with background color
        match self.background {
            CanvasBackground::White => out.fill(255),
            CanvasBackground::Checkerboard => {}
            CanvasBackground::Solid(c) => {
                let px = [
                    (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                for chunk in out.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&px);
                }
            }
        }

        let coords: Vec<TileCoord> = self.composite_tiles.coords().collect();
        for coord in coords {
            let Some(tile) = self.composite_tiles.get(coord) else {
                continue;
            };
            let tile_f16 = self.read_tile_f16(tile.as_ref(), device, queue);
            let (ox, oy) = coord.pixel_origin();
            let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
            let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

            for ly in 0..copy_h {
                let cy = oy + ly;
                let tile_row = (ly * TILE_SIZE) as usize;
                let out_row = (cy * self.width) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    let f16_px = tile_f16[tile_row + lx as usize];
                    let rgba = match self.background {
                        CanvasBackground::Checkerboard => f16_premul_to_rgba8_srgb(f16_px),
                        bg => {
                            let a = f16_to_f32(f16_px[3]).clamp(0.0, 1.0);
                            let bg_lin = bg.linear_rgb_at(cx, cy);
                            let r = linear_to_srgb(f16_to_f32(f16_px[0]) + bg_lin[0] * (1.0 - a));
                            let g = linear_to_srgb(f16_to_f32(f16_px[1]) + bg_lin[1] * (1.0 - a));
                            let b = linear_to_srgb(f16_to_f32(f16_px[2]) + bg_lin[2] * (1.0 - a));
                            [
                                (r * 255.0 + 0.5) as u8,
                                (g * 255.0 + 0.5) as u8,
                                (b * 255.0 + 0.5) as u8,
                                255,
                            ]
                        }
                    };
                    let idx = (out_row + cx as usize) * 4;
                    out[idx..idx + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    /// Reads an individual sparse layer back as straight sRGB RGBA8 pixels (for `.ora` / PNG).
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

        for (coord, tile) in layer.tiles.iter() {
            let tile_f16 = self.read_tile_f16(tile.as_ref(), device, queue);
            let (ox, oy) = coord.pixel_origin();
            let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
            let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

            for ly in 0..copy_h {
                let cy = oy + ly;
                let tile_row = (ly * TILE_SIZE) as usize;
                let out_row = (cy * self.width) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    let rgba = f16_premul_to_rgba8_srgb(tile_f16[tile_row + lx as usize]);
                    let idx = (out_row + cx as usize) * 4;
                    out[idx..idx + 4].copy_from_slice(&rgba);
                }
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

        let (grid_w, grid_h) = crate::tile::tile_grid_dims(self.width, self.height);
        let mut tile_buf = vec![0u16; (TILE_SIZE * TILE_SIZE * 4) as usize];

        for ty in 0..grid_h {
            for tx in 0..grid_w {
                let coord = TileCoord::new(tx, ty);
                let (ox, oy) = coord.pixel_origin();
                let copy_w = (self.width.saturating_sub(ox)).min(TILE_SIZE);
                let copy_h = (self.height.saturating_sub(oy)).min(TILE_SIZE);

                let mut non_empty = false;
                tile_buf.fill(0);

                for ly in 0..copy_h {
                    let cy = oy + ly;
                    let src_row = (cy * self.width) as usize;
                    let dst_row = (ly * TILE_SIZE) as usize;
                    for lx in 0..copy_w {
                        let cx = ox + lx;
                        let s_idx = (src_row + cx as usize) * 4;
                        let a = rgba_data[s_idx + 3];
                        if a != 0 {
                            non_empty = true;
                            let f16_px = rgba8_srgb_to_f16_premul([
                                rgba_data[s_idx],
                                rgba_data[s_idx + 1],
                                rgba_data[s_idx + 2],
                                a,
                            ]);
                            let d_idx = (dst_row + lx as usize) * 4;
                            tile_buf[d_idx..d_idx + 4].copy_from_slice(&f16_px);
                        }
                    }
                }

                if non_empty {
                    let tile = self.tile_pool.acquire_uninitialized(device);
                    self.write_tile_from_f16(queue, &tile, bytemuck::cast_slice(&tile_buf));
                    self.layers[layer_idx].tiles.insert(coord, Arc::new(tile));
                    self.dirty_tiles.insert(coord);
                }
            }
        }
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

    pub fn select_rect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p0: Vec2,
        p1: Vec2,
        mode: SelectionMode,
    ) {
        self.selection.select_rect(p0, p1, mode);
        self.sync_selection_gpu(device, queue);
    }

    pub fn select_ellipse(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p0: Vec2,
        p1: Vec2,
        mode: SelectionMode,
    ) {
        self.selection.select_ellipse(p0, p1, mode);
        self.sync_selection_gpu(device, queue);
    }

    pub fn select_lasso(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        points: &[Vec2],
        mode: SelectionMode,
    ) {
        self.selection.select_lasso(points, mode);
        self.sync_selection_gpu(device, queue);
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
        self.selection
            .select_magic_wand(&ref_rgba, x as u32, y as u32, tolerance, mode);
        self.sync_selection_gpu(device, queue);
    }

    pub fn select_all(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.selection.select_all();
        self.sync_selection_gpu(device, queue);
    }

    pub fn deselect(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.selection.deselect();
        self.sync_selection_gpu(device, queue);
    }

    pub fn invert_selection(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.selection.invert();
        self.sync_selection_gpu(device, queue);
    }

    /// Clears all pixels inside the active selection (or the whole layer if no selection is active)
    /// with full CoW undo history support.
    pub fn clear_selected_pixels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        if !self.can_paint_active_layer() {
            return false;
        }
        if !self.selection.active {
            return self.clear_layer(self.active_layer_idx);
        }
        let idx = self.active_layer_idx;
        let existing_coords: Vec<TileCoord> = self.layers[idx].tiles.coords().collect();
        if existing_coords.is_empty() {
            return false;
        }
        let layer_id = self.layers[idx].id;
        let snapshot = self.layers[idx].tiles.snapshot_tiles(&existing_coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);

        let mut rgba = self.read_layer_pixels(idx, device, queue);
        for (i, &sel_v) in self.selection.data.iter().enumerate() {
            if sel_v >= 128 {
                let off = i * 4;
                rgba[off] = 0;
                rgba[off + 1] = 0;
                rgba[off + 2] = 0;
                rgba[off + 3] = 0;
            }
        }
        self.write_layer_pixels(idx, device, queue, &rgba);
        self.mark_all_occupied_dirty();
        true
    }

    /// Reads an RGBA8 buffer without paper backdrop for Flood Fill / Magic Wand boundary detection.
    fn read_reference_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reference: FillReference,
    ) -> Vec<u8> {
        match reference {
            FillReference::ActiveLayer => self.read_layer_pixels(self.active_layer_idx, device, queue),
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

    /// Composites visible raster layers (optionally filtered to `only_indices`) onto transparent
    /// black and returns RGBA8 sRGB pixels — completely independent of White/Checker/Dark backdrop.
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
        // Alpha-over stack on CPU for the sparse occupied pixels (fast & exact for boundary detection)
        for &li in &active_indices {
            if self.layers[li].tiles.is_empty() {
                continue;
            }
            let op = effective_opacity(&self.layers, li);
            let layer_rgba = self.read_layer_pixels(li, device, queue);
            for (dst, src) in out.chunks_exact_mut(4).zip(layer_rgba.chunks_exact(4)) {
                let sa = (src[3] as f32 / 255.0) * op;
                if sa <= 1e-4 {
                    continue;
                }
                let da = dst[3] as f32 / 255.0;
                let out_a = sa + da * (1.0 - sa);
                if out_a > 1e-5 {
                    let inv = 1.0 - sa;
                    dst[0] = ((src[0] as f32 * sa + dst[0] as f32 * da * inv) / out_a)
                        .clamp(0.0, 255.0) as u8;
                    dst[1] = ((src[1] as f32 * sa + dst[1] as f32 * da * inv) / out_a)
                        .clamp(0.0, 255.0) as u8;
                    dst[2] = ((src[2] as f32 * sa + dst[2] as f32 * da * inv) / out_a)
                        .clamp(0.0, 255.0) as u8;
                    dst[3] = (out_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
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

        let idx = self.active_layer_idx;
        let alpha_lock = self.layers[idx].alpha_lock;
        let layer_id = self.layers[idx].id;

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

        // Push zero-copy CoW snapshot into undo history
        let snapshot = self.layers[idx].tiles.snapshot_tiles(&affected_coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);

        let mut layer_rgba = self.read_layer_pixels(idx, device, queue);
        let fr = (fill_color[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let fg = (fill_color[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let fb = (fill_color[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let fa = (fill_color[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

        for (i, &m) in mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let off = i * 4;
            if alpha_lock {
                if layer_rgba[off + 3] == 0 {
                    continue;
                }
                layer_rgba[off] = fr;
                layer_rgba[off + 1] = fg;
                layer_rgba[off + 2] = fb;
            } else {
                layer_rgba[off] = fr;
                layer_rgba[off + 1] = fg;
                layer_rgba[off + 2] = fb;
                layer_rgba[off + 3] = fa;
            }
        }

        // Upload only the affected tiles back to GPU
        let mut tile_buf = vec![0u16; (TILE_SIZE * TILE_SIZE * 4) as usize];
        for &coord in &affected_coords {
            let (ox, oy) = coord.pixel_origin();
            let copy_w = (self.width - ox).min(TILE_SIZE);
            let copy_h = (self.height - oy).min(TILE_SIZE);
            tile_buf.fill(0);
            let mut non_empty = false;
            for ly in 0..copy_h {
                let cy = oy + ly;
                let src_row = (cy * self.width) as usize;
                let dst_row = (ly * TILE_SIZE) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    let s_idx = (src_row + cx as usize) * 4;
                    let a = layer_rgba[s_idx + 3];
                    if a != 0 {
                        non_empty = true;
                        let f16_px = rgba8_srgb_to_f16_premul([
                            layer_rgba[s_idx],
                            layer_rgba[s_idx + 1],
                            layer_rgba[s_idx + 2],
                            a,
                        ]);
                        let d_idx = (dst_row + lx as usize) * 4;
                        tile_buf[d_idx..d_idx + 4].copy_from_slice(&f16_px);
                    }
                }
            }
            if non_empty {
                let tile = self.tile_pool.acquire_uninitialized(device);
                self.write_tile_from_f16(queue, &tile, bytemuck::cast_slice(&tile_buf));
                if let Some(old) = self.layers[idx].tiles.insert(coord, Arc::new(tile)) {
                    self.tile_pool.release(old);
                }
            } else if let Some(old) = self.layers[idx].tiles.remove(coord) {
                self.tile_pool.release(old);
            }
            self.dirty_tiles.insert(coord);
        }
        true
    }

    pub fn is_transforming(&self) -> bool {
        self.transform_session.is_some()
    }

    /// Starts an interactive Transform Session (`Ctrl+T`) on the active raster layer
    /// (lifting only pixels inside the active selection if a selection exists).
    pub fn begin_transform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        if self.transform_session.is_some() || !self.can_paint_active_layer() {
            return false;
        }
        let idx = self.active_layer_idx;
        if self.layers[idx].tiles.is_empty() {
            return false;
        }
        self.hydrate_layer(idx, device, queue);

        let full_rgba = self.read_layer_pixels(idx, device, queue);
        let w = self.width;
        let h = self.height;

        // Compute tight bounding box of non-transparent pixels (clipped to selection if active)
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut found = false;

        for y in 0..h {
            let row = (y * w) as usize;
            for x in 0..w {
                let off = (row + x as usize) * 4;
                if full_rgba[off + 3] == 0 {
                    continue;
                }
                if self.selection.active && !self.selection.is_selected(x, y) {
                    continue;
                }
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
                found = true;
            }
        }
        if !found {
            return false;
        }

        let cw = max_x - min_x;
        let ch = max_y - min_y;
        let mut cutout_rgba = vec![0u8; (cw * ch * 4) as usize];
        let mut base_rgba = full_rgba;

        for y in min_y..max_y {
            let src_row = (y * w) as usize;
            let dst_row = ((y - min_y) * cw) as usize;
            for x in min_x..max_x {
                if self.selection.active && !self.selection.is_selected(x, y) {
                    continue;
                }
                let s_off = (src_row + x as usize) * 4;
                let d_off = (dst_row + (x - min_x) as usize) * 4;
                cutout_rgba[d_off..d_off + 4].copy_from_slice(&base_rgba[s_off..s_off + 4]);
                // Lift out of base layer
                base_rgba[s_off..s_off + 4].fill(0);
            }
        }

        // Snapshot EVERY tile coord in the canvas grid so undo/cancel restores cleanly
        let tiles_x = self.width.div_ceil(TILE_SIZE);
        let tiles_y = self.height.div_ceil(TILE_SIZE);
        let mut all_coords = Vec::with_capacity((tiles_x * tiles_y) as usize);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                all_coords.push(TileCoord::new(tx, ty));
            }
        }
        let original_tiles = self.layers[idx].tiles.snapshot_tiles(&all_coords);

        self.transform_session = Some(TransformSession {
            layer_index: idx,
            layer_id: self.layers[idx].id,
            original_tiles,
            base_rgba,
            cutout_rgba,
            cutout_x: min_x,
            cutout_y: min_y,
            cutout_w: cw,
            cutout_h: ch,
            canvas_w: w,
            canvas_h: h,
            params: TransformParams::default(),
        });
        true
    }

    /// Updates live transform parameters and renders the bilinear preview onto the target layer.
    pub fn update_transform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: TransformParams,
    ) -> bool {
        let Some(session) = self.transform_session.as_mut() else {
            return false;
        };
        session.params = params;
        let layer_idx = session.layer_index;
        let rendered = session.render_composite_rgba();
        self.write_layer_pixels(layer_idx, device, queue, &rendered);
        self.mark_all_occupied_dirty();
        true
    }

    /// Commits the active Transform Session, pushing the pre-transform CoW snapshot to Undo history.
    pub fn commit_transform(&mut self) -> bool {
        let Some(session) = self.transform_session.take() else {
            return false;
        };
        self.history
            .push_tiles(session.layer_id, session.original_tiles, &mut self.tile_pool);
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
            || !self.can_paint_active_layer()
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
        self.history
            .push_tiles(session.layer_id, session.original_snapshot, &mut self.tile_pool);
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
            self.begin_stroke(if erase {
                StrokeBlendMode::Erase
            } else {
                StrokeBlendMode::Normal
            });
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
        let corners = [
            lo,
            Vec2::new(hi.x, lo.y),
            hi,
            Vec2::new(lo.x, hi.y),
        ];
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

        let idx = self.active_layer_idx;
        let alpha_lock = self.layers[idx].alpha_lock;
        if alpha_lock && erase {
            return false;
        }

        let layer_id = self.layers[idx].id;
        let snapshot = self.layers[idx].tiles.snapshot_tiles(&affected_coords);
        self.history
            .push_tiles(layer_id, snapshot, &mut self.tile_pool);

        let src_a_base = brush_settings.color[3].clamp(0.0, 1.0);
        let src_lin = [
            srgb_to_linear(brush_settings.color[0]),
            srgb_to_linear(brush_settings.color[1]),
            srgb_to_linear(brush_settings.color[2]),
        ];

        for &coord in &affected_coords {
            let (ox, oy) = coord.pixel_origin();
            let copy_w = self.width.saturating_sub(ox).min(TILE_SIZE);
            let copy_h = self.height.saturating_sub(oy).min(TILE_SIZE);

            let mut tile_px = if let Some(existing) = self.layers[idx].tiles.get(coord) {
                self.read_tile_f16(existing.as_ref(), device, queue)
            } else {
                vec![[0u16; 4]; (TILE_SIZE * TILE_SIZE) as usize]
            };

            let mut modified = false;
            for ly in 0..copy_h {
                let cy = oy + ly;
                let row_off = (ly * TILE_SIZE) as usize;
                for lx in 0..copy_w {
                    let cx = ox + lx;
                    if self.selection.active && !self.selection.is_selected(cx, cy) {
                        continue;
                    }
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

                    let cov = (0.5 - min_sd).clamp(0.0, 1.0);
                    if cov <= 0.001 {
                        continue;
                    }

                    let eff_a = cov * src_a_base;
                    let cell = &mut tile_px[row_off + lx as usize];
                    let dr = f16_to_f32(cell[0]);
                    let dg = f16_to_f32(cell[1]);
                    let db = f16_to_f32(cell[2]);
                    let da = f16_to_f32(cell[3]).clamp(0.0, 1.0);

                    let (nr, ng, nb, na) = if erase {
                        let keep = 1.0 - eff_a;
                        (dr * keep, dg * keep, db * keep, da * keep)
                    } else if alpha_lock {
                        if da <= 1e-5 {
                            continue;
                        }
                        let inv = 1.0 - eff_a;
                        (
                            src_lin[0] * eff_a * da + dr * inv,
                            src_lin[1] * eff_a * da + dg * inv,
                            src_lin[2] * eff_a * da + db * inv,
                            da,
                        )
                    } else {
                        let inv = 1.0 - eff_a;
                        (
                            src_lin[0] * eff_a + dr * inv,
                            src_lin[1] * eff_a + dg * inv,
                            src_lin[2] * eff_a + db * inv,
                            eff_a + da * inv,
                        )
                    };

                    *cell = [f32_to_f16(nr), f32_to_f16(ng), f32_to_f16(nb), f32_to_f16(na)];
                    modified = true;
                }
            }

            if modified {
                let new_tile = self.tile_pool.acquire_uninitialized(device);
                self.write_tile_from_f16(queue, &new_tile, &tile_px);
                if let Some(old) = self.layers[idx].tiles.insert(coord, Arc::new(new_tile)) {
                    self.tile_pool.release(old);
                }
                self.dirty_tiles.insert(coord);
            }
        }
        true
    }

    // -------------------------------------------------------------------------
    // Phase 6: Document Reset & Lossless 16-bit Tile Serialization Helpers
    // -------------------------------------------------------------------------

    /// Resets the canvas to a fresh blank document of `(width, height)` at `dpi` with `background`.
    pub fn reset_document(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi: u32,
        background: CanvasBackground,
    ) {
        let w = width.clamp(16, 8192);
        let h = height.clamp(16, 8192);
        self.transform_session = None;
        self.filter_session = None;
        self.guides.shape_preview.active = false;
        self.history.clear(&mut self.tile_pool);
        self.scratch.clear(&mut self.tile_pool);
        self.active_stroke_tiles.clear();
        for mut l in self.layers.drain(..) {
            l.clear(&mut self.tile_pool);
        }
        self.composite_tiles.clear_into_pool(&mut self.tile_pool);
        self.dirty_tiles.clear();

        self.width = w;
        self.height = h;
        self.dpi = dpi.clamp(72, 1200);
        self.background = background;
        self.layers.push(Layer::new(1, "Layer 1".into()));
        self.active_layer_idx = 0;
        self.next_layer_id = 2;
        self.smudge_engine = ColorSmudgeEngine::new(w, h);
        self.selection = SelectionMask::new(w, h);
        self.sync_selection_gpu(device, queue);

        self.transform.canvas_size = Vec2::new(w as f32, h as f32);
        self.transform.flip_x = false;
        self.transform.flip_y = false;
        self.transform.fit_to_viewport();
    }

    /// Resets the canvas to a fresh blank document with an explicit [`CanvasColorDepth`].
    #[allow(clippy::too_many_arguments)]
    pub fn reset_document_with_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dpi: u32,
        background: CanvasBackground,
        color_depth: CanvasColorDepth,
    ) {
        if self.color_depth != color_depth {
            self.history.clear(&mut self.tile_pool);
            self.scratch.clear(&mut self.tile_pool);
            self.composite_tiles.clear_into_pool(&mut self.tile_pool);
            for mut l in self.layers.drain(..) {
                l.clear(&mut self.tile_pool);
            }
            self.tile_pool.shrink_to(0);

            let tile_format = color_depth.wgpu_format();
            self.color_depth = color_depth;
            self.format = tile_format;
            self.tile_pool = TilePool::new(64, tile_format);
            self.dab_pipeline = DabPipeline::new(device, tile_format);
            self.composite_pipeline =
                CompositePipeline::new(device, tile_format, self.display_format);
            self.filter_pipeline = FilterPipeline::new(device, tile_format);
        }
        self.reset_document(device, queue, width, height, dpi, background);
    }

    /// Reads raw tile bytes (`256 × 256 × bpp`) from one GPU tile for `.laminis` v2 archival.
    pub fn read_tile_raw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &TileTexture,
    ) -> Vec<u8> {
        Self::read_tile_raw_with_depth(self.color_depth, device, queue, tile)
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
            TileSlot::Compressed(comp) => {
                decompress_tile_raw(comp).unwrap_or_else(|| vec![0u8; self.color_depth.tile_byte_size()])
            }
            TileSlot::Solid(color) => {
                let n = (TILE_SIZE * TILE_SIZE) as usize;
                match self.color_depth {
                    CanvasColorDepth::Rgba8 => {
                        let px = [
                            (color[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (color[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (color[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (color[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ];
                        let mut out = Vec::with_capacity(n * 4);
                        for _ in 0..n {
                            out.extend_from_slice(&px);
                        }
                        out
                    }
                    CanvasColorDepth::Rgba16Float => {
                        let px = [
                            f32_to_f16(color[0]),
                            f32_to_f16(color[1]),
                            f32_to_f16(color[2]),
                            f32_to_f16(color[3]),
                        ];
                        let raw_px: &[u8] = bytemuck::bytes_of(&px);
                        let mut out = Vec::with_capacity(n * 8);
                        for _ in 0..n {
                            out.extend_from_slice(raw_px);
                        }
                        out
                    }
                }
            }
        }
    }

    fn read_tile_raw_with_depth(
        color_depth: CanvasColorDepth,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &TileTexture,
    ) -> Vec<u8> {
        let bytes_per_row = color_depth.bytes_per_row();
        let byte_size = (bytes_per_row * TILE_SIZE) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Raw Readback Buffer"),
            size: byte_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tile Raw Readback Encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(TILE_SIZE),
                },
            },
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).ok();

        let mut out = vec![0u8; byte_size as usize];
        if let Ok(Ok(())) = rx.recv() {
            if let Ok(view) = slice.get_mapped_range() {
                out.copy_from_slice(&view);
            }
            staging.unmap();
        }
        out
    }

    /// Reads raw `Rgba16Float` bytes from one GPU tile (alias for [`Self::read_tile_raw`]).
    pub fn read_tile_raw_f16(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &TileTexture,
    ) -> Vec<u8> {
        self.read_tile_raw(device, queue, tile)
    }

    /// Uploads raw tile bytes (`256 × 256 × bpp`) directly into `layer_idx` at `coord`.
    pub fn write_tile_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        coord: TileCoord,
        raw_bytes: &[u8],
    ) {
        let bytes_per_row = self.color_depth.bytes_per_row();
        let expected = self.color_depth.tile_byte_size();
        if layer_idx >= self.layers.len() || raw_bytes.len() != expected {
            return;
        }
        let tile = self.tile_pool.acquire_uninitialized(device);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tile.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            raw_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(TILE_SIZE),
            },
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );
        if let Some(old) = self.layers[layer_idx].tiles.insert(coord, Arc::new(tile)) {
            self.tile_pool.release(old);
        }
        self.dirty_tiles.insert(coord);
    }

    /// Uploads raw `Rgba16Float` tile bytes directly into `layer_idx` at `coord` (alias for [`Self::write_tile_raw`]).
    pub fn write_tile_raw_f16(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer_idx: usize,
        coord: TileCoord,
        raw_bytes: &[u8],
    ) {
        self.write_tile_raw(device, queue, layer_idx, coord, raw_bytes);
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
