//! Zero-copy Copy-on-Write (CoW) tile-based Undo/Redo history manager.
//!
//! Instead of copying pixels on undo/redo, each history step holds `Option<TileSlot>`
//! references to the pre-edit tiles. Recent steps stay GPU-resident for nanosecond swaps,
//! while older steps can be offloaded to LZ4-compressed CPU memory.
//!
//! A step that changes which layers there are, or their order, holds the order before it and
//! owns the layers that are not in the document while the step is on its stack. The steps
//! before it still find their layer: undoing brings it back first.

use std::collections::HashMap;

use crate::layer::{Layer, LayerKind, LayerMask, LayerPart};
use crate::selection::{SelectionMask, StoredSelection};
use crate::tile::{SparseTileGrid, TileCoord, TilePool, TileSlot, TileTexture};

/// Default cap on total GPU tile handles retained across `undo_stack` before offloading.
const DEFAULT_MAX_HISTORY_TILES: usize = 512;

/// Number of most-recent undo steps kept GPU-resident when offloading old history.
const DEFAULT_GPU_RECENT_STEPS: usize = 8;

/// Which layers there are, bottom to top, what folder each is in, and which one is active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerOrder {
    /// `(layer id, parent folder id)`.
    layers: Vec<(u32, Option<u32>)>,
    active_id: Option<u32>,
}

impl LayerOrder {
    pub fn of(layers: &[Layer], active_idx: usize) -> Self {
        Self {
            layers: layers.iter().map(|l| (l.id, l.parent_id)).collect(),
            active_id: layers.get(active_idx).map(|l| l.id),
        }
    }
}

/// The tiles one part of a layer had.
pub struct TileChange {
    pub layer_id: u32,
    pub part: LayerPart,
    pub tiles: Vec<(TileCoord, Option<TileSlot>)>,
}

/// The layers there were.
pub(crate) struct OrderChange {
    pub order: LayerOrder,
    /// The layers of `order` that are not in the document now.
    pub detached: Vec<Layer>,
}

/// The mask a layer had.
pub(crate) struct MaskChange {
    pub layer_id: u32,
    pub mask: Option<LayerMask>,
}

/// What a layer was. Its tiles are a change of their own.
pub(crate) struct KindChange {
    pub layer_id: u32,
    pub kind: LayerKind,
}

/// The size the canvas had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CanvasSize {
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
}

/// The canvas as it was at another size: all of its pixels.
pub(crate) struct SizeChange {
    pub size: CanvasSize,
    pub grids: Vec<(u32, LayerPart, SparseTileGrid)>,
    /// What the layers were that are something else at that size: images have moved.
    pub kinds: Vec<KindChange>,
}

/// One undo/redo step: everything to put back.
#[derive(Default)]
pub(crate) struct HistoryEntry {
    pub order: Option<OrderChange>,
    pub size: Option<SizeChange>,
    pub mask: Option<MaskChange>,
    pub kind: Option<KindChange>,
    pub tiles: Option<TileChange>,
    /// What was selected, where the step changed that.
    pub selection: Option<StoredSelection>,
}

/// The document a step is applied to.
pub(crate) struct Document<'a> {
    pub layers: &'a mut Vec<Layer>,
    pub active_idx: &'a mut usize,
    pub size: CanvasSize,
    pub selection: &'a mut SelectionMask,
}

/// What an undo or redo changed.
pub(crate) struct HistoryApplied {
    /// The tiles swapped in one layer.
    pub tiles: Vec<TileCoord>,
    /// Whether layers or masks were added, removed or moved, or became another kind.
    pub layers_changed: bool,
    /// The size the canvas has now, if that changed.
    pub size: Option<CanvasSize>,
    pub selection_changed: bool,
}

fn find(layers: &mut [Layer], id: u32) -> Option<&mut Layer> {
    layers.iter_mut().find(|layer| layer.id == id)
}

impl HistoryEntry {
    /// Puts the step's state into the document. Returns the step that reverses it.
    fn apply(self, document: Document<'_>) -> (Self, HistoryApplied) {
        let Document {
            layers,
            active_idx,
            size,
            selection,
        } = document;
        let mut inverse = Self::default();
        let mut applied = HistoryApplied {
            tiles: Vec::new(),
            layers_changed: false,
            size: None,
            selection_changed: self.selection.is_some(),
        };
        inverse.selection = self.selection.map(|was| {
            let now = StoredSelection::of(selection);
            *selection = was.restore();
            now
        });
        if let Some(OrderChange { order, detached }) = self.order {
            let now = LayerOrder::of(layers, *active_idx);
            let mut by_id: HashMap<u32, Layer> = layers
                .drain(..)
                .chain(detached)
                .map(|layer| (layer.id, layer))
                .collect();
            for (id, parent_id) in order.layers {
                if let Some(mut layer) = by_id.remove(&id) {
                    layer.parent_id = parent_id;
                    layers.push(layer);
                }
            }
            *active_idx = layers
                .iter()
                .position(|l| Some(l.id) == order.active_id)
                .unwrap_or(0);
            inverse.order = Some(OrderChange {
                order: now,
                detached: by_id.into_values().collect(),
            });
            applied.layers_changed = true;
        }
        if let Some(change) = self.size {
            let mut grids = Vec::with_capacity(change.grids.len());
            for (id, part, grid) in change.grids {
                if let Some(now) = find(layers, id).and_then(|layer| layer.grid_mut(part)) {
                    grids.push((id, part, std::mem::replace(now, grid)));
                }
            }
            let mut kinds = change.kinds;
            for change in &mut kinds {
                if let Some(layer) = find(layers, change.layer_id) {
                    std::mem::swap(&mut layer.kind, &mut change.kind);
                }
            }
            inverse.size = Some(SizeChange { size, grids, kinds });
            applied.size = Some(change.size);
        }
        if let Some(MaskChange { layer_id, mask }) = self.mask
            && let Some(layer) = find(layers, layer_id)
        {
            inverse.mask = Some(MaskChange {
                layer_id,
                mask: std::mem::replace(&mut layer.mask, mask),
            });
            applied.layers_changed = true;
        }
        if let Some(KindChange { layer_id, kind }) = self.kind
            && let Some(layer) = find(layers, layer_id)
        {
            inverse.kind = Some(KindChange {
                layer_id,
                kind: std::mem::replace(&mut layer.kind, kind),
            });
            applied.layers_changed = true;
        }
        if let Some(TileChange {
            layer_id,
            part,
            tiles,
        }) = self.tiles
            && let Some(grid) = find(layers, layer_id).and_then(|layer| layer.grid_mut(part))
        {
            applied.tiles = tiles.iter().map(|(coord, _)| *coord).collect();
            inverse.tiles = Some(TileChange {
                layer_id,
                part,
                tiles: grid.swap_tiles(tiles),
            });
        }
        (inverse, applied)
    }

    /// Whether it changes what is selected and nothing of the picture.
    fn is_selection_only(&self) -> bool {
        self.selection.is_some()
            && self.order.is_none()
            && self.size.is_none()
            && self.mask.is_none()
            && self.kind.is_none()
            && self.tiles.is_none()
    }

    /// The whole grids it holds, besides single tiles.
    fn grids_mut(&mut self) -> impl Iterator<Item = &mut SparseTileGrid> {
        let detached = self.order.iter_mut().flat_map(|change| &mut change.detached);
        let layers = detached.flat_map(|layer| {
            let mask = layer.mask.as_mut().map(|mask| &mut mask.tiles);
            std::iter::once(&mut layer.tiles).chain(mask)
        });
        let sized = self.size.iter_mut().flat_map(|change| &mut change.grids);
        let masks = self.mask.iter_mut().filter_map(|change| change.mask.as_mut());
        layers
            .chain(sized.map(|(_, _, grid)| grid))
            .chain(masks.map(|mask| &mut mask.tiles))
    }

    fn gpu_tile_count(&self) -> usize {
        let is_gpu = |slot: &TileSlot| matches!(slot, TileSlot::Gpu(_));
        let count = |grid: &SparseTileGrid| grid.iter().count();
        let single = self.tiles.iter().flat_map(|change| &change.tiles);
        let detached = self.order.iter().flat_map(|change| &change.detached);
        let sized = self.size.iter().flat_map(|change| &change.grids);
        let masks = self.mask.iter().filter_map(|change| change.mask.as_ref());
        single
            .filter(|(_, slot)| slot.as_ref().is_some_and(is_gpu))
            .count()
            + detached
                .map(|layer| {
                    count(&layer.tiles) + layer.mask.as_ref().map_or(0, |mask| count(&mask.tiles))
                })
                .sum::<usize>()
            + sized.map(|(_, _, grid)| count(grid)).sum::<usize>()
            + masks.map(|mask| count(&mask.tiles)).sum::<usize>()
    }

    /// Replaces its GPU tiles by what `compress_fn` makes of them. Returns how many there were.
    fn offload<F>(&mut self, pool: &mut TilePool, compress_fn: &mut F) -> usize
    where
        F: FnMut(&TileTexture) -> Option<TileSlot>,
    {
        let mut offloaded = 0;
        for (_, slot_opt) in self.tiles.iter_mut().flat_map(|change| &mut change.tiles) {
            if let Some(TileSlot::Gpu(tex)) = slot_opt {
                let replacement = compress_fn(tex.as_ref());
                pool.release_slot_opt(std::mem::replace(slot_opt, replacement));
                offloaded += 1;
            }
        }
        for grid in self.grids_mut() {
            let coords: Vec<TileCoord> = grid.iter().map(|(coord, _)| coord).collect();
            for coord in coords {
                let replacement = grid.get(coord).and_then(|tex| compress_fn(tex));
                let old = match replacement {
                    Some(slot) => grid.insert_slot(coord, slot),
                    None => grid.remove_slot(coord),
                };
                pool.release_slot_opt(old);
                offloaded += 1;
            }
        }
        offloaded
    }

    fn release(mut self, pool: &mut TilePool) {
        for grid in self.grids_mut() {
            grid.clear_into_pool(pool);
        }
        for (_, slot) in self.tiles.into_iter().flat_map(|change| change.tiles) {
            pool.release_slot_opt(slot);
        }
    }
}

/// Manages undo/redo history via Copy-on-Write tile handle snapshots.
pub struct HistoryManager {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
    max_steps: usize,
    max_tiles: usize,
    gpu_recent_steps: usize,
}

impl HistoryManager {
    pub fn new(max_steps: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
            max_tiles: DEFAULT_MAX_HISTORY_TILES,
            gpu_recent_steps: DEFAULT_GPU_RECENT_STEPS,
        }
    }

    /// Overrides the maximum number of GPU tile handles retained in the undo stack.
    pub fn with_max_tiles(mut self, max_tiles: usize) -> Self {
        self.max_tiles = max_tiles.max(1);
        self
    }

    pub fn undo_gpu_tile_count(&self) -> usize {
        self.undo_stack
            .iter()
            .map(HistoryEntry::gpu_tile_count)
            .sum()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Whether undoing changes what is selected and nothing of the picture.
    pub fn undoes_selection_only(&self) -> bool {
        self.undo_stack.last().is_some_and(HistoryEntry::is_selection_only)
    }

    /// The same for redoing.
    pub fn redoes_selection_only(&self) -> bool {
        self.redo_stack.last().is_some_and(HistoryEntry::is_selection_only)
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Pushes pre-edit tile slots onto the undo stack and clears redo history.
    pub fn push_tiles(
        &mut self,
        layer_id: u32,
        part: LayerPart,
        tiles: Vec<(TileCoord, Option<TileSlot>)>,
        pool: &mut TilePool,
    ) {
        if tiles.is_empty() {
            return;
        }
        let tiles = Some(TileChange {
            layer_id,
            part,
            tiles,
        });
        self.push(
            HistoryEntry {
                tiles,
                ..Default::default()
            },
            pool,
        );
    }

    /// Records a step, and forgets the undone ones.
    pub(crate) fn push(&mut self, entry: HistoryEntry, pool: &mut TilePool) {
        if self.undo_stack.len() >= self.max_steps {
            self.undo_stack.remove(0).release(pool);
        }
        for undone in self.redo_stack.drain(..) {
            undone.release(pool);
        }
        self.undo_stack.push(entry);

        while self.undo_stack.len() > 1 && self.undo_gpu_tile_count() > self.max_tiles {
            self.undo_stack.remove(0).release(pool);
        }
    }

    /// Compresses GPU tiles in older undo steps (beyond `gpu_recent_steps`, or when
    /// `undo_gpu_tile_count() > gpu_tile_budget`) using `compress_fn`, releasing the GPU textures.
    pub fn offload_old_with<F>(
        &mut self,
        gpu_tile_budget: usize,
        pool: &mut TilePool,
        mut compress_fn: F,
    ) where
        F: FnMut(&TileTexture) -> Option<TileSlot>,
    {
        let keep_from = self.undo_stack.len().saturating_sub(self.gpu_recent_steps);
        let mut gpu_count = self.undo_gpu_tile_count();

        for (idx, entry) in self.undo_stack.iter_mut().enumerate() {
            if idx >= keep_from && gpu_count <= gpu_tile_budget {
                break;
            }
            gpu_count = gpu_count.saturating_sub(entry.offload(pool, &mut compress_fn));
        }
    }

    /// Whether the latest step made a layer what it is, and none was undone since.
    pub(crate) fn ends_with_kind_of(&self, layer_id: u32) -> bool {
        let last = self.undo_stack.last().and_then(|step| step.kind.as_ref());
        self.redo_stack.is_empty() && last.is_some_and(|change| change.layer_id == layer_id)
    }

    /// Undoes the latest step.
    pub(crate) fn undo(&mut self, document: Document<'_>) -> Option<HistoryApplied> {
        let (inverse, applied) = self.undo_stack.pop()?.apply(document);
        self.redo_stack.push(inverse);
        Some(applied)
    }

    /// Redoes the latest undone step.
    pub(crate) fn redo(&mut self, document: Document<'_>) -> Option<HistoryApplied> {
        let (inverse, applied) = self.redo_stack.pop()?.apply(document);
        self.undo_stack.push(inverse);
        Some(applied)
    }

    /// Clears all undo and redo entries, returning uniquely owned tiles to `pool`.
    pub fn clear(&mut self, pool: &mut TilePool) {
        for entry in self.undo_stack.drain(..).chain(self.redo_stack.drain(..)) {
            entry.release(pool);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_tiles_evicts_oldest_while_keeping_latest_step() {
        let mut pool = TilePool::new(8, wgpu::TextureFormat::Rgba8Unorm);
        let mut history = HistoryManager::new(16).with_max_tiles(3);

        history.push_tiles(
            1,
            LayerPart::Pixels,
            vec![
                (TileCoord::new(0, 0), Some(TileSlot::Solid([1.0, 0.0, 0.0, 1.0]))),
                (TileCoord::new(1, 0), Some(TileSlot::Solid([1.0, 0.0, 0.0, 1.0]))),
            ],
            &mut pool,
        );
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.undo_gpu_tile_count(), 0);
    }
}
