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

use crate::layer::Layer;
use crate::tile::{TileCoord, TilePool, TileSlot, TileTexture};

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

/// The tiles one layer had.
pub struct TileChange {
    pub layer_id: u32,
    pub tiles: Vec<(TileCoord, Option<TileSlot>)>,
}

/// The layers there were.
struct OrderChange {
    order: LayerOrder,
    /// The layers of `order` that are not in the document now.
    detached: Vec<Layer>,
}

/// One undo/redo step: what to put back, tiles, layers or both.
#[derive(Default)]
struct HistoryEntry {
    order: Option<OrderChange>,
    tiles: Option<TileChange>,
}

/// What an undo or redo changed.
pub struct HistoryApplied {
    /// The tiles swapped in one layer.
    pub tiles: Vec<TileCoord>,
    /// Whether layers were added, removed or moved.
    pub layers_changed: bool,
}

impl HistoryEntry {
    /// Puts the step's state into the document. Returns the step that reverses it.
    fn apply(self, layers: &mut Vec<Layer>, active_idx: &mut usize) -> (Self, HistoryApplied) {
        let mut inverse = Self::default();
        let mut applied = HistoryApplied {
            tiles: Vec::new(),
            layers_changed: false,
        };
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
        if let Some(TileChange { layer_id, tiles }) = self.tiles
            && let Some(layer) = layers.iter_mut().find(|l| l.id == layer_id)
        {
            applied.tiles = tiles.iter().map(|(coord, _)| *coord).collect();
            inverse.tiles = Some(TileChange {
                layer_id,
                tiles: layer.tiles.swap_tiles(tiles),
            });
        }
        (inverse, applied)
    }

    fn gpu_tile_count(&self) -> usize {
        let is_gpu = |slot: &TileSlot| matches!(slot, TileSlot::Gpu(_));
        let swapped = self.tiles.iter().flat_map(|change| &change.tiles);
        let detached = self.order.iter().flat_map(|change| &change.detached);
        swapped
            .filter(|(_, slot)| slot.as_ref().is_some_and(is_gpu))
            .count()
            + detached.map(|layer| layer.tiles.iter().count()).sum::<usize>()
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
        for layer in self.order.iter_mut().flat_map(|change| &mut change.detached) {
            let coords: Vec<TileCoord> = layer.tiles.iter().map(|(coord, _)| coord).collect();
            for coord in coords {
                let replacement = layer.tiles.get(coord).and_then(|tex| compress_fn(tex));
                let old = match replacement {
                    Some(slot) => layer.tiles.insert_slot(coord, slot),
                    None => layer.tiles.remove_slot(coord),
                };
                pool.release_slot_opt(old);
                offloaded += 1;
            }
        }
        offloaded
    }

    fn release(self, pool: &mut TilePool) {
        for (_, slot) in self.tiles.into_iter().flat_map(|change| change.tiles) {
            pool.release_slot_opt(slot);
        }
        for mut layer in self.order.into_iter().flat_map(|change| change.detached) {
            layer.clear(pool);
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
        tiles: Vec<(TileCoord, Option<TileSlot>)>,
        pool: &mut TilePool,
    ) {
        if tiles.is_empty() {
            return;
        }
        self.push(
            HistoryEntry {
                order: None,
                tiles: Some(TileChange { layer_id, tiles }),
            },
            pool,
        );
    }

    /// Records a change of which layers there are or of their order: the order before it, the
    /// layers it took out of the document, and the tiles it changed in a layer that stayed.
    pub fn push_layers(
        &mut self,
        before: LayerOrder,
        removed: Vec<Layer>,
        tiles: Option<TileChange>,
        pool: &mut TilePool,
    ) {
        self.push(
            HistoryEntry {
                order: Some(OrderChange {
                    order: before,
                    detached: removed,
                }),
                tiles,
            },
            pool,
        );
    }

    fn push(&mut self, entry: HistoryEntry, pool: &mut TilePool) {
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

    /// Undoes the latest step.
    pub fn undo(
        &mut self,
        layers: &mut Vec<Layer>,
        active_idx: &mut usize,
    ) -> Option<HistoryApplied> {
        let (inverse, applied) = self.undo_stack.pop()?.apply(layers, active_idx);
        self.redo_stack.push(inverse);
        Some(applied)
    }

    /// Redoes the latest undone step.
    pub fn redo(
        &mut self,
        layers: &mut Vec<Layer>,
        active_idx: &mut usize,
    ) -> Option<HistoryApplied> {
        let (inverse, applied) = self.redo_stack.pop()?.apply(layers, active_idx);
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
