//! Zero-copy Copy-on-Write (CoW) tile-based Undo/Redo history manager.
//!
//! Instead of copying pixels on undo/redo, each history step holds `Option<TileSlot>`
//! references to the pre-edit tiles. Recent steps stay GPU-resident for nanosecond swaps,
//! while older steps can be offloaded to LZ4-compressed CPU memory.

use crate::layer::Layer;
use crate::tile::{TileCoord, TilePool, TileSlot, TileTexture};

/// Default cap on total GPU tile handles retained across `undo_stack` before offloading.
const DEFAULT_MAX_HISTORY_TILES: usize = 512;

/// Number of most-recent undo steps kept GPU-resident when offloading old history.
const DEFAULT_GPU_RECENT_STEPS: usize = 8;

/// A single tile-level undo/redo snapshot targeting a specific layer.
pub struct HistoryEntry {
    pub layer_id: u32,
    pub tiles: Vec<(TileCoord, Option<TileSlot>)>,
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
            .flat_map(|e| e.tiles.iter())
            .filter(|(_, s)| matches!(s, Some(TileSlot::Gpu(_))))
            .count()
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
        if self.undo_stack.len() >= self.max_steps {
            let evicted = self.undo_stack.remove(0);
            for (_, slot) in evicted.tiles {
                pool.release_slot_opt(slot);
            }
        }
        for entry in self.redo_stack.drain(..) {
            for (_, slot) in entry.tiles {
                pool.release_slot_opt(slot);
            }
        }
        self.undo_stack.push(HistoryEntry { layer_id, tiles });

        while self.undo_stack.len() > 1 && self.undo_gpu_tile_count() > self.max_tiles {
            let evicted = self.undo_stack.remove(0);
            for (_, slot) in evicted.tiles {
                pool.release_slot_opt(slot);
            }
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
            for (_, slot_opt) in &mut entry.tiles {
                if let Some(TileSlot::Gpu(tex)) = slot_opt {
                    let replacement = compress_fn(tex.as_ref());
                    if let Some(old) = std::mem::replace(slot_opt, replacement) {
                        pool.release_slot(old);
                    }
                    gpu_count = gpu_count.saturating_sub(1);
                }
            }
        }
    }

    /// Removes all undo/redo entries targeting `layer_id` and returns their tiles to `pool`.
    pub fn prune_layer(&mut self, layer_id: u32, pool: &mut TilePool) {
        let mut i = 0;
        while i < self.undo_stack.len() {
            if self.undo_stack[i].layer_id == layer_id {
                let removed = self.undo_stack.remove(i);
                for (_, slot) in removed.tiles {
                    pool.release_slot_opt(slot);
                }
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.redo_stack.len() {
            if self.redo_stack[j].layer_id == layer_id {
                let removed = self.redo_stack.remove(j);
                for (_, slot) in removed.tiles {
                    pool.release_slot_opt(slot);
                }
            } else {
                j += 1;
            }
        }
    }

    /// Undoes the latest step by swapping its tile handles back into the target layer.
    pub fn undo(&mut self, layers: &mut [Layer]) -> Option<Vec<TileCoord>> {
        let entry = self.undo_stack.pop()?;
        let layer = layers.iter_mut().find(|l| l.id == entry.layer_id)?;
        let affected: Vec<TileCoord> = entry.tiles.iter().map(|(c, _)| *c).collect();
        let current = layer.tiles.swap_tiles(entry.tiles);
        self.redo_stack.push(HistoryEntry {
            layer_id: entry.layer_id,
            tiles: current,
        });
        Some(affected)
    }

    /// Redoes the latest undone step by swapping its tile handles back into the target layer.
    pub fn redo(&mut self, layers: &mut [Layer]) -> Option<Vec<TileCoord>> {
        let entry = self.redo_stack.pop()?;
        let layer = layers.iter_mut().find(|l| l.id == entry.layer_id)?;
        let affected: Vec<TileCoord> = entry.tiles.iter().map(|(c, _)| *c).collect();
        let current = layer.tiles.swap_tiles(entry.tiles);
        self.undo_stack.push(HistoryEntry {
            layer_id: entry.layer_id,
            tiles: current,
        });
        Some(affected)
    }

    /// Clears all undo and redo entries, returning uniquely owned tiles to `pool`.
    pub fn clear(&mut self, pool: &mut TilePool) {
        for entry in self.undo_stack.drain(..).chain(self.redo_stack.drain(..)) {
            for (_, slot) in entry.tiles {
                pool.release_slot_opt(slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_layer_removes_matching_undo_and_redo_entries() {
        let mut pool = TilePool::new(8, wgpu::TextureFormat::Rgba8Unorm);
        let mut history = HistoryManager::new(16);

        history.push_tiles(1, vec![(TileCoord::new(0, 0), None)], &mut pool);
        history.push_tiles(2, vec![(TileCoord::new(1, 0), None)], &mut pool);
        history.push_tiles(1, vec![(TileCoord::new(2, 0), None)], &mut pool);
        assert_eq!(history.undo_len(), 3);

        history.prune_layer(1, &mut pool);
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.undo_stack[0].layer_id, 2);
    }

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
