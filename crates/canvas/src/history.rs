//! Zero-copy Copy-on-Write (CoW) tile-based Undo/Redo history manager.
//!
//! Instead of copying pixels on undo/redo, each history step holds `Option<Arc<TileTexture>>`
//! references to the pre-edit tiles. Undoing or redoing simply swaps handles in the layer's
//! `SparseTileGrid`, taking nanoseconds and issuing zero GPU commands.

use std::sync::Arc;

use crate::layer::Layer;
use crate::tile::{TileCoord, TilePool, TileTexture};

/// A single tile-level undo/redo snapshot targeting a specific layer.
pub struct HistoryEntry {
    pub layer_id: u32,
    pub tiles: Vec<(TileCoord, Option<Arc<TileTexture>>)>,
}

/// Default cap on total GPU tile handles retained across `undo_stack` (512 × 512 KB = 256 MB).
const DEFAULT_MAX_HISTORY_TILES: usize = 512;

/// Manages undo/redo history via Copy-on-Write tile handle snapshots.
pub struct HistoryManager {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
    max_steps: usize,
    max_tiles: usize,
}

impl HistoryManager {
    pub fn new(max_steps: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
            max_tiles: DEFAULT_MAX_HISTORY_TILES,
        }
    }

    /// Overrides the maximum number of GPU tile handles retained in the undo stack.
    pub fn with_max_tiles(mut self, max_tiles: usize) -> Self {
        self.max_tiles = max_tiles.max(1);
        self
    }

    fn undo_tile_count(&self) -> usize {
        self.undo_stack.iter().map(|e| e.tiles.len()).sum()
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

    /// Pushes pre-edit tile handles onto the undo stack and clears redo history.
    pub fn push_tiles(
        &mut self,
        layer_id: u32,
        tiles: Vec<(TileCoord, Option<Arc<TileTexture>>)>,
        pool: &mut TilePool,
    ) {
        if tiles.is_empty() {
            return;
        }
        if self.undo_stack.len() >= self.max_steps {
            let evicted = self.undo_stack.remove(0);
            for (_, tile) in evicted.tiles {
                pool.release_opt(tile);
            }
        }
        for entry in self.redo_stack.drain(..) {
            for (_, tile) in entry.tiles {
                pool.release_opt(tile);
            }
        }
        self.undo_stack.push(HistoryEntry { layer_id, tiles });

        // Enforce GPU tile budget while always keeping at least the most recent undo step.
        while self.undo_stack.len() > 1 && self.undo_tile_count() > self.max_tiles {
            let evicted = self.undo_stack.remove(0);
            for (_, tile) in evicted.tiles {
                pool.release_opt(tile);
            }
        }
    }

    /// Removes all undo/redo entries targeting `layer_id` and returns their tiles to `pool`.
    pub fn prune_layer(&mut self, layer_id: u32, pool: &mut TilePool) {
        let mut i = 0;
        while i < self.undo_stack.len() {
            if self.undo_stack[i].layer_id == layer_id {
                let removed = self.undo_stack.remove(i);
                for (_, tile) in removed.tiles {
                    pool.release_opt(tile);
                }
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.redo_stack.len() {
            if self.redo_stack[j].layer_id == layer_id {
                let removed = self.redo_stack.remove(j);
                for (_, tile) in removed.tiles {
                    pool.release_opt(tile);
                }
            } else {
                j += 1;
            }
        }
    }

    /// Undoes the latest step by swapping its tile handles back into the target layer.
    /// Returns the list of affected tile coordinates so the composite cache can be invalidated.
    pub fn undo(&mut self, layers: &mut [Layer]) -> Option<Vec<TileCoord>> {
        let entry = self.undo_stack.pop()?;
        let Some(layer) = layers.iter_mut().find(|l| l.id == entry.layer_id) else {
            // Target layer no longer exists; drop the stale entry gracefully.
            return None;
        };
        let affected: Vec<TileCoord> = entry.tiles.iter().map(|(c, _)| *c).collect();
        let current = layer.tiles.swap_tiles(entry.tiles);
        self.redo_stack.push(HistoryEntry {
            layer_id: entry.layer_id,
            tiles: current,
        });
        Some(affected)
    }

    /// Redoes the latest undone step by swapping its tile handles back into the target layer.
    /// Returns the list of affected tile coordinates for composite cache invalidation.
    pub fn redo(&mut self, layers: &mut [Layer]) -> Option<Vec<TileCoord>> {
        let entry = self.redo_stack.pop()?;
        let Some(layer) = layers.iter_mut().find(|l| l.id == entry.layer_id) else {
            return None;
        };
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
            for (_, tile) in entry.tiles {
                pool.release_opt(tile);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_layer_removes_matching_undo_and_redo_entries() {
        let mut pool = TilePool::new(8);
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
        let mut pool = TilePool::new(8);
        let mut history = HistoryManager::new(16).with_max_tiles(3);

        history.push_tiles(
            1,
            vec![(TileCoord::new(0, 0), None), (TileCoord::new(1, 0), None)],
            &mut pool,
        );
        history.push_tiles(
            1,
            vec![(TileCoord::new(2, 0), None), (TileCoord::new(3, 0), None)],
            &mut pool,
        );
        // Total would be 4 > 3, so oldest (2 tiles) is evicted, leaving latest (2 tiles).
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.undo_tile_count(), 2);

        // Even a single step larger than max_tiles is still retained.
        history.push_tiles(
            1,
            vec![
                (TileCoord::new(0, 0), None),
                (TileCoord::new(1, 0), None),
                (TileCoord::new(2, 0), None),
                (TileCoord::new(3, 0), None),
            ],
            &mut pool,
        );
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.undo_tile_count(), 4);
    }
}
