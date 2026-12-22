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

/// Manages undo/redo history via Copy-on-Write tile handle snapshots.
pub struct HistoryManager {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
    max_steps: usize,
}

impl HistoryManager {
    pub fn new(max_steps: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
        }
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
