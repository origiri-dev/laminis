//! Sparse tile scratch buffer for accumulating in-flight brush strokes.

use crate::tile::{SparseTileGrid, TilePool};

/// How an active stroke combines with the target layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StrokeBlendMode {
    /// Standard premultiplied Source-Over painting (`src + dst * (1 - src.a)`).
    #[default]
    Normal,
    /// True transparent erasing (`dst * (1 - src.a)` — Destination-Out).
    Erase,
}

/// Sparse-tile scratch buffer accumulating dabs for the active stroke.
///
/// Only tiles touched by the stroke are allocated from the shared [`TilePool`],
/// and they are returned immediately on commit or cancel.
pub struct ScratchBuffer {
    pub tiles: SparseTileGrid,
    pub mode: StrokeBlendMode,
    /// How much of the stroke reaches the layer, on top of what its dabs accumulated.
    pub opacity: f32,
}

impl ScratchBuffer {
    pub fn new() -> Self {
        Self {
            tiles: SparseTileGrid::new(),
            mode: StrokeBlendMode::Normal,
            opacity: 1.0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Clears all scratch tiles back into `pool` and resets stroke mode.
    pub fn clear(&mut self, pool: &mut TilePool) {
        self.tiles.clear_into_pool(pool);
        self.mode = StrokeBlendMode::Normal;
    }
}

impl Default for ScratchBuffer {
    fn default() -> Self {
        Self::new()
    }
}
