//! Sparse tile scratch buffer for accumulating in-flight brush strokes.

use laminis_brush::{BrushEffect, BrushSettings};

use crate::layer::LayerPart;
use crate::tile::{SparseTileGrid, TilePool};

/// How an active stroke combines with the target layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StrokeBlendMode {
    /// Standard premultiplied Source-Over painting (`src + dst * (1 - src.a)`).
    #[default]
    Normal,
    /// True transparent erasing (`dst * (1 - src.a)` — Destination-Out).
    Erase,
    /// The stroke's tiles hold the layer's pixels as they were smeared or blurred, and take
    /// their place.
    Retouch,
}

/// How a whole stroke reaches the layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeStyle {
    pub mode: StrokeBlendMode,
    /// How much of the stroke reaches the layer: dabs over each other never exceed it.
    pub opacity: f32,
    /// How much its paint gathers at the rim, as watercolor does.
    pub wet_edge: f32,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            mode: StrokeBlendMode::Normal,
            opacity: 1.0,
            wet_edge: 0.0,
        }
    }
}

impl StrokeStyle {
    /// How strokes of a brush are, or of the brush used as an eraser.
    pub fn of(brush: &BrushSettings, erase: bool) -> Self {
        let mode = match brush.effect {
            _ if erase => StrokeBlendMode::Erase,
            BrushEffect::Paint => StrokeBlendMode::Normal,
            BrushEffect::Smear | BrushEffect::Blur => StrokeBlendMode::Retouch,
        };
        Self {
            mode,
            opacity: brush.opacity.clamp(0.0, 1.0),
            wet_edge: match mode {
                StrokeBlendMode::Normal => brush.wet_edge.clamp(0.0, 1.0),
                _ => 0.0,
            },
        }
    }
}

/// Sparse-tile scratch buffer accumulating dabs for the active stroke.
///
/// Only tiles touched by the stroke are allocated from the shared [`TilePool`],
/// and they are returned immediately on commit or cancel.
pub struct ScratchBuffer {
    pub tiles: SparseTileGrid,
    pub style: StrokeStyle,
    /// What of the layer the stroke is on.
    pub part: LayerPart,
}

impl ScratchBuffer {
    pub fn new() -> Self {
        Self {
            tiles: SparseTileGrid::new(),
            style: StrokeStyle::default(),
            part: LayerPart::Pixels,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Clears all scratch tiles back into `pool` and resets the stroke's style.
    pub fn clear(&mut self, pool: &mut TilePool) {
        self.tiles.clear_into_pool(pool);
        self.style = StrokeStyle::default();
        self.part = LayerPart::Pixels;
    }
}

impl Default for ScratchBuffer {
    fn default() -> Self {
        Self::new()
    }
}
