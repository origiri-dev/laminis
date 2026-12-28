//! Laminis 2D GPU-first sparse-tile canvas engine (`256×256` tiles + CoW undo).
//!
//! Provides:
//! - Pixels in the document's own blend space and precision ([`PixelFormat`], from `laminis-color`).
//! - Sparse `256 × 256` GPU tile storage, recycling pool, and CoW grid ([`tile`]).
//! - Tile-aware hardware dab instancing renderer with selection masking ([`DabPipeline`]).
//! - Sparse scratch buffer supporting normal painting and true transparent erasing ([`ScratchBuffer`], [`StrokeBlendMode`]).
//! - Shader-based 14-mode layer blending, clipping masks, alpha lock, marching ants, and GPU brush cursor ([`CompositePipeline`]).
//! - Zero-copy Copy-on-Write Undo/Redo ([`HistoryManager`]).
//! - Selection mask, Flood Fill (Bucket), and interactive Transform sessions ([`selection`], [`flood_fill`], [`transform_session`]).
//! - 2D viewport transform with pan, zoom, rotation, and mirror flips ([`CanvasTransform`]).

mod ants;
pub mod canvas;
pub mod composite_pipeline;
pub mod dab_pipeline;
pub mod fill;
pub mod filter;
pub mod flood_fill;
pub mod guides;
mod handles;
pub mod history;
mod image;
pub mod layer;
mod mask;
mod object;
pub mod preview;
mod resize;
mod retouch;
mod text;
pub mod scratch;
pub mod selection;
pub mod smudge;
pub mod thumbnail;
pub mod tile;
pub mod transform;
mod transform_pipeline;
pub mod transform_session;

pub use ants::{Ants, AntsStyle, SelectionDraft};
pub use canvas::Canvas;
pub use composite_pipeline::{CompositePipeline, CursorOverlay};
pub use dab_pipeline::DabPipeline;
pub use filter::{FilterKind, FilterParams, FilterPipeline, FilterSession};
pub use flood_fill::{FillReference, FillSettings};
pub use guides::{
    CanvasGuides, GridSettings, PerspectiveMode, PerspectiveRuler, PerspectiveStrokeLock,
    ShapeKind, ShapePreview, SymmetryMode, SymmetryRuler, constrain_shape_end,
    generate_shape_outline_dabs,
};
pub use handles::{HandleBox, HandleStyle};
pub use history::HistoryManager;
pub use image::{EmbeddedImage, Placement};
pub use laminis_color::{BlendMode, BlendSpace, PixelFormat, Precision};
pub use fill::{Gradient, GradientKind};
pub use layer::{Layer, LayerKind, LayerMask, LayerMetadata, LayerPart};
pub use preview::BrushPreviewer;
pub use scratch::{ScratchBuffer, StrokeBlendMode, StrokeStyle};
pub use selection::{SelectionMask, SelectionMode};
pub use smudge::ColorSmudgeEngine;
pub use laminis_text::{Align, Direction, Layout, Place, Text, default_family, families, has_family, weights};
pub use text::{SetText, Writing};
pub use thumbnail::LayerThumbnail;
pub use tile::{
    CompressedTile, SparseTileGrid, TILE_SIZE, TileCoord, TilePool,
    TileSlot, TileTexture,
};
pub use transform::CanvasTransform;
pub use transform_session::{TransformParams, TransformSession};
