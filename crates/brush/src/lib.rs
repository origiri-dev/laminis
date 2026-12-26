//! Laminis brush and stroke engine.
//!
//! Inspired by Krita's multi-stage stroke pipeline and CLIP STUDIO's data-driven sub-tools:
//! - Raw event ingestion with pressure, tilt, and timestamps ([`StrokeInput`]).
//! - Multi-level stroke smoothing and physics-based stabilizers ([`StrokeSmoother`], [`SmoothingMode`]).
//! - Uniform distance-based Catmull-Rom spline interpolation ([`SplineInterpolator`]).
//! - Multi-sensor dynamics curves ([`DynamicSetting`], [`BezierCurve`]).
//! - Built-in and custom grayscale brush tip & seamless paper grain textures ([`tip`]).
//! - Persistent JSON-backed sub-tool library ([`BrushDefinition`], [`BrushLibrary`]).
//! - High-level pipeline converting input events into GPU-ready dab instances ([`StrokePipeline`], [`DabInstance`]).

pub mod curve;
pub mod dab;
pub mod dynamic;
pub mod dynamics;
pub mod input;
pub mod library;
pub mod pipeline;
pub mod presets;
pub mod sensor;
pub mod settings;
pub mod smoother;
pub mod spacing;
pub mod spline;
pub mod tip;

pub use curve::BezierCurve;
pub use dab::DabInstance;
pub use dynamic::{DynamicChannel, DynamicSetting};
pub use dynamics::{BrushDynamics, CurvePoint, DynamicsCurve};
pub use input::StrokeInput;
pub use library::{BrushCategory, BrushDefinition, BrushLibrary};
pub use pipeline::StrokePipeline;
pub use presets::BrushPreset;
pub use sensor::{SensorKind, SensorSnapshot, SensorTracker};
pub use settings::{BrushEffect, BrushSettings};
pub use smoother::{SmoothingMode, StrokeSmoother};
pub use spacing::{SpacingAccumulator, SpacingInfo};
pub use spline::{SampledDabPoint, SplineInterpolator, SplineSubStep};
pub use tip::{
    BrushTipKind, GRAIN_TEX_SIZE, GrayscaleTexture, PaperGrainKind, TIP_TEX_SIZE,
    builtin_grain_textures, builtin_tip_textures,
};
