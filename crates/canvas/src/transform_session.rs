//! Interactive layer / selection transform (`Ctrl+T`): the lifted pixels and
//! where they land. The GPU draws the tiles they land on anew for every change;
//! a copy-on-write snapshot is kept for cancelling and undo.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Affine2, Vec2};

use crate::tile::{TileCoord, TileSlot, TileTexture, tiles_for_rect};
use crate::transform_pipeline::Cutout;

/// Affine transform parameters around the captured region's center pivot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformParams {
    pub tx: f32,
    pub ty: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rotation: f32, // radians
}

impl Default for TransformParams {
    fn default() -> Self {
        Self {
            tx: 0.0,
            ty: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            rotation: 0.0,
        }
    }
}

/// An active transform. The pixels are on the GPU: only where they are changes.
pub struct TransformSession {
    pub layer_index: usize,
    pub layer_id: u32,
    /// The layer before the transform, for cancelling and undo.
    pub original_tiles: Vec<(TileCoord, Option<TileSlot>)>,
    /// What stays behind in the tiles the pixels were lifted from; `None` where
    /// nothing does.
    pub(crate) base: HashMap<TileCoord, Option<Arc<TileTexture>>>,
    /// The lifted pixels.
    pub(crate) cutout: Cutout,
    pub cutout_x: u32,
    pub cutout_y: u32,
    pub cutout_w: u32,
    pub cutout_h: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub params: TransformParams,
    /// The tiles drawn for it that the layer has now.
    pub(crate) drawn: HashMap<TileCoord, Arc<TileTexture>>,
    /// Those the layer no longer has, to draw others on.
    pub(crate) spare: Vec<Arc<TileTexture>>,
}

impl TransformSession {
    /// Center pivot of the cutout in canvas pixel coordinates.
    pub fn pivot(&self) -> Vec2 {
        Vec2::new(
            self.cutout_x as f32 + self.cutout_w as f32 * 0.5,
            self.cutout_y as f32 + self.cutout_h as f32 * 0.5,
        )
    }

    /// Takes where something was on the canvas to where it is now.
    pub fn map(&self) -> Affine2 {
        let TransformParams {
            tx,
            ty,
            scale_x,
            scale_y,
            rotation,
        } = self.params;
        let pivot = self.pivot();
        let (scale, moved) = (Vec2::new(scale_x, scale_y), Vec2::new(tx, ty));
        Affine2::from_scale_angle_translation(scale, rotation, pivot + moved)
            * Affine2::from_translation(-pivot)
    }

    /// The box around the cutout: takes the unit square to where it is now.
    pub fn frame(&self) -> Affine2 {
        let size = Vec2::new(self.cutout_w as f32, self.cutout_h as f32);
        let corner = Vec2::new(self.cutout_x as f32, self.cutout_y as f32);
        self.map() * Affine2::from_scale_angle_translation(size, 0.0, corner)
    }

    /// The box `(min_x, min_y, max_x, max_y)` on the canvas the transformed
    /// cutout lies in.
    pub fn transformed_bounds(&self) -> (u32, u32, u32, u32) {
        let p = self.pivot();
        let hw = self.cutout_w as f32 * 0.5;
        let hh = self.cutout_h as f32 * 0.5;
        let (sin_r, cos_r) = self.params.rotation.sin_cos();

        let mut min = Vec2::INFINITY;
        let mut max = Vec2::NEG_INFINITY;
        for (lx, ly) in [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)] {
            let sx = lx * self.params.scale_x;
            let sy = ly * self.params.scale_y;
            let corner = Vec2::new(
                sx * cos_r - sy * sin_r + p.x + self.params.tx,
                sx * sin_r + sy * cos_r + p.y + self.params.ty,
            );
            min = min.min(corner);
            max = max.max(corner);
        }

        let clamp = |v: f32, size: u32| v.clamp(0.0, size as f32) as u32;
        (
            clamp(min.x.floor() - 1.0, self.canvas_w),
            clamp(min.y.floor() - 1.0, self.canvas_h),
            clamp(max.x.ceil() + 1.0, self.canvas_w),
            clamp(max.y.ceil() + 1.0, self.canvas_h),
        )
    }

    /// Takes canvas pixels to those of the cutout; `None` if it has no size.
    pub(crate) fn back(&self) -> Option<Affine2> {
        let scale = Vec2::new(self.params.scale_x, self.params.scale_y).abs();
        let corner = Vec2::new(self.cutout_x as f32, self.cutout_y as f32);
        (scale.min_element() >= 1e-4)
            .then(|| Affine2::from_translation(-corner) * self.map().inverse())
    }

    /// The tiles the transformed cutout lies on.
    pub fn landing_tiles(&self) -> Vec<TileCoord> {
        let (x0, y0, x1, y1) = self.transformed_bounds();
        tiles_for_rect(
            x0 as f32,
            y0 as f32,
            x1 as f32,
            y1 as f32,
            self.canvas_w,
            self.canvas_h,
        )
    }
}
