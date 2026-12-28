//! Interactive layer / selection transform (`Ctrl+T`): the lifted pixels and
//! where they land. The GPU draws the tiles they land on anew for every change;
//! a copy-on-write snapshot is kept for cancelling and undo.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Affine2, Vec2};

use crate::image::{Placement, linear, tiles_under};
use crate::tile::{TileCoord, TileSlot, TileTexture};
use crate::transform_pipeline::Cutout;

/// Affine transform parameters around the captured region's center pivot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformParams {
    pub tx: f32,
    pub ty: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rotation: f32, // radians
    /// How far upright sides lean. Only an image that was sized unevenly while turned has any.
    pub skew: f32,
}

impl Default for TransformParams {
    fn default() -> Self {
        Self {
            tx: 0.0,
            ty: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            rotation: 0.0,
            skew: 0.0,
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
    /// Whether it is where an image or text is that changes. Its size on the canvas counts from its
    /// own, so what it begins with is no default.
    pub(crate) is_placing: bool,
    /// Where the upper left corner of the cutout is without the transform, and its size.
    pub corner: Vec2,
    pub size: Vec2,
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
        self.corner + self.size * 0.5
    }

    /// Takes where something was on the canvas to where it is now.
    pub fn map(&self) -> Affine2 {
        let p = self.params;
        let moved = Vec2::new(p.tx, p.ty);
        let sized = linear(Vec2::new(p.scale_x, p.scale_y), p.rotation, p.skew);
        Affine2::from_mat2_translation(sized, self.pivot() + moved)
            * Affine2::from_translation(-self.pivot())
    }

    /// The box around the cutout: takes the unit square to where it is now.
    pub fn frame(&self) -> Affine2 {
        self.map() * Affine2::from_scale_angle_translation(self.size, 0.0, self.corner)
    }

    /// Where the image or text is now, if it is one that is transformed.
    pub(crate) fn placement(&self) -> Placement {
        let p = self.params;
        Placement {
            center: self.pivot() + Vec2::new(p.tx, p.ty),
            scale: Vec2::new(p.scale_x, p.scale_y),
            rotation: p.rotation,
            skew: p.skew,
        }
    }

    /// Takes canvas pixels to those of the cutout; `None` if it has no size.
    pub(crate) fn back(&self) -> Option<Affine2> {
        back_to_pixels(self.map() * Affine2::from_translation(self.corner), self.size, &self.cutout)
    }

    /// The tiles the transformed cutout lies on.
    pub fn landing_tiles(&self) -> Vec<TileCoord> {
        tiles_under(self.frame(), self.canvas_w, self.canvas_h)
    }
}

/// Takes canvas pixels to those of `cutout`, by what takes a thing of `size` to the canvas: the
/// cutout may have fewer pixels than that. `None` where it leaves nothing of it.
pub(crate) fn back_to_pixels(onto: Affine2, size: Vec2, cutout: &Cutout) -> Option<Affine2> {
    let sides = Vec2::new(onto.matrix2.x_axis.length(), onto.matrix2.y_axis.length());
    let seen = sides.min_element() >= 1e-4 && onto.matrix2.determinant() != 0.0;
    seen.then(|| Affine2::from_scale(cutout.size() / size) * onto.inverse())
}
