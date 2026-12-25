//! Interactive layer / selection transform (`Ctrl+T`): the lifted pixels and
//! where they land. The canvas shows it live tile by tile and keeps a
//! copy-on-write snapshot for cancelling and undo.

use std::collections::{HashMap, HashSet};

use glam::Vec2;
use laminis_color::over;

use crate::tile::{TILE_SIZE, TileCoord, TileSlot, tiles_for_rect};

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

/// An active transform. Pixels are working values of the document.
pub struct TransformSession {
    pub layer_index: usize,
    pub layer_id: u32,
    /// The layer before the transform, for cancelling and undo.
    pub original_tiles: Vec<(TileCoord, Option<TileSlot>)>,
    /// What stays behind, for the tiles the pixels were lifted from.
    pub(crate) base: HashMap<TileCoord, Vec<[f32; 4]>>,
    /// The lifted pixels, tightly cropped.
    pub(crate) cutout: Vec<[f32; 4]>,
    pub cutout_x: u32,
    pub cutout_y: u32,
    pub cutout_w: u32,
    pub cutout_h: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub params: TransformParams,
    /// The tiles that differ from the original now.
    pub(crate) shown: HashSet<TileCoord>,
}

impl TransformSession {
    /// Center pivot of the cutout in canvas pixel coordinates.
    pub fn pivot(&self) -> Vec2 {
        Vec2::new(
            self.cutout_x as f32 + self.cutout_w as f32 * 0.5,
            self.cutout_y as f32 + self.cutout_h as f32 * 0.5,
        )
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

    /// Lays the transformed cutout over the pixels of one tile.
    pub fn render_onto(&self, coord: TileCoord, pixels: &mut [[f32; 4]]) {
        let params = self.params;
        if params.scale_x.abs() < 1e-4 || params.scale_y.abs() < 1e-4 {
            return;
        }
        let (x0, y0, x1, y1) = self.transformed_bounds();
        let (ox, oy) = coord.pixel_origin();
        let pivot = self.pivot();
        let (sin_r, cos_r) = (-params.rotation).sin_cos();
        let hw = self.cutout_w as f32 * 0.5;
        let hh = self.cutout_h as f32 * 0.5;

        for y in y0.max(oy)..y1.min(oy + TILE_SIZE) {
            let dy = (y as f32 + 0.5) - (pivot.y + params.ty);
            for x in x0.max(ox)..x1.min(ox + TILE_SIZE) {
                let dx = (x as f32 + 0.5) - (pivot.x + params.tx);
                // Backwards: rotate, unscale, move to the cutout's own pixels.
                let ux = (dx * cos_r - dy * sin_r) / params.scale_x + hw - 0.5;
                let uy = (dx * sin_r + dy * cos_r) / params.scale_y + hh - 0.5;
                if ux < -0.5
                    || uy < -0.5
                    || ux > self.cutout_w as f32 - 0.5
                    || uy > self.cutout_h as f32 - 0.5
                {
                    continue;
                }
                let sample = self.sample(ux, uy);
                if sample[3] > 1e-4 {
                    let at = ((y - oy) * TILE_SIZE + (x - ox)) as usize;
                    pixels[at] = over(sample, pixels[at]);
                }
            }
        }
    }

    /// The cutout between four of its pixels.
    fn sample(&self, x: f32, y: f32) -> [f32; 4] {
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let fetch = |dx: i64, dy: i64| -> [f32; 4] {
            let (ix, iy) = (x0 as i64 + dx, y0 as i64 + dy);
            let inside = ix >= 0
                && iy >= 0
                && ix < i64::from(self.cutout_w)
                && iy < i64::from(self.cutout_h);
            if inside {
                self.cutout[(iy * i64::from(self.cutout_w) + ix) as usize]
            } else {
                [0.0; 4]
            }
        };
        let (p00, p10, p01, p11) = (fetch(0, 0), fetch(1, 0), fetch(0, 1), fetch(1, 1));
        std::array::from_fn(|c| {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bottom = p01[c] + (p11[c] - p01[c]) * tx;
            top + (bottom - top) * ty
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(params: TransformParams) -> TransformSession {
        TransformSession {
            layer_index: 0,
            layer_id: 1,
            original_tiles: Vec::new(),
            base: HashMap::new(),
            cutout: vec![[1.0, 0.0, 0.0, 1.0]; 16],
            cutout_x: 4,
            cutout_y: 4,
            cutout_w: 4,
            cutout_h: 4,
            canvas_w: 600,
            canvas_h: 32,
            params,
            shown: HashSet::new(),
        }
    }

    fn render(session: &TransformSession, coord: TileCoord) -> Vec<[f32; 4]> {
        let mut pixels = vec![[0.0; 4]; (TILE_SIZE * TILE_SIZE) as usize];
        session.render_onto(coord, &mut pixels);
        pixels
    }

    #[test]
    fn whole_pixel_moves_are_exact() {
        let session = session(TransformParams {
            tx: 10.0,
            ty: 6.0,
            ..TransformParams::default()
        });
        let pixels = render(&session, TileCoord::new(0, 0));
        let at = |x: u32, y: u32| pixels[(y * TILE_SIZE + x) as usize];
        assert_eq!(at(5, 5), [0.0; 4]);
        assert_eq!(at(14, 10), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(at(17, 13), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(at(18, 13), [0.0; 4]);
    }

    #[test]
    fn a_cutout_across_two_tiles_lands_on_both() {
        // From x = 4 to 254: two pixels on each side of the tile edge.
        let session = session(TransformParams {
            tx: 250.0,
            ..TransformParams::default()
        });
        assert_eq!(
            session.landing_tiles(),
            [TileCoord::new(0, 0), TileCoord::new(1, 0)]
        );
        let covered = |tx: u32| {
            let pixels = render(&session, TileCoord::new(tx, 0));
            pixels.iter().filter(|p| p[3] > 0.0).count()
        };
        assert_eq!((covered(0), covered(1)), (8, 8));
    }
}
