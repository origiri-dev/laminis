//! Interactive Layer / Selection Transform Session (`Ctrl+T`) with bilinear
//! resampling preview and CoW Undo snapshot preservation.

use std::sync::Arc;

use glam::Vec2;

use crate::tile::{TileCoord, TileTexture};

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

/// Active interactive transform session (`Ctrl+T`).
pub struct TransformSession {
    pub layer_index: usize,
    pub layer_id: u32,
    /// Full pre-transform CoW tile snapshot for O(1) cancel or undo push on commit.
    pub original_tiles: Vec<(TileCoord, Option<Arc<TileTexture>>)>,
    /// Background layer pixels (with the transformed selection region lifted/cleared).
    pub base_rgba: Vec<u8>,
    /// Tight cropped cutout RGBA8 pixels being transformed.
    pub cutout_rgba: Vec<u8>,
    pub cutout_x: u32,
    pub cutout_y: u32,
    pub cutout_w: u32,
    pub cutout_h: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub params: TransformParams,
}

impl TransformSession {
    /// Center pivot of the cutout in canvas pixel coordinates.
    pub fn pivot(&self) -> Vec2 {
        Vec2::new(
            self.cutout_x as f32 + self.cutout_w as f32 * 0.5,
            self.cutout_y as f32 + self.cutout_h as f32 * 0.5,
        )
    }

    /// Computes the destination canvas bounding box `(min_x, min_y, max_x, max_y)` of the
    /// transformed cutout.
    pub fn transformed_bounds(&self) -> (u32, u32, u32, u32) {
        let p = self.pivot();
        let hw = self.cutout_w as f32 * 0.5;
        let hh = self.cutout_h as f32 * 0.5;
        let cos_r = self.params.rotation.cos();
        let sin_r = self.params.rotation.sin();

        let corners = [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for (lx, ly) in corners {
            let sx = lx * self.params.scale_x;
            let sy = ly * self.params.scale_y;
            let rx = sx * cos_r - sy * sin_r + p.x + self.params.tx;
            let ry = sx * sin_r + sy * cos_r + p.y + self.params.ty;
            min_x = min_x.min(rx);
            min_y = min_y.min(ry);
            max_x = max_x.max(rx);
            max_y = max_y.max(ry);
        }

        let x0 = (min_x.floor() - 1.0).clamp(0.0, self.canvas_w as f32) as u32;
        let y0 = (min_y.floor() - 1.0).clamp(0.0, self.canvas_h as f32) as u32;
        let x1 = (max_x.ceil() + 1.0).clamp(0.0, self.canvas_w as f32) as u32;
        let y1 = (max_y.ceil() + 1.0).clamp(0.0, self.canvas_h as f32) as u32;
        (x0, y0, x1, y1)
    }

    /// Renders `self.base_rgba` + bilinearly resampled `self.cutout_rgba` into a full canvas RGBA8 buffer.
    pub fn render_composite_rgba(&self) -> Vec<u8> {
        let mut out = self.base_rgba.clone();
        if self.cutout_w == 0 || self.cutout_h == 0 {
            return out;
        }
        if self.params.scale_x.abs() < 1e-4 || self.params.scale_y.abs() < 1e-4 {
            return out;
        }

        let (x0, y0, x1, y1) = self.transformed_bounds();
        let pivot = self.pivot();
        let cos_r = (-self.params.rotation).cos();
        let sin_r = (-self.params.rotation).sin();
        let inv_sx = 1.0 / self.params.scale_x;
        let inv_sy = 1.0 / self.params.scale_y;
        let hw = self.cutout_w as f32 * 0.5;
        let hh = self.cutout_h as f32 * 0.5;
        let cw = self.cutout_w as i32;
        let ch = self.cutout_h as i32;
        let out_w = self.canvas_w as usize;

        for y in y0..y1 {
            let dy = (y as f32 + 0.5) - (pivot.y + self.params.ty);
            let row = y as usize * out_w;
            for x in x0..x1 {
                let dx = (x as f32 + 0.5) - (pivot.x + self.params.tx);
                // Inverse transform: rotate back, unscale, shift to cutout local coords
                let ux = (dx * cos_r - dy * sin_r) * inv_sx + hw - 0.5;
                let uy = (dx * sin_r + dy * cos_r) * inv_sy + hh - 0.5;

                if ux < -0.5 || uy < -0.5 || ux > (cw as f32 - 0.5) || uy > (ch as f32 - 0.5) {
                    continue;
                }

                let sampled = sample_bilinear_rgba(&self.cutout_rgba, cw, ch, ux, uy);
                let sa = sampled[3];
                if sa <= 1e-4 {
                    continue;
                }

                // Alpha-over onto `base_rgba`
                let off = (row + x as usize) * 4;
                let dr = out[off] as f32 / 255.0;
                let dg = out[off + 1] as f32 / 255.0;
                let db = out[off + 2] as f32 / 255.0;
                let da = out[off + 3] as f32 / 255.0;

                let out_a = sa + da * (1.0 - sa);
                if out_a > 1e-5 {
                    let sr = sampled[0];
                    let sg = sampled[1];
                    let sb = sampled[2];
                    let out_r = (sr * sa + dr * da * (1.0 - sa)) / out_a;
                    let out_g = (sg * sa + dg * da * (1.0 - sa)) / out_a;
                    let out_b = (sb * sa + db * da * (1.0 - sa)) / out_a;
                    out[off] = (out_r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 1] = (out_g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 2] = (out_b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 3] = (out_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
        out
    }
}

/// Bilinear RGBA8 sampling with premultiplied-alpha weighting to avoid dark edge fringing.
fn sample_bilinear_rgba(buf: &[u8], w: i32, h: i32, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;

    let fetch = |ix: i32, iy: i32| -> [f32; 4] {
        if ix < 0 || iy < 0 || ix >= w || iy >= h {
            return [0.0; 4];
        }
        let off = ((iy * w + ix) * 4) as usize;
        let a = buf[off + 3] as f32 / 255.0;
        [
            (buf[off] as f32 / 255.0) * a,
            (buf[off + 1] as f32 / 255.0) * a,
            (buf[off + 2] as f32 / 255.0) * a,
            a,
        ]
    };

    let p00 = fetch(x0, y0);
    let p10 = fetch(x0 + 1, y0);
    let p01 = fetch(x0, y0 + 1);
    let p11 = fetch(x0 + 1, y0 + 1);

    let mut premul = [0.0f32; 4];
    for c in 0..4 {
        let top = p00[c] + (p10[c] - p00[c]) * tx;
        let bot = p01[c] + (p11[c] - p01[c]) * tx;
        premul[c] = top + (bot - top) * ty;
    }

    let a = premul[3].clamp(0.0, 1.0);
    if a <= 1e-5 {
        return [0.0; 4];
    }
    [
        (premul[0] / a).clamp(0.0, 1.0),
        (premul[1] / a).clamp(0.0, 1.0),
        (premul[2] / a).clamp(0.0, 1.0),
        a,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_translation_moves_cutout_accurately() {
        let mut cutout = vec![0u8; 4 * 4 * 4];
        for px in cutout.chunks_exact_mut(4) {
            px.copy_from_slice(&[255, 0, 0, 255]);
        }
        let session = TransformSession {
            layer_index: 0,
            layer_id: 1,
            original_tiles: Vec::new(),
            base_rgba: vec![0u8; 32 * 32 * 4],
            cutout_rgba: cutout,
            cutout_x: 4,
            cutout_y: 4,
            cutout_w: 4,
            cutout_h: 4,
            canvas_w: 32,
            canvas_h: 32,
            params: TransformParams {
                tx: 10.0,
                ty: 6.0,
                scale_x: 1.0,
                scale_y: 1.0,
                rotation: 0.0,
            },
        };
        let rendered = session.render_composite_rgba();
        // Original position (5, 5) should now be transparent
        assert_eq!(rendered[(5 * 32 + 5) * 4 + 3], 0);
        // Translated position (15, 11) should be opaque red
        let dst = (11 * 32 + 15) * 4;
        assert_eq!(rendered[dst], 255);
        assert_eq!(rendered[dst + 3], 255);
    }
}
