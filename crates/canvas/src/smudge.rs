use laminis_brush::DabInstance;

/// Canvas color pickup and wet paint smearing engine inspired by Krita's Color Smudge paintop.
///
/// Features:
/// - Real-time canvas color pickup with area-weighted radius sampling.
/// - Dynamic paint blending: `C_dab = C_palette * color_rate + C_canvas * (1 - color_rate)`.
/// - Forward paint smearing: active stroke smears picked-up paint across successive dabs.
/// - CPU shadow tracking for sub-millisecond color pickup without GPU pipeline stalls.
#[derive(Clone, Debug)]
pub struct ColorSmudgeEngine {
    pub width: u32,
    pub height: u32,
    pixels: Vec<u8>,
}

impl ColorSmudgeEngine {
    /// Creates a new smudge engine initialized with a clean white canvas.
    pub fn new(width: u32, height: u32) -> Self {
        let size = (width as usize) * (height as usize) * 4;
        let pixels = vec![255u8; size];
        // Set alpha to 255 (opaque white)
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Resets the shadow buffer to a uniform fill color (e.g. `[255, 255, 255, 255]` or `[0, 0, 0, 0]`).
    pub fn reset_with_color(&mut self, color: [u8; 4]) {
        for chunk in self.pixels.chunks_exact_mut(4) {
            chunk.copy_from_slice(&color);
        }
    }

    /// Samples color from the shadow buffer at `(cx, cy)` across `radius`.
    /// Returns straight RGBA in `[0.0, 1.0]`.
    pub fn sample_color(&self, cx: f32, cy: f32, radius: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }

        let r = radius.max(1.0);
        let offsets = [
            (0.0, 0.0, 2.0),
            (-r * 0.5, 0.0, 1.0),
            (r * 0.5, 0.0, 1.0),
            (0.0, -r * 0.5, 1.0),
            (0.0, r * 0.5, 1.0),
        ];

        let mut acc_r = 0.0;
        let mut acc_g = 0.0;
        let mut acc_b = 0.0;
        let mut acc_a = 0.0;
        let mut total_weight = 0.0;

        for (dx, dy, weight) in offsets {
            let px = (cx + dx).round().clamp(0.0, (self.width - 1) as f32) as u32;
            let py = (cy + dy).round().clamp(0.0, (self.height - 1) as f32) as u32;
            let idx = ((py * self.width + px) as usize) * 4;

            if idx + 3 < self.pixels.len() {
                let r_val = self.pixels[idx] as f32 / 255.0;
                let g_val = self.pixels[idx + 1] as f32 / 255.0;
                let b_val = self.pixels[idx + 2] as f32 / 255.0;
                let a_val = self.pixels[idx + 3] as f32 / 255.0;

                acc_r += r_val * weight;
                acc_g += g_val * weight;
                acc_b += b_val * weight;
                acc_a += a_val * weight;
                total_weight += weight;
            }
        }

        if total_weight > 1e-4 {
            [
                acc_r / total_weight,
                acc_g / total_weight,
                acc_b / total_weight,
                acc_a / total_weight,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    }

    /// Blends the dab's color against the canvas color under the dab,
    /// and immediately stamps the resulting wet paint back into the shadow buffer.
    pub fn blend_dab(&mut self, dab: &mut DabInstance, smudge_rate: f32, color_rate: f32) {
        let smudge = smudge_rate.clamp(0.0, 1.0);
        let color_r = color_rate.clamp(0.0, 1.0);

        if smudge > 0.0 || color_r < 1.0 {
            let canvas_col = self.sample_color(
                dab.position[0],
                dab.position[1],
                dab.radius * 0.4,
            );

            if canvas_col[3] > 0.01 {
                // Krita color rate mixing formula:
                // C_out = C_brush * color_rate + C_canvas * (1 - color_rate)
                let mixed_r = dab.color[0] * color_r + canvas_col[0] * (1.0 - color_r);
                let mixed_g = dab.color[1] * color_r + canvas_col[1] * (1.0 - color_r);
                let mixed_b = dab.color[2] * color_r + canvas_col[2] * (1.0 - color_r);

                // Smudge rate modulates deposition opacity
                let mixed_a = dab.color[3] * (1.0 - smudge * (1.0 - canvas_col[3]).max(0.0));

                dab.color = [
                    mixed_r.clamp(0.0, 1.0),
                    mixed_g.clamp(0.0, 1.0),
                    mixed_b.clamp(0.0, 1.0),
                    mixed_a.clamp(0.0, 1.0),
                ];
            }
        }

        // Stamp wet paint into shadow buffer so subsequent dabs drag it forward
        self.stamp_shadow(dab);
    }

    /// Splats dab footprint into the shadow buffer using alpha blending.
    pub fn stamp_shadow(&mut self, dab: &DabInstance) {
        if self.width == 0 || self.height == 0 || dab.radius <= 0.0 || dab.color[3] <= 0.001 {
            return;
        }

        let cx = dab.position[0];
        let cy = dab.position[1];
        let rad = dab.radius;

        let min_x = (cx - rad).floor().max(0.0) as u32;
        let max_x = (cx + rad).ceil().min((self.width - 1) as f32) as u32;
        let min_y = (cy - rad).floor().max(0.0) as u32;
        let max_y = (cy + rad).ceil().min((self.height - 1) as f32) as u32;

        let dab_r = (dab.color[0] * 255.0).clamp(0.0, 255.0);
        let dab_g = (dab.color[1] * 255.0).clamp(0.0, 255.0);
        let dab_b = (dab.color[2] * 255.0).clamp(0.0, 255.0);
        let dab_alpha = dab.color[3].clamp(0.0, 1.0);

        let inv_rad = 1.0 / rad;
        let hardness = dab.hardness.clamp(0.0, 1.0);

        for py in min_y..=max_y {
            let dy = (py as f32 - cy) * inv_rad;
            let row_offset = (py * self.width) as usize;

            for px in min_x..=max_x {
                let dx = (px as f32 - cx) * inv_rad;
                let dist_sq = dx * dx + dy * dy;

                if dist_sq <= 1.0 {
                    let dist = dist_sq.sqrt();
                    let edge = hardness * 0.999;
                    let falloff = if dist <= edge {
                        1.0
                    } else {
                        1.0 - ((dist - edge) / (1.0 - edge)).clamp(0.0, 1.0)
                    };

                    let src_a = (dab_alpha * falloff).clamp(0.0, 1.0);
                    if src_a > 0.005 {
                        let idx = (row_offset + px as usize) * 4;
                        let dst_r = self.pixels[idx] as f32;
                        let dst_g = self.pixels[idx + 1] as f32;
                        let dst_b = self.pixels[idx + 2] as f32;
                        let dst_a = self.pixels[idx + 3] as f32 / 255.0;

                        // Standard Over blending
                        let out_a = src_a + dst_a * (1.0 - src_a);
                        if out_a > 1e-4 {
                            let out_r = (dab_r * src_a + dst_r * dst_a * (1.0 - src_a)) / out_a;
                            let out_g = (dab_g * src_a + dst_g * dst_a * (1.0 - src_a)) / out_a;
                            let out_b = (dab_b * src_a + dst_b * dst_a * (1.0 - src_a)) / out_a;

                            self.pixels[idx] = out_r.clamp(0.0, 255.0) as u8;
                            self.pixels[idx + 1] = out_g.clamp(0.0, 255.0) as u8;
                            self.pixels[idx + 2] = out_b.clamp(0.0, 255.0) as u8;
                            self.pixels[idx + 3] = (out_a * 255.0).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smudge_color_pickup_mixing() {
        let mut engine = ColorSmudgeEngine::new(100, 100);
        // Fill canvas with pure Red: [255, 0, 0, 255]
        engine.reset_with_color([255, 0, 0, 255]);

        // Brush with pure Blue: [0.0, 0.0, 1.0, 1.0]
        let mut dab = DabInstance::new(
            [50.0, 50.0],
            10.0,
            0.8,
            [0.0, 0.0, 1.0, 1.0],
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
        );

        // Blend with color_rate 0.5 (50% blue brush + 50% red canvas = purple)
        engine.blend_dab(&mut dab, 0.5, 0.5);

        assert!((dab.color[0] - 0.5).abs() < 0.05, "Red channel should be ~0.5");
        assert!((dab.color[1] - 0.0).abs() < 0.05, "Green channel should be 0.0");
        assert!((dab.color[2] - 0.5).abs() < 0.05, "Blue channel should be ~0.5");
    }

    #[test]
    fn test_smudge_pure_blender() {
        let mut engine = ColorSmudgeEngine::new(100, 100);
        // Fill canvas with Green: [0, 255, 0, 255]
        engine.reset_with_color([0, 255, 0, 255]);

        // Brush with White, but color_rate = 0.0 (pure blender)
        let mut dab = DabInstance::new(
            [30.0, 30.0],
            8.0,
            0.9,
            [1.0, 1.0, 1.0, 1.0],
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
        );

        engine.blend_dab(&mut dab, 1.0, 0.0);

        // Color should be entirely picked up from canvas (Green)
        assert!((dab.color[0] - 0.0).abs() < 0.05);
        assert!((dab.color[1] - 1.0).abs() < 0.05);
        assert!((dab.color[2] - 0.0).abs() < 0.05);
    }
}
