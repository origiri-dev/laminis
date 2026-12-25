use laminis_brush::DabInstance;
use laminis_color::{BlendSpace, PixelFormat, Precision, over};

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
    /// 8 bits per channel are enough here, in the document's blend space.
    format: PixelFormat,
    pixels: Vec<u8>,
}

impl ColorSmudgeEngine {
    /// Creates a new smudge engine initialized with a clean white canvas.
    pub fn new(width: u32, height: u32, blend_space: BlendSpace) -> Self {
        let mut engine = Self {
            width,
            height,
            format: PixelFormat::new(blend_space, Precision::U8),
            pixels: vec![0; (width as usize) * (height as usize) * 4],
        };
        engine.reset_with_color([255; 4]);
        engine
    }

    /// Resets the shadow buffer to a uniform straight sRGB color.
    pub fn reset_with_color(&mut self, color: [u8; 4]) {
        let stored = self.format.encode(&[self.format.blend_space.enter_u8(color)]);
        for pixel in self.pixels.chunks_exact_mut(4) {
            pixel.copy_from_slice(&stored);
        }
    }

    fn pixel(&self, index: usize) -> [f32; 4] {
        self.format.decode(&self.pixels[index..index + 4])[0]
    }

    /// Samples color from the shadow buffer at `(cx, cy)` across `radius`.
    /// Returns a working value (premultiplied, in the blend space).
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

        let mut sum = [0.0f32; 4];
        let mut total = 0.0;
        for (dx, dy, weight) in offsets {
            let px = (cx + dx).round().clamp(0.0, (self.width - 1) as f32) as u32;
            let py = (cy + dy).round().clamp(0.0, (self.height - 1) as f32) as u32;
            let pixel = self.pixel(((py * self.width + px) as usize) * 4);
            for (sum, value) in sum.iter_mut().zip(pixel) {
                *sum += value * weight;
            }
            total += weight;
        }
        sum.map(|c| c / total)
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
                // Krita's color rate, on straight colors in the blend space:
                // C_out = C_brush * color_rate + C_canvas * (1 - color_rate)
                let space = self.format.blend_space;
                let [r, g, b, a] = dab.color;
                let brush = space.from_srgb([r, g, b]);
                let mixed = std::array::from_fn(|c| {
                    brush[c] * color_r + canvas_col[c] / canvas_col[3] * (1.0 - color_r)
                });
                let [r, g, b] = space.to_srgb(mixed).map(|c| c.clamp(0.0, 1.0));

                // Smudge rate modulates deposition opacity
                let a = a * (1.0 - smudge * (1.0 - canvas_col[3]).max(0.0));
                dab.color = [r, g, b, a.clamp(0.0, 1.0)];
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

        let [r, g, b, dab_alpha] = dab.color;
        let dab_alpha = dab_alpha.clamp(0.0, 1.0);
        let paint = self.format.blend_space.enter([r, g, b, 1.0]);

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
                        let mixed = over(paint.map(|c| c * src_a), self.pixel(idx));
                        let stored = self.format.encode(&[mixed]);
                        self.pixels[idx..idx + 4].copy_from_slice(&stored);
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
        let mut engine = ColorSmudgeEngine::new(100, 100, BlendSpace::Srgb);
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
        let mut engine = ColorSmudgeEngine::new(100, 100, BlendSpace::Srgb);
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
