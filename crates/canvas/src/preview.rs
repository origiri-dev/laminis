//! What a brush looks like: one stroke of it, painted by the engine itself.

use std::time::Duration;

use glam::Vec2;
use laminis_brush::{BrushDefinition, GrayscaleTexture, SmoothingMode, StrokeInput, StrokePipeline};
use laminis_color::PixelFormat;

use crate::canvas::Canvas;
use crate::scratch::StrokeStyle;

/// Paints sample strokes on a small canvas of its own.
pub struct BrushPreviewer {
    canvas: Canvas,
}

impl BrushPreviewer {
    /// Previews of `width` by `height` pixels. The textures are those the brushes refer to.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        tips: &[GrayscaleTexture],
        grains: &[GrayscaleTexture],
    ) -> Self {
        let display = wgpu::TextureFormat::Rgba8Unorm;
        let mut canvas = Canvas::new(device, width, height, display, PixelFormat::default());
        canvas.load_brush_textures(device, queue, tips, grains);
        Self { canvas }
    }

    /// Takes the textures brushes refer to anew.
    pub fn load_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tips: &[GrayscaleTexture],
        grains: &[GrayscaleTexture],
    ) {
        self.canvas.load_brush_textures(device, queue, tips, grains);
    }

    pub fn size(&self) -> (u32, u32) {
        (self.canvas.width, self.canvas.height)
    }

    /// A stroke of `brush` from left to right, pressed hardest in the middle: straight sRGB RGBA
    /// pixels on nothing. Its color is `color`; a brush without a color of its own goes over
    /// stripes. Brushes too large for the picture are shown smaller.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        brush: &BrushDefinition,
        color: [f32; 4],
    ) -> Vec<u8> {
        let canvas = &mut self.canvas;
        let (width, height) = (canvas.width as f32, canvas.height as f32);
        let tip = canvas.resolve_tip_index(&brush.tip);
        let grain = canvas.resolve_grain_index(&brush.grain);
        let mut settings = brush.to_runtime_settings(color, tip, grain);
        settings.color = color;
        settings.smoothing = SmoothingMode::None;
        let largest = height * 0.36 / settings.aspect_ratio.max(1.0).sqrt();
        settings.radius = settings.radius.min(largest);

        if !settings.uses_own_color() {
            canvas.write_layer_pixels(0, device, queue, &stripes(canvas.width, canvas.height));
        }

        let margin = height * 0.5;
        let point = |t: f32| {
            let x = margin + (width - margin * 2.0) * t;
            let y = height * (0.5 - 0.14 * (t * std::f32::consts::TAU).sin());
            let pressure = (t * std::f32::consts::PI).sin().max(0.0).powf(0.7);
            let time = Duration::from_secs_f32(t * 0.6);
            StrokeInput::new(Vec2::new(x, y), pressure, time)
        };
        const STEPS: usize = 64;
        let mut pipeline = StrokePipeline::new(settings.clone());
        let mut dabs = pipeline.start(point(0.0));
        for step in 1..STEPS {
            dabs.extend(pipeline.push(point(step as f32 / STEPS as f32)));
        }
        dabs.extend(pipeline.finish(point(1.0)));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Brush Preview Encoder"),
        });
        canvas.begin_stroke(StrokeStyle::of(&settings, false));
        canvas.render_brush(device, queue, &mut encoder, &dabs, &settings);
        canvas.commit_stroke(device, &mut encoder);
        queue.submit([encoder.finish()]);

        let pixels = canvas.read_layer_pixels(0, device, queue);
        canvas.history.clear(&mut canvas.tile_pool);
        canvas.layers[0].clear(&mut canvas.tile_pool);
        pixels
    }
}

/// Stripes of two colors through the middle, for what only moves the paint there is.
fn stripes(width: u32, height: u32) -> Vec<u8> {
    let stripe = (height / 2).max(1);
    let band = height / 5..height - height / 5;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend(match (band.contains(&y), x / stripe % 2) {
                (false, _) => [0; 4],
                (true, 0) => [214, 88, 74, 255],
                (true, _) => [74, 134, 200, 255],
            });
        }
    }
    pixels
}
