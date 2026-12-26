//! The canvas mixes colors as its document says, on the GPU and off it, in
//! every blend space and precision. Skipped without a GPU adapter.

use glam::Vec2;
use laminis_brush::DabInstance;
use laminis_canvas::{
    LayerPart,
    BlendMode, BlendSpace, Canvas, CanvasBackground, FillSettings, FilterKind, PixelFormat,
    Precision, StrokeStyle, TILE_SIZE, TileCoord, TileSlot, TransformParams,
};
use laminis_color::{composite, linear_to_srgb, over, srgb_to_linear};

const TILE: TileCoord = TileCoord { tx: 0, ty: 0 };
const PIXELS: usize = (TILE_SIZE * TILE_SIZE) as usize;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let options = wgpu::RequestAdapterOptions::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            eprintln!("no GPU adapter: skipped");
            return None;
        };
        let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
        let (device, queue) = pollster::block_on(device).unwrap();
        Some(Self { device, queue })
    }

    fn canvas(&self, format: PixelFormat) -> Canvas {
        let display = wgpu::TextureFormat::Rgba8Unorm;
        Canvas::new(&self.device, TILE_SIZE, TILE_SIZE, display, format)
    }

    fn submit(&self, record: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        record(&mut encoder);
        self.queue.submit([encoder.finish()]);
    }

    /// The stored bytes of a layer's first tile.
    fn stored(&self, canvas: &Canvas, layer: usize) -> Vec<u8> {
        let slot = canvas.layers[layer].tiles.get_slot(TILE).expect("a tile");
        canvas.read_slot_raw(&self.device, &self.queue, slot)
    }

    fn put(&self, canvas: &mut Canvas, layer: usize, pixels: &[[f32; 4]]) {
        let bytes = canvas.pixel_format().encode(pixels);
        canvas.write_tile_raw(&self.device, &self.queue, layer, LayerPart::Pixels, TILE, &bytes);
    }
}

/// Working values covering all sorts of colors and alphas, as stored.
fn colors(format: PixelFormat, seed: u32) -> Vec<[f32; 4]> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let pixels: Vec<[f32; 4]> = (0..PIXELS)
        .map(|n| {
            let alpha = if n % 4 == 0 { 255 } else { next() };
            format.blend_space.enter_u8([next(), next(), next(), alpha])
        })
        .collect();
    format.decode(&format.encode(&pixels))
}

type Nudge<'a> = (
    &'a dyn Fn([f32; 4]) -> [f32; 4],
    &'a dyn Fn([f32; 4]) -> [f32; 4],
);

/// The range the GPU's result may lie in. Its conversion from 8-bit sRGB may
/// be half a step off (as graphics APIs allow), which a division by a small
/// alpha magnifies: so the inputs are moved by that much both ways. Storing
/// the result may round by one more step.
fn possible(format: PixelFormat, mix: impl Fn(Nudge) -> [f32; 4]) -> ([f32; 4], [f32; 4]) {
    let converted = format == PixelFormat::new(BlendSpace::Linear, Precision::U8);
    let moved = |pixel: [f32; 4], by: f32| {
        let [r, g, b, a] = pixel;
        let [r, g, b] = [r, g, b].map(|c| srgb_to_linear(linear_to_srgb(c) + by * 0.5 / 255.0));
        [r, g, b, a]
    };
    let (mut low, mut high) = ([f32::MAX; 4], [f32::MIN; 4]);
    let steps: &[f32] = if converted { &[-1.0, 0.0, 1.0] } else { &[0.0] };
    for &s in steps {
        for &d in steps {
            let source = |p| if converted { moved(p, s) } else { p };
            let dest = |p| if converted { moved(p, d) } else { p };
            let out = mix((&source, &dest));
            for c in 0..4 {
                low[c] = low[c].min(out[c]);
                high[c] = high[c].max(out[c]);
            }
        }
    }
    let widen = |value: f32, channel: usize, by: f32| match format.precision {
        Precision::F16 => value + by * 3e-3,
        Precision::U8 if converted && channel < 3 => {
            srgb_to_linear(linear_to_srgb(value) + by * 1.01 / 255.0)
        }
        Precision::U8 => value.clamp(0.0, 1.0) + by * 1.01 / 255.0,
    };
    (
        std::array::from_fn(|c| widen(low[c], c, -1.0)),
        std::array::from_fn(|c| widen(high[c], c, 1.0)),
    )
}

#[test]
fn every_blend_mode_matches_the_cpu() {
    let Some(gpu) = Gpu::new() else { return };
    for format in PixelFormat::all() {
        let (below, above) = (colors(format, 1), colors(format, 2));
        for mode in BlendMode::ALL {
            for opacity in [1.0, 0.6] {
                let mut canvas = gpu.canvas(format);
                canvas.add_layer(&gpu.device, "above");
                gpu.put(&mut canvas, 0, &below);
                gpu.put(&mut canvas, 1, &above);
                canvas.layers[1].blend_mode = mode;
                canvas.layers[1].opacity = opacity;
                assert!(canvas.merge_down(&gpu.device, &gpu.queue, 1));
                let got = format.decode(&gpu.stored(&canvas, 0));
                for (at, got) in got.iter().enumerate() {
                    let (low, high) = possible(format, |nudge| {
                        let source = nudge.0(above[at]).map(|c| c * opacity);
                        composite(mode, source, nudge.1(below[at]))
                    });
                    let fits = (0..4).all(|c| got[c] >= low[c] && got[c] <= high[c]);
                    assert!(
                        fits,
                        "{mode:?} at {opacity}, {format:?}, pixel {at}: {got:?} not in {low:?}..{high:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn painted_colors_are_the_colors_picked() {
    let Some(gpu) = Gpu::new() else { return };
    let color = [18.0 / 255.0, 200.0 / 255.0, 3.0 / 255.0];
    for format in PixelFormat::all() {
        let mut canvas = gpu.canvas(format);
        let dab = |alpha: f32| {
            let [r, g, b] = color;
            DabInstance::new(
                [128.0, 128.0],
                40.0,
                1.0,
                [r, g, b, alpha],
                0.0,
                0.0,
                1.0,
                1.0,
                0.0,
            )
        };
        let paint = |canvas: &mut Canvas, alpha: f32| {
            canvas.begin_stroke(StrokeStyle::default());
            gpu.submit(|encoder| {
                canvas.render_dabs(&gpu.device, &gpu.queue, encoder, &[dab(alpha)]);
                canvas.commit_stroke(&gpu.device, encoder);
            });
            let at = Vec2::new(128.0, 128.0);
            canvas.sample_color_at(&gpu.device, &gpu.queue, at)
        };
        let [r, g, b] = color;
        let space = format.blend_space;

        // Half covering paint mixes with the white paper in the blend space.
        let half = paint(&mut canvas, 0.5);
        let want = space.leave(over(space.enter([r, g, b, 0.5]), [1.0; 4]));
        for (h, w) in half.iter().zip(want) {
            assert!(
                (h - w).abs() < 1.6 / 255.0,
                "{format:?}: {half:?} != {want:?}"
            );
        }
        // Covering paint is exactly the chosen color.
        let full = paint(&mut canvas, 1.0);
        assert_eq!(
            full.map(|c| (c * 255.0).round()),
            [18.0, 200.0, 3.0, 255.0],
            "{format:?}"
        );
    }
}

#[test]
fn the_screen_shows_what_is_exported() {
    let Some(gpu) = Gpu::new() else { return };
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: TILE_SIZE,
            height: TILE_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (PIXELS * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for format in PixelFormat::all() {
        for background in [
            CanvasBackground::White,
            CanvasBackground::Solid([0.16, 0.16, 0.18, 1.0]),
        ] {
            let mut canvas = gpu.canvas(format);
            canvas.background = background;
            gpu.put(&mut canvas, 0, &colors(format, 7));
            canvas.transform.viewport_size = Vec2::splat(TILE_SIZE as f32);
            canvas.transform.pan = Vec2::ZERO;
            canvas.transform.zoom = 1.0;
            gpu.submit(|encoder| canvas.composite(&gpu.device, &gpu.queue, encoder, &view));
            gpu.submit(|encoder| {
                encoder.copy_texture_to_buffer(
                    target.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(TILE_SIZE * 4),
                            rows_per_image: None,
                        },
                    },
                    target.size(),
                );
            });
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.unwrap());
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let shown = readback.slice(..).get_mapped_range().unwrap().to_vec();
            readback.unmap();
            let exported = canvas.export_preview_pixels(&gpu.device, &gpu.queue);
            for (at, (s, e)) in shown.iter().zip(&exported).enumerate() {
                assert!(
                    s.abs_diff(*e) <= 1,
                    "{format:?} {background:?} byte {at}: {s} != {e}"
                );
            }
        }
    }
}

#[test]
fn moving_pixels_keeps_them_exactly() {
    let Some(gpu) = Gpu::new() else { return };
    for format in PixelFormat::all() {
        let mut canvas = gpu.canvas(format);
        let mut pixels = colors(format, 3);
        for (n, pixel) in pixels.iter_mut().enumerate() {
            let (x, y) = (n as u32 % TILE_SIZE, n as u32 / TILE_SIZE);
            if !(20..120).contains(&x) || !(30..90).contains(&y) {
                *pixel = [0.0; 4];
            }
        }
        gpu.put(&mut canvas, 0, &pixels);
        let before = gpu.stored(&canvas, 0);
        assert!(canvas.begin_transform(&gpu.device, &gpu.queue));
        let moved = TransformParams {
            tx: 50.0,
            ty: 40.0,
            ..Default::default()
        };
        for params in [
            TransformParams {
                rotation: 0.4,
                ..moved
            },
            moved,
        ] {
            canvas.update_transform(&gpu.device, &gpu.queue, params);
        }
        canvas.commit_transform();
        let after = gpu.stored(&canvas, 0);
        let bpp = format.bytes_per_pixel();
        let pixel = |bytes: &[u8], x: u32, y: u32| {
            let at = (y * TILE_SIZE + x) as usize * bpp;
            bytes[at..at + bpp].to_vec()
        };
        for (x, y) in [(20, 30), (77, 51), (119, 89)] {
            assert_eq!(
                pixel(&after, x + 50, y + 40),
                pixel(&before, x, y),
                "{format:?}"
            );
        }
        assert_eq!(pixel(&after, 20, 30), vec![0; bpp]);
    }
}

#[test]
fn tiles_put_away_as_one_color_are_still_there() {
    let Some(gpu) = Gpu::new() else { return };
    for format in PixelFormat::all() {
        let rgba = [200, 100, 50, 255];
        let flat = vec![format.blend_space.enter_u8(rgba); PIXELS];
        let away = || {
            let mut canvas = gpu.canvas(format);
            gpu.put(&mut canvas, 0, &flat);
            canvas.offload_layer(0, &gpu.device, &gpu.queue);
            let slot = canvas.layers[0].tiles.get_slot(TILE);
            assert!(matches!(slot, Some(TileSlot::Solid(_))));
            canvas
        };
        let color = |canvas: &Canvas, layer: usize| -> [u8; 4] {
            let pixels = canvas.read_layer_pixels(layer, &gpu.device, &gpu.queue);
            pixels[..4].try_into().unwrap()
        };
        assert_eq!(color(&away(), 0), rgba, "read {format:?}");

        let mut canvas = away();
        assert!(canvas.begin_transform(&gpu.device, &gpu.queue));
        canvas.update_transform(&gpu.device, &gpu.queue, TransformParams::default());
        assert_eq!(color(&canvas, 0), rgba, "transformed {format:?}");

        let mut canvas = away();
        assert!(canvas.begin_filter(&gpu.device, &gpu.queue, FilterKind::Invert));
        assert_eq!(
            color(&canvas, 0),
            [55, 155, 205, 255],
            "inverted {format:?}"
        );

        let mut canvas = away();
        canvas.add_layer(&gpu.device, "above");
        canvas.reorder_layer(0, 1);
        assert!(canvas.merge_down(&gpu.device, &gpu.queue, 1));
        assert_eq!(color(&canvas, 0), rgba, "merged {format:?}");

        let mut canvas = away();
        let settings = FillSettings::default();
        let fill = [0.0, 0.0, 1.0, 1.0];
        let at = Vec2::new(3.0, 3.0);
        assert!(canvas.flood_fill(&gpu.device, &gpu.queue, at, fill, &settings));
        assert_eq!(color(&canvas, 0), [0, 0, 255, 255], "filled {format:?}");
    }
}
