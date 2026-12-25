//! The GPU draws the same picture as the CPU, in every pixel format, blend
//! mode and nesting. Skipped without a GPU adapter.

use std::sync::Arc;

use glam::{Affine2, Vec2};
use laminis_render::{
    BlendMode, BlendSpace, Clip, FillRule, Geometry, Image, Item, Mesh, Paint, Path, PixelFormat,
    Precision, Samples, Stroke, Style, Target, Tessellation,
};
use laminis_render_wgpu::{Renderer, texture_format};

const W: u32 = 192;
const H: u32 = 150;

type Render = fn(
    &mut Renderer,
    &mut wgpu::CommandEncoder,
    &wgpu::TextureView,
    [u32; 2],
    [f32; 4],
    &[Item<'_>],
);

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
        let wanted = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let device = adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: adapter.features() & wanted,
            ..Default::default()
        });
        let (device, queue) = pollster::block_on(device).unwrap();
        Some(Self { device, queue })
    }

    /// Working values, one frame per list, all recorded before any is drawn.
    fn draw(&self, renderer: &mut Renderer, frames: &[&[Item<'_>]]) -> Vec<Vec<[f32; 4]>> {
        self.draw_as(renderer.format(), Renderer::render, renderer, frames)
    }

    /// The same, with pixels in `format` made by `render`.
    fn draw_as(
        &self,
        format: PixelFormat,
        render: Render,
        renderer: &mut Renderer,
        frames: &[&[Item<'_>]],
    ) -> Vec<Vec<[f32; 4]>> {
        let row = (W * format.bytes_per_pixel() as u32).next_multiple_of(256);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut buffers = Vec::new();
        for items in frames {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: texture_format(format),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            render(renderer, &mut encoder, &view, [W, H], BACKGROUND, items);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(row * H),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let layout = wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            };
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout,
                },
                texture.size(),
            );
            buffers.push(buffer);
        }
        self.queue.submit([encoder.finish()]);
        for buffer in &buffers {
            let done = |r: Result<(), _>| r.unwrap();
            buffer.slice(..).map_async(wgpu::MapMode::Read, done);
        }
        let wait = wgpu::PollType::wait_indefinitely();
        self.device.poll(wait).unwrap();
        let used = W as usize * format.bytes_per_pixel();
        buffers
            .iter()
            .map(|buffer| {
                let bytes = buffer.slice(..).get_mapped_range().unwrap();
                let rows = bytes.chunks(row as usize).flat_map(|r| &r[..used]);
                format.decode(&rows.copied().collect::<Vec<_>>())
            })
            .collect()
    }
}

const BACKGROUND: [f32; 4] = [0.2, 0.3, 0.1, 0.4];

fn on_cpu(format: PixelFormat, samples: Samples, items: &[Item<'_>]) -> Vec<[f32; 4]> {
    let mut pixels = vec![0; (W * H) as usize * format.bytes_per_pixel()];
    let target = Target {
        pixels: &mut pixels,
        width: W,
        height: H,
        format,
    };
    laminis_render::render(items, BACKGROUND, samples, target);
    format.decode(&pixels)
}

/// Both pictures are the same, seen in sRGB. In 16 bits they agree to a step
/// of 255. In 8 bits the GPU rounds after every item, which modes that divide
/// or double magnify, so single pixels may be further apart.
fn assert_same(what: &str, format: PixelFormat, gpu: &[[f32; 4]], cpu: &[[f32; 4]]) {
    let (close, far, share) = match format.precision {
        Precision::F16 => (1.5, 4.0, 0.001),
        Precision::U8 => (3.0, 16.0, 0.06),
    };
    let seen = |p: &[f32; 4]| {
        let [r, g, b] = format.blend_space.to_srgb([p[0], p[1], p[2]]);
        [r, g, b, p[3]].map(|c| c * 255.0)
    };
    let apart: Vec<f32> = gpu
        .iter()
        .zip(cpu)
        .map(|(g, c)| {
            let (g, c) = (seen(g), seen(c));
            (0..4).fold(0.0, |m, n| f32::max(m, (g[n] - c[n]).abs()))
        })
        .collect();
    let worst = apart.iter().copied().fold(0.0, f32::max);
    let beyond = apart.iter().filter(|d| **d > close).count();
    assert!(
        worst <= far && beyond as f32 <= apart.len() as f32 * share,
        "{what} {format:?}: {beyond} pixels beyond rounding, the worst {worst}"
    );
}

struct Art {
    image: Arc<Image>,
    /// A bent grid under the image.
    sheet: Geometry,
    blob: Geometry,
    ring: Geometry,
    line: Geometry,
}

impl Art {
    fn new(space: BlendSpace) -> Self {
        let size = 128u32;
        let pixels: Vec<u8> = (0..size * size)
            .flat_map(|n| {
                let (x, y) = (n % size, n / size);
                let wave = |f: f32| ((x as f32 * f + y as f32 * 0.07).sin() * 100.0 + 128.0) as u8;
                [wave(0.05), (x * 2) as u8, wave(0.02), 255 - (y / 2) as u8]
            })
            .collect();
        let mut sheet = Geometry::default();
        let mut mesh = Mesh::default();
        for n in 0..36u32 {
            let uv = Vec2::new((n % 6) as f32, (n / 6) as f32) / 5.0;
            let bend = Vec2::new((uv.y * 5.0).sin(), (uv.x * 4.0).cos()) * 0.1;
            mesh.uvs.push(uv);
            sheet.positions.push(uv + bend);
            if n % 6 < 5 && n < 30 {
                mesh.indices.extend([n, n + 1, n + 7, n, n + 7, n + 6]);
            }
        }
        sheet.mesh = Arc::new(mesh);
        let cut = Tessellation::default();
        let mut path = Path::new();
        path.move_to(Vec2::new(20.0, 70.0))
            .cubic_to(
                Vec2::new(30.0, -20.0),
                Vec2::new(150.0, 10.0),
                Vec2::new(140.0, 80.0),
            )
            .cubic_to(
                Vec2::new(130.0, 170.0),
                Vec2::new(60.0, 90.0),
                Vec2::new(20.0, 70.0),
            )
            .close();
        let blob = path.fill(FillRule::NonZero, cut);
        let line = path.stroke(Stroke::round(5.0), cut);
        let mut path = Path::new();
        path.circle(Vec2::new(110.0, 80.0), 52.0);
        path.circle(Vec2::new(110.0, 80.0), 25.0);
        Self {
            image: Arc::new(Image::new(size, size, &pixels, space)),
            sheet,
            blob,
            ring: path.fill(FillRule::EvenOdd, cut),
            line,
        }
    }

    /// The image at some size: larger, smaller (mip levels), turned.
    fn sheet(&self, size: f32, angle: f32, at: [f32; 2]) -> Item<'_> {
        let placed = Affine2::from_scale_angle_translation(Vec2::splat(size), angle, at.into());
        self.sheet.item(Paint::Image(&self.image), placed)
    }

    fn scene(&self, blend: BlendMode) -> Vec<Item<'_>> {
        let still = Affine2::IDENTITY;
        let blue = Paint::Color([0.1, 0.4, 0.9, 0.8]);
        let clip = |invert| {
            Some(Arc::new(Clip {
                masks: vec![
                    self.ring.item(blue, still),
                    self.sheet(60.0, 0.4, [20.0, 20.0]),
                ],
                invert,
            }))
        };
        let (inside, outside) = (clip(false), clip(true));
        let style = |opacity, clip: &Option<_>| Style {
            opacity,
            blend,
            clip: Option::clone(clip),
        };
        vec![
            self.sheet(150.0, 0.2, [40.0, -10.0]),
            self.blob.item(Paint::Color([0.9, 0.7, 0.2, 1.0]), still),
            self.sheet(100.0, -0.3, [10.0, 40.0])
                .styled(style(0.8, &None)),
            self.ring.item(blue, still).styled(style(1.0, &None)),
            self.blob.item(blue, still).styled(style(0.7, &inside)),
            self.sheet(40.0, 0.0, [120.0, 90.0])
                .styled(style(1.0, &inside)),
            self.sheet(90.0, 0.7, [100.0, 20.0])
                .styled(style(0.9, &outside)),
            Item::Group {
                items: vec![
                    self.line.item(Paint::Color([0.8, 0.1, 0.3, 1.0]), still),
                    self.ring.item(blue, still).styled(style(0.9, &outside)),
                    Item::Group {
                        items: vec![self.sheet(50.0, 1.0, [90.0, 60.0])],
                        style: style(0.6, &None),
                    },
                ],
                style: style(0.75, &inside),
            },
            self.line
                .item(blue, Affine2::from_translation(Vec2::new(30.5, 9.25))),
        ]
    }
}

#[test]
fn every_format_and_blend_mode_matches_the_cpu() {
    let Some(gpu) = Gpu::new() else { return };
    for format in PixelFormat::all() {
        let samples = Samples::X4;
        let art = Art::new(format.blend_space);
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, format, samples);
        for blend in BlendMode::ALL {
            let scene = art.scene(blend);
            let drawn = &gpu.draw(&mut renderer, &[&scene])[0];
            let cpu = on_cpu(format, samples, &scene);
            assert_same(&format!("{blend:?}"), format, drawn, &cpu);
        }
    }
}

#[test]
fn eight_samples_match_the_cpu() {
    let Some(gpu) = Gpu::new() else { return };
    let needed = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    if !gpu.device.features().contains(needed) {
        eprintln!("no 8 samples per pixel here: skipped");
        return;
    }
    let format = PixelFormat::new(BlendSpace::Srgb, Precision::U8);
    let art = Art::new(format.blend_space);
    let scene = art.scene(BlendMode::Normal);
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, format, Samples::X8);
    let drawn = &gpu.draw(&mut renderer, &[&scene])[0];
    assert_same("x8", format, drawn, &on_cpu(format, Samples::X8, &scene));
}

#[test]
fn frames_recorded_together_do_not_disturb_each_other() {
    let Some(gpu) = Gpu::new() else { return };
    let format = PixelFormat::default();
    let art = Art::new(format.blend_space);
    let scenes = [BlendMode::Multiply, BlendMode::Add].map(|b| art.scene(b));
    let frames = [&scenes[0][..], &[], &scenes[1][..], &scenes[0][..]];
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, format, Samples::X4);
    let drawn = gpu.draw(&mut renderer, &frames);
    assert!(drawn[0] == drawn[3], "the same frame is the same picture");
    for (frame, drawn) in frames.iter().zip(&drawn) {
        assert_same(
            "together",
            format,
            drawn,
            &on_cpu(format, Samples::X4, frame),
        );
    }
}

#[test]
fn the_screen_gets_premultiplied_srgb() {
    let Some(gpu) = Gpu::new() else { return };
    let screen = PixelFormat::default();
    for format in PixelFormat::all() {
        let art = Art::new(format.blend_space);
        let scene = art.scene(BlendMode::Normal);
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, format, Samples::X4);
        let show = Renderer::render_to_screen;
        let shown = &gpu.draw_as(screen, show, &mut renderer, &[&scene, &[]])[0];
        let expected: Vec<_> = on_cpu(format, Samples::X4, &scene)
            .into_iter()
            .map(|working| screen.blend_space.enter(format.blend_space.leave(working)))
            .collect();
        assert_same("screen", screen, shown, &expected);
    }
}
