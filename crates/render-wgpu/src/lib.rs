//! Draws `laminis-render` items with wgpu: the same picture as
//! [`laminis_render::render`].
//!
//! A [`Renderer`] keeps the images and meshes it has drawn on the GPU for as
//! long as their `Arc`s live, so a frame only sends vertex positions.

mod gpu;
mod plan;

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use glam::{Affine2, Vec2};
use laminis_color::{BlendSpace, PixelFormat, Precision};
use laminis_render::{Image, Item, Mesh, Samples};

use gpu::{Gpu, Texture};
use plan::{Plan, Resolve, Source};

/// The texture format of pixels stored as `format` says. The GPU converts
/// 8-bit linear ones itself.
pub fn texture_format(format: PixelFormat) -> wgpu::TextureFormat {
    match (format.precision, format.blend_space) {
        (Precision::U8, BlendSpace::Srgb) => wgpu::TextureFormat::Rgba8Unorm,
        (Precision::U8, BlendSpace::Linear) => wgpu::TextureFormat::Rgba8UnormSrgb,
        (Precision::F16, _) => wgpu::TextureFormat::Rgba16Float,
    }
}

/// What [`Renderer::render_to_screen`] draws to.
pub const SCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Things on the GPU by the `Arc` they were made from. Holding a `Weak` keeps
/// the address from being used again.
struct Kept<S, G>(HashMap<usize, (Weak<S>, G)>);

impl<S, G: Clone> Kept<S, G> {
    fn new() -> Self {
        Self(HashMap::new())
    }

    fn get(&mut self, of: &Arc<S>, make: impl FnOnce(&S) -> G) -> G {
        let entry = self.0.entry(Arc::as_ptr(of) as usize);
        let (_, made) = entry.or_insert_with(|| (Arc::downgrade(of), make(of)));
        made.clone()
    }

    fn forget_dropped(&mut self) {
        self.0.retain(|_, (of, _)| of.strong_count() > 0);
    }
}

#[derive(Clone)]
struct MeshBuffers {
    uvs: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

/// Textures of the target's size to draw in, made as frames need them.
#[derive(Default)]
struct Layers {
    size: [u32; 2],
    sampled: Vec<wgpu::TextureView>,
    flat: Vec<Texture>,
}

/// Draws frames in one pixel format.
pub struct Renderer {
    gpu: Gpu,
    format: PixelFormat,
    images: Kept<Image, Texture>,
    meshes: Kept<Mesh, MeshBuffers>,
    layers: Layers,
    /// Stands in for textures a draw does not use.
    white: Texture,
    whole: Arc<Mesh>,
}

impl Renderer {
    /// `Samples::X8` needs a device with
    /// `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` on an adapter that
    /// supports it.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        samples: Samples,
    ) -> Self {
        let gpu = Gpu::new(device, queue, format, samples);
        let white = gpu.image(&Image::new(1, 1, &[255; 4], format.blend_space));
        Self {
            gpu,
            format,
            images: Kept::new(),
            meshes: Kept::new(),
            layers: Layers::default(),
            white,
            whole: Arc::new(Mesh {
                uvs: Vec::new(),
                indices: vec![0, 1, 2, 0, 2, 3],
            }),
        }
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// Records drawing `items` over `background`, a straight sRGB color, into
    /// `target`: a texture of `size` and of this renderer's
    /// [`texture_format`], whose contents are replaced.
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: [u32; 2],
        background: [f32; 4],
        items: &[Item<'_>],
    ) {
        self.record(encoder, target, size, background, items, false);
    }

    /// [`render`](Self::render) for the screen: `target` is a texture of
    /// [`SCREEN_FORMAT`] and gets premultiplied sRGB, which UI toolkits take,
    /// whatever this renderer's format is.
    pub fn render_to_screen(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: [u32; 2],
        background: [f32; 4],
        items: &[Item<'_>],
    ) {
        let converts = texture_format(self.format) != SCREEN_FORMAT;
        self.record(encoder, target, size, background, items, converts);
    }

    fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        [width, height]: [u32; 2],
        background: [f32; 4],
        items: &[Item<'_>],
        converts: bool,
    ) {
        self.images.forget_dropped();
        self.meshes.forget_dropped();
        if width == 0 || height == 0 {
            return;
        }
        let space = self.format.blend_space;
        let size = Vec2::new(width as f32, height as f32);
        let whole = Arc::clone(&self.whole);
        let plan = Plan::new(
            items,
            space.enter(background),
            space,
            size,
            &whole,
            converts,
        );
        self.fit_layers([width, height], &plan);

        let to_clip = Affine2::from_translation(Vec2::new(-1.0, 1.0))
            * Affine2::from_scale(Vec2::new(2.0, -2.0) / size);
        let instances: Vec<_> = plan.draws.iter().map(|d| d.instance(to_clip)).collect();
        let positions = self.gpu.vertices("laminis positions", &plan.positions);
        let instances = self.gpu.vertices("laminis draws", &instances);

        for pass in &plan.passes {
            let resolve = match pass.resolve {
                None => None,
                Some(Resolve::Target) => Some(target),
                Some(Resolve::Flat(n)) => Some(&self.layers.flat[n].view),
            };
            let attachment = wgpu::RenderPassColorAttachment {
                view: &self.layers.sampled[pass.layer],
                depth_slice: None,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: match pass.clear {
                        Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color {
                            r: r.into(),
                            g: g.into(),
                            b: b.into(),
                            a: a.into(),
                        }),
                        None => wgpu::LoadOp::Load,
                    },
                    store: if pass.last {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            };
            let mut recording = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("laminis render"),
                color_attachments: &[Some(attachment)],
                ..Default::default()
            });
            if pass.draws.is_empty() {
                continue;
            }
            recording.set_vertex_buffer(2, instances.slice(..));
            for n in pass.draws.clone() {
                let draw = &plan.draws[n];
                let gpu = &self.gpu;
                let mesh = self.meshes.get(draw.mesh, |mesh| MeshBuffers {
                    uvs: if mesh.uvs.is_empty() {
                        gpu.vertices("laminis uvs", &vec![Vec2::ZERO; draw.vertices.len()])
                    } else {
                        gpu.vertices("laminis uvs", &mesh.uvs)
                    },
                    indices: gpu.indices(&mesh.indices),
                    count: mesh.indices.len() as u32,
                });
                let source = match draw.source {
                    Source::Color => self.white.clone(),
                    Source::Image(image) => self.images.get(image, |image| gpu.image(image)),
                    Source::Layer(n) => self.layers.flat[n].clone(),
                };
                let flat = |n: Option<usize>| n.map_or(&self.white, |n| &self.layers.flat[n]);
                recording.set_pipeline(gpu.pipeline(draw.blend));
                recording.set_bind_group(0, &source.as_source, &[]);
                recording.set_bind_group(1, &flat(draw.mask).as_layer, &[]);
                recording.set_bind_group(2, &flat(draw.below).as_layer, &[]);
                let bytes = draw.vertices.clone();
                let stride = size_of::<Vec2>();
                let bytes = (bytes.start * stride) as u64..(bytes.end * stride) as u64;
                recording.set_vertex_buffer(0, positions.slice(bytes));
                recording.set_vertex_buffer(1, mesh.uvs.slice(..));
                recording.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                recording.draw_indexed(0..mesh.count, 0, n as u32..n as u32 + 1);
            }
        }
        if let Some(flat) = plan.result {
            self.gpu.show(encoder, &self.layers.flat[flat], target);
        }
    }

    fn fit_layers(&mut self, size: [u32; 2], plan: &Plan<'_>) {
        if self.layers.size != size {
            self.layers = Layers {
                size,
                ..Default::default()
            };
        }
        while self.layers.sampled.len() < plan.layers {
            self.layers.sampled.push(self.gpu.sampled_layer(size));
        }
        while self.layers.flat.len() < plan.flats {
            self.layers.flat.push(self.gpu.flat_layer(size));
        }
    }
}
