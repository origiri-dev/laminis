//! Draws the tiles a transform's pixels land on.

use bytemuck::{Pod, Zeroable};
use glam::{Affine2, Vec2};
use laminis_color::PixelFormat;

use crate::image::Level;
use crate::tile::{TileCoord, TileTexture, texture_format};

/// Uniform buffers are bound at multiples of this.
const STRIDE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Placed {
    back_x: [f32; 2],
    back_y: [f32; 2],
    back_to: [f32; 2],
    origin: [f32; 2],
    size: [i32; 2],
    has_base: u32,
    /// How many sizes an image is there in; 0 for lifted pixels, which are drawn as they are.
    levels: u32,
}

/// Pixels to place, on the GPU: those lifted from a layer, tightly cropped, or an image.
#[derive(Clone)]
pub(crate) struct Cutout {
    view: wgpu::TextureView,
    size: [u32; 2],
    levels: u32,
}

impl Cutout {
    /// `bytes` are stored pixels, row by row.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        size: [u32; 2],
        bytes: &[u8],
    ) -> Self {
        Self {
            levels: 0,
            ..Self::upload(device, queue, format, &[(size, bytes)])
        }
    }

    /// An image in ever smaller sizes, the largest first.
    pub fn with_levels(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        levels: &[Level],
    ) -> Self {
        let levels: Vec<_> = levels.iter().map(|level| (level.size, &level.bytes[..])).collect();
        Self::upload(device, queue, format, &levels)
    }

    /// The size of the largest.
    pub fn size(&self) -> Vec2 {
        Vec2::from(self.size.map(|side| side as f32))
    }

    fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        levels: &[([u32; 2], &[u8])],
    ) -> Self {
        let extent = |[width, height]: [u32; 2]| wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let size = levels[0].0;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Transform Cutout"),
            size: extent(size),
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: texture_format(format),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip_level, &(size, bytes)) in levels.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: mip_level as u32,
                    ..texture.as_image_copy()
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size[0] * format.bytes_per_pixel() as u32),
                    rows_per_image: Some(size[1]),
                },
                extent(size),
            );
        }
        Self {
            view: texture.create_view(&Default::default()),
            size,
            levels: levels.len() as u32,
        }
    }
}

/// A tile to draw.
pub(crate) struct Landing<'a> {
    pub coord: TileCoord,
    /// What is there without the lifted pixels.
    pub base: Option<&'a TileTexture>,
    pub onto: &'a TileTexture,
}

pub(crate) struct TransformPipeline {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
}

impl TransformPipeline {
    pub fn new(device: &wgpu::Device, format: PixelFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Transform Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tile_transform.wgsl").into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Transform BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<Placed>() as u64),
                    },
                    count: None,
                },
                texture(1),
                texture(2),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Transform Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Transform Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format(format),
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, bgl }
    }

    /// Draws `tiles` with the cutout where `back` takes canvas pixels to its own.
    pub fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cutout: &Cutout,
        back: Affine2,
        tiles: &[Landing],
    ) {
        if tiles.is_empty() {
            return;
        }
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Transform Uniforms"),
            size: STRIDE * tiles.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        {
            let mut bytes = vec![0u8; STRIDE as usize * tiles.len()];
            for (place, tile) in bytes.chunks_exact_mut(STRIDE as usize).zip(tiles) {
                let (x, y) = tile.coord.pixel_origin();
                let placed = Placed {
                    back_x: back.matrix2.x_axis.to_array(),
                    back_y: back.matrix2.y_axis.to_array(),
                    back_to: back.translation.to_array(),
                    origin: Vec2::new(x as f32, y as f32).to_array(),
                    size: cutout.size.map(|side| side as i32),
                    has_base: u32::from(tile.base.is_some()),
                    levels: cutout.levels,
                };
                place[..size_of::<Placed>()].copy_from_slice(bytemuck::bytes_of(&placed));
            }
            let mut mapped = uniforms
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped at creation");
            mapped.copy_from_slice(&bytes);
        }
        uniforms.unmap();

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tile Transform Encoder"),
        });
        for (i, tile) in tiles.iter().enumerate() {
            // Without a base any texture will do: it is not read.
            let base = tile.base.map_or(&cutout.view, |base| &base.view);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Tile Transform BG"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uniforms,
                            offset: STRIDE * i as u64,
                            size: wgpu::BufferSize::new(size_of::<Placed>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&cutout.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(base),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tile Transform Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tile.onto.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    }
}
