//! Brushes that move or soften what is already on the layer: smear and blur.
//!
//! Each dab reads what the one before it left, so they are drawn one by one: the pixels around
//! the dab are copied from the tiles into one patch, and the dab writes every tile it covers
//! from there. No seams show between tiles, and nothing is read back from the GPU.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use glam::{IVec2, Vec2};
use laminis_brush::{BrushEffect, DabInstance};
use laminis_color::PixelFormat;

use crate::tile::{
    SparseTileGrid, TILE_SIZE, TileCoord, TileTexture, blend_constant, texture_format,
    tiles_for_rect,
};

const UNIFORM_STRIDE: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RetouchUniforms {
    /// The patch's corner on the canvas, and the part of it in use.
    patch_origin: [f32; 2],
    patch_extent: [f32; 2],
    /// Where a smear gets its pixels from, seen from the dab.
    offset: [f32; 2],
    /// How far a blur looks, or 0 for a smear.
    blur_radius: f32,
    alpha_lock: f32,
}

/// One dab of a smear or a blur.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RetouchDab {
    pub dab: DabInstance,
    /// Where the dab before it was.
    pub from: Vec2,
}

/// The canvas pixels a dab reads: a corner and a size.
#[derive(Clone, Copy)]
struct Patch {
    origin: IVec2,
    size: IVec2,
    offset: Vec2,
    blur_radius: f32,
}

/// How far from its center a dab may paint.
pub(crate) fn dab_reach(dab: &DabInstance) -> f32 {
    dab.radius * dab.aspect_ratio.max(1.0).hypot(1.0) + 2.0
}

impl Patch {
    fn of(retouch: &RetouchDab, effect: BrushEffect, canvas: IVec2) -> Self {
        let at = Vec2::from(retouch.dab.position);
        let (offset, blur_radius) = match effect {
            BrushEffect::Blur => (Vec2::ZERO, (retouch.dab.radius * 0.5).clamp(1.0, 32.0)),
            _ => (retouch.from - at, 0.0),
        };
        let reach = Vec2::splat(dab_reach(&retouch.dab) + blur_radius);
        let lo = (at - reach).min(at + offset - reach).floor().as_ivec2();
        let hi = (at + reach).max(at + offset + reach).ceil().as_ivec2();
        let origin = lo.clamp(IVec2::ZERO, canvas);
        Self {
            origin,
            size: hi.clamp(IVec2::ZERO, canvas) - origin,
            offset,
            blur_radius,
        }
    }
}

/// What the tiles of a stroke are.
pub(crate) struct RetouchTiles<'a> {
    /// The stroke's own tiles, which hold what it covers as it is now.
    pub scratch: &'a SparseTileGrid,
    /// The layer, for what is around them.
    pub layer: &'a SparseTileGrid,
    /// The stroke's tiles in the order of the dynamic offsets of `tile_bg`.
    pub targets: &'a [(TileCoord, &'a TileTexture)],
}

pub(crate) struct RetouchPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
    patch: Option<TileTexture>,
}

impl RetouchPipeline {
    pub fn new(
        device: &wgpu::Device,
        pixel_format: PixelFormat,
        shader: &wgpu::ShaderModule,
        tile_layout: &wgpu::BindGroupLayout,
        instances: wgpu::VertexBufferLayout<'_>,
    ) -> Self {
        let format = texture_format(pixel_format);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Retouch Patch Layout"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<RetouchUniforms>() as u64),
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Retouch Pipeline Layout"),
            bind_group_layouts: &[Some(tile_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Retouch Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(instances)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_retouch"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[blend_constant(pixel_format)],
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Retouch Patch Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            pipeline,
            layout,
            sampler,
            format,
            patch: None,
        }
    }

    /// Draws `dabs` one after the other. `tile_bg` and `instances` are those of the same dabs
    /// and targets, as the dab pipeline draws them.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        tile_bg: &wgpu::BindGroup,
        instances: &wgpu::Buffer,
        tiles: &RetouchTiles<'_>,
        dabs: &[RetouchDab],
        effect: BrushEffect,
        alpha_lock: bool,
        canvas: (u32, u32),
    ) {
        let canvas_size = IVec2::new(canvas.0 as i32, canvas.1 as i32);
        let patches: Vec<Patch> = dabs
            .iter()
            .map(|dab| Patch::of(dab, effect, canvas_size))
            .collect();
        let needed = patches.iter().fold(IVec2::ONE, |max, p| max.max(p.size));
        let patch = self.ensure_patch(device, needed.as_uvec2());

        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Retouch Uniforms"),
            size: (patches.len() * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        for (i, patch) in patches.iter().enumerate() {
            let data = RetouchUniforms {
                patch_origin: patch.origin.as_vec2().into(),
                patch_extent: patch.size.as_vec2().into(),
                offset: patch.offset.into(),
                blur_radius: patch.blur_radius,
                alpha_lock: f32::from(u8::from(alpha_lock)),
            };
            let bytes = bytemuck::bytes_of(&data);
            let start = (i * UNIFORM_STRIDE) as u64;
            uniforms
                .slice(start..start + bytes.len() as u64)
                .get_mapped_range_mut()
                .expect("mapped_at_creation uniform buffer should be writable")
                .copy_from_slice(bytes);
        }
        uniforms.unmap();
        let patch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Retouch Patch"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<RetouchUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&patch.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        for (i, (retouch, area)) in dabs.iter().zip(&patches).enumerate() {
            if area.size.min_element() <= 0 {
                continue;
            }
            Self::fill_patch(encoder, &patch, area, tiles, canvas);

            let [x, y] = retouch.dab.position;
            let reach = dab_reach(&retouch.dab);
            let covered = tiles_for_rect(
                x - reach,
                y - reach,
                x + reach,
                y + reach,
                canvas.0,
                canvas.1,
            );
            for (n, (_, tile)) in tiles
                .targets
                .iter()
                .enumerate()
                .filter(|(_, (coord, _))| covered.contains(coord))
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Retouch Dab"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &tile.view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, tile_bg, &[(n * UNIFORM_STRIDE) as u32]);
                pass.set_bind_group(1, &patch_bg, &[(i * UNIFORM_STRIDE) as u32]);
                pass.set_vertex_buffer(0, instances.slice(..));
                pass.draw(0..6, i as u32..i as u32 + 1);
            }
        }
    }

    /// A patch at least this large; the one there was, if it is.
    fn ensure_patch(&mut self, device: &wgpu::Device, needed: glam::UVec2) -> TileTexture {
        let large_enough = |patch: &&TileTexture| {
            patch.texture.width() >= needed.x && patch.texture.height() >= needed.y
        };
        if self.patch.as_ref().filter(large_enough).is_none() {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Retouch Patch"),
                size: wgpu::Extent3d {
                    width: needed.x.next_power_of_two(),
                    height: needed.y.next_power_of_two(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.patch = Some(TileTexture { texture, view });
        }
        let patch = self.patch.as_ref().expect("the patch was just made");
        TileTexture {
            texture: patch.texture.clone(),
            view: patch.view.clone(),
        }
    }

    /// Copies the canvas under `area` into the patch.
    fn fill_patch(
        encoder: &mut wgpu::CommandEncoder,
        patch: &TileTexture,
        area: &Patch,
        tiles: &RetouchTiles<'_>,
        canvas: (u32, u32),
    ) {
        let (lo, hi) = (area.origin, area.origin + area.size);
        let coords = tiles_for_rect(
            lo.x as f32,
            lo.y as f32,
            hi.x as f32,
            hi.y as f32,
            canvas.0,
            canvas.1,
        );
        let sources: Vec<(TileCoord, Option<&TileTexture>)> = coords
            .into_iter()
            .map(|coord| {
                let tile = tiles.scratch.get(coord).or_else(|| tiles.layer.get(coord));
                (coord, tile.map(|tile| tile.as_ref()))
            })
            .collect();
        if sources.iter().any(|(_, tile)| tile.is_none()) {
            patch.clear(encoder);
        }
        for (coord, tile) in sources {
            let Some(tile) = tile else {
                continue;
            };
            let (x, y) = coord.pixel_origin();
            let corner = IVec2::new(x as i32, y as i32);
            let from = lo.max(corner);
            let size = hi.min(corner + IVec2::splat(TILE_SIZE as i32)) - from;
            if size.min_element() <= 0 {
                continue;
            }
            let at = |texture, origin: IVec2| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: origin.x as u32,
                    y: origin.y as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            };
            encoder.copy_texture_to_texture(
                at(&tile.texture, from - corner),
                at(&patch.texture, from - lo),
                wgpu::Extent3d {
                    width: size.x as u32,
                    height: size.y as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}
