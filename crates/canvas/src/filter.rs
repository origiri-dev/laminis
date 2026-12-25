//! GPU tile-shader filters & color adjustments with
//! seamless `320 × 320` padded separable Gaussian Blur / Unsharp Mask and
//! zero-copy CoW non-destructive preview sessions.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use laminis_color::{COLOR_WGSL, PixelFormat};

use crate::tile::{TILE_SIZE, TileCoord, TilePool, TileSlot, TileTexture, blend_constant, texture_format};

const PAD: u32 = 32;
const PAD_SIZE: u32 = TILE_SIZE + PAD * 2; // 320x320

/// Available GPU filters and color adjustments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterKind {
    HueSaturation,
    BrightnessContrast,
    Levels,
    GaussianBlur,
    Sharpen,
    Invert,
    Grayscale,
}

impl FilterKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HueSaturation => "hsl",
            Self::BrightnessContrast => "brightness_contrast",
            Self::Levels => "levels",
            Self::GaussianBlur => "gaussian_blur",
            Self::Sharpen => "sharpen",
            Self::Invert => "invert",
            Self::Grayscale => "grayscale",
        }
    }

    pub fn from_str_id(s: &str) -> Option<Self> {
        match s {
            "hsl" => Some(Self::HueSaturation),
            "brightness_contrast" => Some(Self::BrightnessContrast),
            "levels" => Some(Self::Levels),
            "gaussian_blur" => Some(Self::GaussianBlur),
            "sharpen" => Some(Self::Sharpen),
            "invert" => Some(Self::Invert),
            "grayscale" => Some(Self::Grayscale),
            _ => None,
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::HueSaturation => "Hue / Saturation / Lightness",
            Self::BrightnessContrast => "Brightness / Contrast",
            Self::Levels => "Levels & Gamma",
            Self::GaussianBlur => "Gaussian Blur",
            Self::Sharpen => "Sharpen (Unsharp Mask)",
            Self::Invert => "Invert Colors",
            Self::Grayscale => "Convert to Grayscale",
        }
    }

    /// True if this filter uses neighborhood convolution (needs padded `320 × 320` tile halo).
    pub fn is_spatial(&self) -> bool {
        matches!(self, Self::GaussianBlur | Self::Sharpen)
    }
}

/// Unified filter parameter bag for live GPU preview.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterParams {
    pub kind: FilterKind,
    /// HSL: hue degrees `[-180..180]`, Brightness/Contrast: brightness `[-1..1]`,
    /// Levels: in_black `[0..0.95]`, Blur/Sharpen: radius `[0..24]`.
    pub p0: f32,
    /// HSL: saturation `[-1..1]`, Brightness/Contrast: contrast `[-1..1]`,
    /// Levels: in_white `[0.05..1.0]`, Sharpen: amount `[0..3.0]`.
    pub p1: f32,
    /// HSL: lightness `[-1..1]`, Levels: gamma `[0.2..4.0]`.
    pub p2: f32,
}

impl FilterParams {
    pub fn default_for(kind: FilterKind) -> Self {
        match kind {
            FilterKind::HueSaturation => Self {
                kind,
                p0: 0.0,
                p1: 0.0,
                p2: 0.0,
            },
            FilterKind::BrightnessContrast => Self {
                kind,
                p0: 0.0,
                p1: 0.0,
                p2: 0.0,
            },
            FilterKind::Levels => Self {
                kind,
                p0: 0.0,
                p1: 1.0,
                p2: 1.0,
            },
            FilterKind::GaussianBlur => Self {
                kind,
                p0: 4.0,
                p1: 0.0,
                p2: 0.0,
            },
            FilterKind::Sharpen => Self {
                kind,
                p0: 2.0,
                p1: 1.2,
                p2: 0.0,
            },
            FilterKind::Invert | FilterKind::Grayscale => Self {
                kind,
                p0: 0.0,
                p1: 0.0,
                p2: 0.0,
            },
        }
    }
}

/// Active non-destructive GPU filter preview session with zero-copy CoW tile snapshot.
pub struct FilterSession {
    pub layer_index: usize,
    pub layer_id: u32,
    pub params: FilterParams,
    /// Immutable pre-filter tile map used as the clean source for every live slider preview.
    pub source_tiles: HashMap<TileCoord, Arc<TileTexture>>,
    /// Full pre-filter CoW snapshot (including neighbor halo tiles) for O(1) cancel or undo push.
    pub original_snapshot: Vec<(TileCoord, Option<TileSlot>)>,
    /// Coordinates targeted by the filter pass.
    pub target_coords: Vec<TileCoord>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilterUniforms {
    mode: u32,
    sel_active: u32,
    _pad0: u32,
    _pad1: u32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    tile_origin: [f32; 2],
    canvas_size: [f32; 2],
}

/// GPU pipeline executing pointwise & padded-neighborhood 16-bit tile filters.
pub struct FilterPipeline {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    empty_view: wgpu::TextureView,
    pad_src_tex: wgpu::Texture,
    pad_src_view: wgpu::TextureView,
    _pad_tmp_tex: wgpu::Texture,
    pad_tmp_view: wgpu::TextureView,
}

impl FilterPipeline {
    pub fn new(device: &wgpu::Device, pixel_format: PixelFormat) -> Self {
        let tile_format = texture_format(pixel_format);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Filter Shader"),
            source: wgpu::ShaderSource::Wgsl(
                [COLOR_WGSL, include_str!("shaders/tile_filter.wgsl")].concat().into(),
            ),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Filter BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<FilterUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Filter Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Filter Pipeline"),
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
                    format: tile_format,
                    blend: Some(wgpu::BlendState::REPLACE),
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
            label: Some("Filter Nearest Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Filter Uniforms"),
            size: size_of::<FilterUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let empty_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Filter Dummy 1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: tile_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let empty_view = empty_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_pad = |label: &'static str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: PAD_SIZE,
                    height: PAD_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: tile_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (pad_src_tex, pad_src_view) = make_pad("Filter Padded Src (320x320)");
        let (_pad_tmp_tex, pad_tmp_view) = make_pad("Filter Padded Tmp (320x320)");

        Self {
            pipeline,
            bgl,
            sampler,
            uniform_buf,
            empty_view,
            pad_src_tex,
            pad_src_view,
            _pad_tmp_tex,
            pad_tmp_view,
        }
    }

    fn clear_view(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Filter Clear Pad"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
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
    }

    fn run_pass(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_view: &wgpu::TextureView,
        aux_view: &wgpu::TextureView,
        sel_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        uniforms: &FilterUniforms,
    ) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tile Filter BG"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(aux_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(sel_view),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tile Filter Pass Encoder"),
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tile Filter Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..6, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Assembles `self.pad_src_tex` (`320 × 320`) by copying `coord` into `(32, 32)` and up to
    /// 8 neighboring tiles' 32px border strips so Gaussian blur / sharpen has zero tile seams.
    fn populate_padded_src(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coord: TileCoord,
        source_tiles: &HashMap<TileCoord, Arc<TileTexture>>,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Populate Padded Filter Tile"),
        });
        Self::clear_view(&mut encoder, &self.pad_src_view);

        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ntx = coord.tx as i32 + dx;
                let nty = coord.ty as i32 + dy;
                if ntx < 0 || nty < 0 {
                    continue;
                }
                let ncoord = TileCoord::new(ntx as u32, nty as u32);
                let Some(ntile) = source_tiles.get(&ncoord) else {
                    continue;
                };

                let (src_x, dst_x, copy_w) = match dx {
                    -1 => (TILE_SIZE - PAD, 0, PAD),
                    0 => (0, PAD, TILE_SIZE),
                    _ => (0, PAD + TILE_SIZE, PAD),
                };
                let (src_y, dst_y, copy_h) = match dy {
                    -1 => (TILE_SIZE - PAD, 0, PAD),
                    0 => (0, PAD, TILE_SIZE),
                    _ => (0, PAD + TILE_SIZE, PAD),
                };

                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &ntile.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: src_x,
                            y: src_y,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.pad_src_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: dst_x,
                            y: dst_y,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: copy_w,
                        height: copy_h,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Executes `params` across `target_coords` reading from `source_tiles`, returning newly
    /// rendered filtered tiles acquired from `tile_pool`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_tiles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: FilterParams,
        target_coords: &[TileCoord],
        source_tiles: &HashMap<TileCoord, Arc<TileTexture>>,
        selection_view: Option<&wgpu::TextureView>,
        canvas_w: u32,
        canvas_h: u32,
        tile_pool: &mut TilePool,
    ) -> Vec<(TileCoord, Arc<TileTexture>)> {
        let sel_active = u32::from(selection_view.is_some());
        let sel_v = selection_view.unwrap_or(&self.empty_view);
        let mut results = Vec::with_capacity(target_coords.len());

        for &coord in target_coords {
            let (ox, oy) = coord.pixel_origin();
            let dst_tile = tile_pool.acquire_uninitialized(device);

            if params.kind.is_spatial() {
                self.populate_padded_src(device, queue, coord, source_tiles);

                // Pass 1: Horizontal Gaussian blur (320x320 -> pad_tmp 320x320)
                let h_u = FilterUniforms {
                    mode: 3,
                    sel_active: 0,
                    _pad0: 0,
                    _pad1: 0,
                    p0: params.p0,
                    p1: params.p1,
                    p2: params.p2,
                    p3: 0.0,
                    tile_origin: [ox as f32, oy as f32],
                    canvas_size: [canvas_w as f32, canvas_h as f32],
                };
                self.run_pass(
                    device,
                    queue,
                    &self.pad_src_view,
                    &self.empty_view,
                    &self.empty_view,
                    &self.pad_tmp_view,
                    &h_u,
                );

                // Pass 2: Vertical Gaussian (mode 4) or Unsharp Mask (mode 7) -> 256x256 dst_tile
                let v_mode = if params.kind == FilterKind::Sharpen { 7 } else { 4 };
                let v_u = FilterUniforms {
                    mode: v_mode,
                    sel_active,
                    _pad0: 0,
                    _pad1: 0,
                    p0: params.p0,
                    p1: params.p1,
                    p2: params.p2,
                    p3: 0.0,
                    tile_origin: [ox as f32, oy as f32],
                    canvas_size: [canvas_w as f32, canvas_h as f32],
                };
                self.run_pass(
                    device,
                    queue,
                    &self.pad_src_view,
                    &self.pad_tmp_view,
                    sel_v,
                    &dst_tile.view,
                    &v_u,
                );
            } else {
                let Some(src_tile) = source_tiles.get(&coord) else {
                    tile_pool.release(Arc::new(dst_tile));
                    continue;
                };
                let (mode, p0, p1, p2) = match params.kind {
                    FilterKind::HueSaturation => (0u32, params.p0 / 360.0, params.p1, params.p2),
                    FilterKind::BrightnessContrast => (1u32, params.p0, params.p1, 0.0),
                    FilterKind::Levels => (2u32, params.p0, params.p1, params.p2),
                    FilterKind::Invert => (5u32, 0.0, 0.0, 0.0),
                    FilterKind::Grayscale => (6u32, 0.0, 0.0, 0.0),
                    _ => (0u32, 0.0, 0.0, 0.0),
                };
                let u = FilterUniforms {
                    mode,
                    sel_active,
                    _pad0: 0,
                    _pad1: 0,
                    p0,
                    p1,
                    p2,
                    p3: 0.0,
                    tile_origin: [ox as f32, oy as f32],
                    canvas_size: [canvas_w as f32, canvas_h as f32],
                };
                self.run_pass(
                    device,
                    queue,
                    &src_tile.view,
                    &self.empty_view,
                    sel_v,
                    &dst_tile.view,
                    &u,
                );
            }

            results.push((coord, Arc::new(dst_tile)));
        }
        results
    }
}

/// Computes the set of target tile coordinates for a filter: for spatial filters (Gaussian Blur /
/// Sharpen), expands occupied tiles by a 1-tile neighbor halo clamped to the canvas grid.
pub fn expand_filter_coords(
    occupied: &[TileCoord],
    spatial: bool,
    canvas_w: u32,
    canvas_h: u32,
) -> Vec<TileCoord> {
    if !spatial {
        let mut out = occupied.to_vec();
        out.sort_unstable();
        return out;
    }
    let max_tx = canvas_w.div_ceil(TILE_SIZE).saturating_sub(1);
    let max_ty = canvas_h.div_ceil(TILE_SIZE).saturating_sub(1);
    let mut set = HashSet::new();
    for &c in occupied {
        let x0 = c.tx.saturating_sub(1);
        let y0 = c.ty.saturating_sub(1);
        let x1 = (c.tx + 1).min(max_tx);
        let y1 = (c.ty + 1).min(max_ty);
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                set.insert(TileCoord::new(tx, ty));
            }
        }
    }
    let mut out: Vec<TileCoord> = set.into_iter().collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_kind_roundtrip_and_halo_expansion() {
        for kind in [
            FilterKind::HueSaturation,
            FilterKind::BrightnessContrast,
            FilterKind::Levels,
            FilterKind::GaussianBlur,
            FilterKind::Sharpen,
            FilterKind::Invert,
            FilterKind::Grayscale,
        ] {
            assert_eq!(FilterKind::from_str_id(kind.as_str()), Some(kind));
            let def = FilterParams::default_for(kind);
            assert_eq!(def.kind, kind);
        }

        // Single corner tile (0, 0) on a 1024x1024 canvas expands to 2x2 = 4 tiles for blur
        let expanded = expand_filter_coords(&[TileCoord::new(0, 0)], true, 1024, 1024);
        assert_eq!(expanded.len(), 4);
        // Pointwise filter touches only the 1 occupied tile
        let exact = expand_filter_coords(&[TileCoord::new(0, 0)], false, 1024, 1024);
        assert_eq!(exact.len(), 1);
    }
}
