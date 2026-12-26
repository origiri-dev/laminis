//! GPU pipeline for rendering brush dabs into sparse `256 × 256` tiles,
//! supporting custom grayscale brush tip images and world-locked seamless paper grain textures.

use std::collections::HashMap;
use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use laminis_brush::{BrushEffect, DabInstance, GRAIN_TEX_SIZE, GrayscaleTexture, TIP_TEX_SIZE};

use laminis_color::{COLOR_WGSL, PixelFormat};

use crate::retouch::{RetouchDab, RetouchPipeline, RetouchTiles};
use crate::tile::{TILE_SIZE, TileCoord, TileTexture, blend_constant, texture_format};

/// Uniform block stride satisfying WebGPU/wgpu `min_uniform_buffer_offset_alignment` (256 bytes).
const UNIFORM_STRIDE: usize = 256;

/// How often a tip is there at half the size of the one before: down to 4 pixels.
const TIP_MIPS: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileDabUniforms {
    tile_origin: [f32; 2],
    tile_size: [f32; 2],
    canvas_size: [f32; 2],
    sel_active: f32,
    _pad: f32,
}

/// GPU instanced dab renderer targeting `256 × 256` premultiplied tiles.
pub struct DabPipeline {
    pipeline: wgpu::RenderPipeline,
    retouch: RetouchPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    tip_sampler: wgpu::Sampler,
    grain_sampler: wgpu::Sampler,
    sel_sampler: wgpu::Sampler,
    _tip_array_tex: wgpu::Texture,
    tip_array_view: wgpu::TextureView,
    _grain_array_tex: wgpu::Texture,
    grain_array_view: wgpu::TextureView,
    _sel_tex: wgpu::Texture,
    sel_view: wgpu::TextureView,
    sel_tex_dims: (u32, u32),
    sel_active: bool,
    tip_indices: HashMap<String, u32>,
    grain_indices: HashMap<String, u32>,
}

impl DabPipeline {
    pub fn new(device: &wgpu::Device, pixel_format: PixelFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Dab Shader"),
            source: wgpu::ShaderSource::Wgsl(
                [COLOR_WGSL, include_str!("shaders/dab.wgsl")].concat().into(),
            ),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Dab Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<TileDabUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let tip_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Brush Tip Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let grain_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Paper Grain Repeat Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let sel_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Selection Mask Nearest Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let (tip_array_tex, tip_array_view) = Self::create_r8_array(device, TIP_TEX_SIZE, 1, 1, "Brush Tip Array");
        let (grain_array_tex, grain_array_view) = Self::create_r8_array(device, GRAIN_TEX_SIZE, 1, 1, "Paper Grain Array");
        let (sel_tex, sel_view) = Self::create_r8_2d(device, 1, 1, "Selection Mask 2D");

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Dab Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<DabInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x2, // position
                1 => Float32,   // radius
                2 => Float32,   // hardness
                3 => Float32x4, // color
                4 => Float32,   // rotation
                5 => Float32,   // tip mode
                6 => Float32,   // aspect ratio
                7 => Float32,   // grain scale
                8 => Float32,   // grain depth
                9 => Float32,   // tip texture
                10 => Float32,  // grain texture
            ],
        };
        let retouch = RetouchPipeline::new(
            device,
            pixel_format,
            &shader,
            &bind_group_layout,
            instance_layout.clone(),
        );

        let premul_over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Dab Render Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(instance_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format(pixel_format),
                    blend: Some(premul_over),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[blend_constant(pixel_format)],
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            retouch,
            bind_group_layout,
            tip_sampler,
            grain_sampler,
            sel_sampler,
            _tip_array_tex: tip_array_tex,
            tip_array_view,
            _grain_array_tex: grain_array_tex,
            grain_array_view,
            _sel_tex: sel_tex,
            sel_view,
            sel_tex_dims: (1, 1),
            sel_active: false,
            tip_indices: HashMap::new(),
            grain_indices: HashMap::new(),
        }
    }

    fn create_r8_2d(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        label: &'static str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    /// Uploads the 1-channel selection mask (`Some((w, h, data))`) or clears GPU selection masking (`None`).
    pub fn set_selection_mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mask: Option<(u32, u32, &[u8])>,
    ) {
        match mask {
            Some((w, h, data)) if w > 0 && h > 0 && data.len() == (w * h) as usize => {
                if self.sel_tex_dims != (w, h) {
                    let (tex, view) = Self::create_r8_2d(device, w, h, "Selection Mask 2D");
                    self._sel_tex = tex;
                    self.sel_view = view;
                    self.sel_tex_dims = (w, h);
                }
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let padded_row = w.div_ceil(align) * align;
                if padded_row == w {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self._sel_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                } else {
                    let mut padded = vec![0u8; (padded_row * h) as usize];
                    for y in 0..h {
                        let s = (y * w) as usize;
                        let d = (y * padded_row) as usize;
                        padded[d..d + w as usize].copy_from_slice(&data[s..s + w as usize]);
                    }
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self._sel_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &padded,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_row),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                self.sel_active = true;
            }
            _ => {
                self.sel_active = false;
            }
        }
    }

    /// Returns the GPU `R8Unorm` selection mask texture view when a selection is active
    /// (shared with `CompositePipeline` for rendering Marching Ants with zero duplicate upload).
    pub fn active_selection_view(&self) -> Option<&wgpu::TextureView> {
        if self.sel_active {
            Some(&self.sel_view)
        } else {
            None
        }
    }

    fn create_r8_array(
        device: &wgpu::Device,
        size: u32,
        layers: u32,
        mips: u32,
        label: &'static str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let count = layers.max(1);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: count,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(count),
            ..Default::default()
        });
        (tex, view)
    }

    fn upload_r8_layer(
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        layer_idx: u32,
        mip: u32,
        size: u32,
        data: &[u8],
    ) {
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = size.div_ceil(align) * align;
        let mut padded = vec![0u8; (padded_row * size) as usize];
        for y in 0..size {
            let src_start = (y * size) as usize;
            let dst_start = (y * padded_row) as usize;
            padded[dst_start..dst_start + size as usize]
                .copy_from_slice(&data[src_start..src_start + size as usize]);
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer_idx,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Uploads sets of grayscale brush tip textures and tileable paper grain textures
    /// into GPU `Texture2DArray`s and updates their lookup tables.
    pub fn load_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tips: &[GrayscaleTexture],
        grains: &[GrayscaleTexture],
    ) {
        let (tip_tex, tip_view) =
            Self::create_r8_array(device, TIP_TEX_SIZE, tips.len() as u32, TIP_MIPS, "Brush Tip Array");
        self.tip_indices.clear();
        for (i, t) in tips.iter().enumerate() {
            // Small tips are drawn from smaller pictures, so that their hairs do not flicker
            let mut level = t.resized(TIP_TEX_SIZE, TIP_TEX_SIZE);
            for mip in 0..TIP_MIPS {
                Self::upload_r8_layer(queue, &tip_tex, i as u32, mip, level.width, &level.alpha);
                level = level.halved();
            }
            self.tip_indices.insert(t.id.clone(), i as u32);
        }
        self._tip_array_tex = tip_tex;
        self.tip_array_view = tip_view;

        let (grain_tex, grain_view) = Self::create_r8_array(
            device,
            GRAIN_TEX_SIZE,
            grains.len() as u32,
            1,
            "Paper Grain Array",
        );
        self.grain_indices.clear();
        for (i, g) in grains.iter().enumerate() {
            let resized = g.resized(GRAIN_TEX_SIZE, GRAIN_TEX_SIZE);
            Self::upload_r8_layer(queue, &grain_tex, i as u32, 0, GRAIN_TEX_SIZE, &resized.alpha);
            self.grain_indices.insert(g.id.clone(), i as u32);
        }
        self._grain_array_tex = grain_tex;
        self.grain_array_view = grain_view;
    }

    /// Resolves a registered brush tip texture ID to its GPU array layer index.
    pub fn tip_index(&self, id: &str) -> Option<u32> {
        self.tip_indices.get(id).copied()
    }

    /// Resolves a registered paper grain texture ID to its GPU array layer index.
    pub fn grain_index(&self, id: &str) -> Option<u32> {
        self.grain_indices.get(id).copied()
    }

    #[allow(clippy::too_many_arguments)]
    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        tip_view: &wgpu::TextureView,
        tip_sampler: &wgpu::Sampler,
        grain_view: &wgpu::TextureView,
        grain_sampler: &wgpu::Sampler,
        sel_view: &wgpu::TextureView,
        sel_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tile Dab Bind Group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<TileDabUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(tip_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(tip_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(grain_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(grain_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(sel_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(sel_sampler),
                },
            ],
        })
    }

    /// The dabs as instances, and the bind group that places them on each of the targets, by
    /// dynamic offset. New buffers every time, so batches in the same `CommandEncoder` never
    /// overwrite each other.
    fn prepare(
        &self,
        device: &wgpu::Device,
        targets: &[(TileCoord, &TileTexture)],
        dabs: &[DabInstance],
        canvas_w: u32,
        canvas_h: u32,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let instance_bytes = bytemuck::cast_slice(dabs);
        let instance_size = (instance_bytes.len() as u64)
            .div_ceil(wgpu::COPY_BUFFER_ALIGNMENT)
            * wgpu::COPY_BUFFER_ALIGNMENT;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Dab Instance Buffer"),
            size: instance_size.max(wgpu::COPY_BUFFER_ALIGNMENT),
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: true,
        });
        instance_buffer
            .slice(..instance_bytes.len() as u64)
            .get_mapped_range_mut()
            .expect("mapped_at_creation instance buffer should be writable")
            .copy_from_slice(instance_bytes);
        instance_buffer.unmap();

        let uniform_size = (targets.len() * UNIFORM_STRIDE) as u64;
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Dab Dynamic Uniform Buffer"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        for (i, (coord, _)) in targets.iter().enumerate() {
            let (ox, oy) = coord.pixel_origin();
            let u = TileDabUniforms {
                tile_origin: [ox as f32, oy as f32],
                tile_size: [TILE_SIZE as f32, TILE_SIZE as f32],
                canvas_size: [canvas_w as f32, canvas_h as f32],
                sel_active: if self.sel_active { 1.0 } else { 0.0 },
                _pad: 0.0,
            };
            let bytes = bytemuck::bytes_of(&u);
            let start = (i * UNIFORM_STRIDE) as u64;
            uniform_buffer
                .slice(start..start + bytes.len() as u64)
                .get_mapped_range_mut()
                .expect("mapped_at_creation uniform buffer should be writable")
                .copy_from_slice(bytes);
        }
        uniform_buffer.unmap();

        let bind_group = Self::create_bind_group(
            device,
            &self.bind_group_layout,
            &uniform_buffer,
            &self.tip_array_view,
            &self.tip_sampler,
            &self.grain_array_view,
            &self.grain_sampler,
            &self.sel_view,
            &self.sel_sampler,
        );
        (instance_buffer, bind_group)
    }

    /// Smears or blurs the targets with `dabs`, each after the one before it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retouch_tiles(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        tiles: &RetouchTiles<'_>,
        dabs: &[RetouchDab],
        effect: BrushEffect,
        alpha_lock: bool,
        canvas: (u32, u32),
    ) {
        if dabs.is_empty() || tiles.targets.is_empty() {
            return;
        }
        let stamps: Vec<DabInstance> = dabs.iter().map(|retouch| retouch.dab).collect();
        let (instances, bind_group) =
            self.prepare(device, tiles.targets, &stamps, canvas.0, canvas.1);
        self.retouch.draw(
            device, encoder, &bind_group, &instances, tiles, dabs, effect, alpha_lock, canvas,
        );
    }

    /// Renders `dabs` into each target `(TileCoord, &TileTexture)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_to_tiles(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &[(TileCoord, &TileTexture)],
        dabs: &[DabInstance],
        canvas_w: u32,
        canvas_h: u32,
    ) {
        if dabs.is_empty() || targets.is_empty() {
            return;
        }
        let (instance_buffer, bind_group) =
            self.prepare(device, targets, dabs, canvas_w, canvas_h);

        for (i, (_, tile)) in targets.iter().enumerate() {
            let dynamic_offset = (i * UNIFORM_STRIDE) as u32;
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tile Dab Render Pass"),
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
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, &bind_group, &[dynamic_offset]);
            rpass.set_vertex_buffer(0, instance_buffer.slice(..));
            rpass.draw(0..6, 0..dabs.len() as u32);
        }
    }
}
