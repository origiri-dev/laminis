//! Tile-based GPU layer blending, stroke commit (Normal + true Erase),
//! presentation in sRGB, and dual-contrast brush cursor rendering.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use laminis_color::{BLEND_WGSL, BlendMode, BlendSpace, COLOR_WGSL, PixelFormat, Precision};

use crate::guides::CanvasGuides;
use crate::layer::{LayerPart, Layer, effective_opacity, effective_visibility, find_clip_base_index};
use crate::scratch::{ScratchBuffer, StrokeBlendMode, StrokeStyle};
use crate::tile::{
    TILE_SIZE, TileCoord, TileSlot, TileTexture, blend_constant, texture_format,
};
use crate::transform::CanvasTransform;

const UNIFORM_STRIDE: usize = 256;

/// Canvas paper/backdrop display style.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanvasBackground {
    /// Clean opaque white illustration paper.
    White,
    /// Classic transparency checkerboard.
    Checkerboard,
    /// Custom sRGB solid color `[r, g, b, a]`.
    Solid([f32; 4]),
}

impl Default for CanvasBackground {
    fn default() -> Self {
        Self::White
    }
}

impl CanvasBackground {
    pub fn name(&self) -> &'static str {
        match self {
            Self::White => "White",
            Self::Checkerboard => "Checker",
            Self::Solid(_) => "Dark",
        }
    }

    /// Its two colors in sRGB; they differ only for a checkerboard.
    fn colors(self) -> [[f32; 3]; 2] {
        match self {
            Self::White => [[1.0; 3]; 2],
            Self::Checkerboard => [[0.95; 3], [0.82; 3]],
            Self::Solid([r, g, b, _]) => [[r, g, b]; 2],
        }
    }

    /// The working value of the background at pixel `(x, y)`.
    pub fn working_at(self, space: BlendSpace, x: u32, y: u32) -> [f32; 4] {
        let [r, g, b] = self.colors()[((x / 16 + y / 16) % 2) as usize];
        space.enter([r, g, b, 1.0])
    }
}

/// Screen-space GPU brush cursor overlay state.
#[derive(Clone, Copy, Debug, Default)]
pub struct CursorOverlay {
    pub screen_pos: Vec2,
    pub radius_px: f32,
    pub aspect_ratio: f32,
    pub rotation: f32,
    pub visible: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileBlendUniforms {
    opacity: f32,
    blend_mode: u32,
    scratch_mode: u32,
    flags: u32,
    solid_color: [f32; 4],
    scratch_opacity: f32,
    scratch_wet_edge: f32,
    hidden: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CommitUniforms {
    opacity: f32,
    wet_edge: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DisplayUniforms {
    canvas_size: [f32; 2],
    viewport_size: [f32; 2],
    view_proj: [f32; 16],
    bg_color: [f32; 4],
    bg_other: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileDrawUniforms {
    tile_origin: [f32; 2],
    tile_extent: [f32; 2],
    tile_uv_max: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CursorUniforms {
    screen_pos: [f32; 2],
    viewport_size: [f32; 2],
    radius_px: f32,
    aspect_ratio: f32,
    rotation: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AntsUniforms {
    canvas_size: [f32; 2],
    time: f32,
    _pad: f32,
    view_proj: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GuidesUniforms {
    canvas_size: [f32; 2],
    grid_spacing: f32,
    grid_subdiv: f32,
    view_proj: [f32; 16],
    flags: u32,
    sym_mode: u32,
    sym_radial_count: u32,
    persp_mode: u32,
    sym_center: [f32; 2],
    horizon_y_px: f32,
    persp_ray_count: f32,
    vp1_px: [f32; 2],
    vp2_px: [f32; 2],
    shape_start: [f32; 2],
    shape_end: [f32; 2],
    shape_kind: u32,
    shape_stroke_px: f32,
    _pad0: f32,
    _pad1: f32,
}

/// GPU pipelines for tile composition, stroke commit, screen presentation, and brush cursor.
pub struct CompositePipeline {
    sampler_linear: wgpu::Sampler,
    pixel_format: PixelFormat,
    sampler_nearest: wgpu::Sampler,
    /// Shared 1x1 transparent dummy texture for missing/empty tile slots.
    empty_tile_view: wgpu::TextureView,
    /// Reusable ping-pong scratch tile for multi-layer shader blending.
    ping_tile: TileTexture,
    /// Reusable single tile capturing the active clipping base layer's alpha.
    clip_base_tile: TileTexture,

    // 1. Shader-based tile blending
    tile_blend_pipeline: wgpu::RenderPipeline,
    tile_blend_bgl: wgpu::BindGroupLayout,
    blend_uniform_buf: wgpu::Buffer,
    blend_uniform_cap: usize,

    // 2. Scratch commit onto layer tile (Normal, Erase, Alpha Lock)
    commit_normal_pipeline: wgpu::RenderPipeline,
    commit_erase_pipeline: wgpu::RenderPipeline,
    commit_alpha_lock_pipeline: wgpu::RenderPipeline,
    commit_retouch_pipeline: wgpu::RenderPipeline,
    commit_bgl: wgpu::BindGroupLayout,

    // 3. Display presentation (background + visible tiles + cursor)
    bg_pipeline: wgpu::RenderPipeline,
    tile_display_pipeline: wgpu::RenderPipeline,
    display_tile_bgl: wgpu::BindGroupLayout,
    display_uniform_buf: wgpu::Buffer,
    display_global_bg: wgpu::BindGroup,
    tile_draw_uniform_buf: wgpu::Buffer,
    tile_draw_uniform_cap: usize,

    // 4. Dual-contrast brush cursor ring
    cursor_pipeline: wgpu::RenderPipeline,
    cursor_uniform_buf: wgpu::Buffer,
    cursor_bg: wgpu::BindGroup,

    // 5. Screen-space animated Marching Ants selection overlay
    ants_pipeline: wgpu::RenderPipeline,
    ants_bgl: wgpu::BindGroupLayout,
    ants_uniform_buf: wgpu::Buffer,

    // 6. Screen-pixel GPU guides (Grid, Symmetry, Perspective, Live Shape preview)
    guides_pipeline: wgpu::RenderPipeline,
    guides_uniform_buf: wgpu::Buffer,
    guides_bg: wgpu::BindGroup,
}

impl CompositePipeline {
    pub fn new(
        device: &wgpu::Device,
        pixel_format: PixelFormat,
        display_format: wgpu::TextureFormat,
    ) -> Self {
        let tile_format = texture_format(pixel_format);
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas Nearest Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let empty_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Empty Transparent Tile Dummy"),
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
        let empty_tile_view = empty_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let ping_tile = TileTexture::new(device, tile_format);
        let clip_base_tile = TileTexture::new(device, tile_format);

        // --- 1. Tile Blend Pipeline ---
        let blend_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Blend Shader"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    BLEND_WGSL,
                    include_str!("shaders/stroke.wgsl"),
                    include_str!("shaders/tile_blend.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });

        let tile_blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Blend BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<TileBlendUniforms>() as u64),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let blend_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Blend Pipeline Layout"),
            bind_group_layouts: &[Some(&tile_blend_bgl)],
            immediate_size: 0,
        });

        let tile_blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Blend Pipeline"),
            layout: Some(&blend_layout),
            vertex: wgpu::VertexState {
                module: &blend_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blend_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: tile_format,
                    blend: Some(wgpu::BlendState::REPLACE),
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

        let blend_uniform_cap = 512;
        let blend_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Blend Dynamic Uniforms"),
            size: (blend_uniform_cap * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 2. Scratch Commit Pipelines (Normal & True Erase) ---
        let commit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tile Commit Shader"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    include_str!("shaders/stroke.wgsl"),
                    include_str!("shaders/tile_commit.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });

        let commit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tile Commit BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CommitUniforms>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let commit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Commit Layout"),
            bind_group_layouts: &[Some(&commit_bgl)],
            immediate_size: 0,
        });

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

        let dst_out_erase = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        // Porter-Duff Source-Atop: restricts painted RGB to existing dst alpha and preserves dst alpha.
        let src_atop_alpha_lock = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::DstAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let make_commit_pipeline = |blend: wgpu::BlendState, label: &'static str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&commit_layout),
                vertex: wgpu::VertexState {
                    module: &commit_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &commit_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: tile_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let commit_normal_pipeline = make_commit_pipeline(premul_over, "Tile Commit Normal");
        let commit_erase_pipeline = make_commit_pipeline(dst_out_erase, "Tile Commit Erase (DstOut)");
        let commit_alpha_lock_pipeline =
            make_commit_pipeline(src_atop_alpha_lock, "Tile Commit Alpha Lock (SrcAtop)");
        // The stroke takes the layer's place, as far as its opacity (the blend constant) goes.
        let in_place = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        let commit_retouch_pipeline = make_commit_pipeline(
            wgpu::BlendState {
                color: in_place,
                alpha: in_place,
            },
            "Tile Commit Retouch",
        );

        // --- 3. Display Presentation Pipelines ---
        let disp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite Presentation Shader"),
            source: wgpu::ShaderSource::Wgsl(
                [COLOR_WGSL, include_str!("shaders/composite.wgsl")].concat().into(),
            ),
        });

        let display_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display Global BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<DisplayUniforms>() as u64),
                },
                count: None,
            }],
        });

        let display_tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display Tile BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<TileDrawUniforms>() as u64),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let present_constants = [
            blend_constant(pixel_format),
            ("dither", f64::from(u8::from(pixel_format.precision == Precision::F16))),
        ];
        let present_options = wgpu::PipelineCompilationOptions {
            constants: &present_constants,
            ..Default::default()
        };

        let bg_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canvas Background Layout"),
            bind_group_layouts: &[Some(&display_global_bgl)],
            immediate_size: 0,
        });

        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Canvas Background Pipeline"),
            layout: Some(&bg_layout),
            vertex: wgpu::VertexState {
                module: &disp_shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &disp_shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: present_options.clone(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let tile_disp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tile Display Layout"),
            bind_group_layouts: &[Some(&display_global_bgl), Some(&display_tile_bgl)],
            immediate_size: 0,
        });

        let tile_display_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tile Display Pipeline"),
            layout: Some(&tile_disp_layout),
            vertex: wgpu::VertexState {
                module: &disp_shader,
                entry_point: Some("vs_tile"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &disp_shader,
                entry_point: Some("fs_tile"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: present_options.clone(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let display_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Display Global Uniforms"),
            size: size_of::<DisplayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let display_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Display Global BG"),
            layout: &display_global_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: display_uniform_buf.as_entire_binding(),
            }],
        });

        let tile_draw_uniform_cap = 256;
        let tile_draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Draw Dynamic Uniforms"),
            size: (tile_draw_uniform_cap * UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 4. GPU Brush Cursor Ring Pipeline ---
        let cursor_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Brush Cursor Ring Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cursor.wgsl").into()),
        });

        let cursor_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cursor BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<CursorUniforms>() as u64),
                },
                count: None,
            }],
        });

        let cursor_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cursor Pipeline Layout"),
            bind_group_layouts: &[Some(&cursor_bgl)],
            immediate_size: 0,
        });

        let cursor_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Brush Cursor Ring Pipeline"),
            layout: Some(&cursor_layout),
            vertex: wgpu::VertexState {
                module: &cursor_shader,
                entry_point: Some("vs_cursor"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cursor_shader,
                entry_point: Some("fs_cursor"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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

        let cursor_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cursor Uniforms"),
            size: size_of::<CursorUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cursor_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cursor BG"),
            layout: &cursor_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cursor_uniform_buf.as_entire_binding(),
            }],
        });

        // --- 5. Selection Marching Ants Pipeline ---
        let ants_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Selection Marching Ants Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/selection_ants.wgsl").into()),
        });

        let ants_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Marching Ants BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<AntsUniforms>() as u64),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let ants_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Marching Ants Pipeline Layout"),
            bind_group_layouts: &[Some(&ants_bgl)],
            immediate_size: 0,
        });

        let ants_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Marching Ants Pipeline"),
            layout: Some(&ants_layout),
            vertex: wgpu::VertexState {
                module: &ants_shader,
                entry_point: Some("vs_ants"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &ants_shader,
                entry_point: Some("fs_ants"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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

        let ants_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Marching Ants Uniforms"),
            size: size_of::<AntsUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 6. Guides & Live Shape Preview Pipeline ---
        let guides_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Canvas Guides Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/guides.wgsl").into()),
        });

        let guides_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Canvas Guides BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<GuidesUniforms>() as u64),
                },
                count: None,
            }],
        });

        let guides_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canvas Guides Layout"),
            bind_group_layouts: &[Some(&guides_bgl)],
            immediate_size: 0,
        });

        let guides_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Canvas Guides Pipeline"),
            layout: Some(&guides_layout),
            vertex: wgpu::VertexState {
                module: &guides_shader,
                entry_point: Some("vs_guides"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &guides_shader,
                entry_point: Some("fs_guides"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: display_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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

        let guides_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Canvas Guides Uniforms"),
            size: size_of::<GuidesUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let guides_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Canvas Guides BG"),
            layout: &guides_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: guides_uniform_buf.as_entire_binding(),
            }],
        });

        Self {
            sampler_linear,
            pixel_format,
            sampler_nearest,
            empty_tile_view,
            ping_tile,
            clip_base_tile,
            tile_blend_pipeline,
            tile_blend_bgl,
            blend_uniform_buf,
            blend_uniform_cap,
            commit_normal_pipeline,
            commit_erase_pipeline,
            commit_alpha_lock_pipeline,
            commit_retouch_pipeline,
            commit_bgl,
            bg_pipeline,
            tile_display_pipeline,
            display_tile_bgl,
            display_uniform_buf,
            display_global_bg,
            tile_draw_uniform_buf,
            tile_draw_uniform_cap,
            cursor_pipeline,
            cursor_uniform_buf,
            cursor_bg,
            ants_pipeline,
            ants_bgl,
            ants_uniform_buf,
            guides_pipeline,
            guides_uniform_buf,
            guides_bg,
        }
    }

    /// Bakes one scratch tile into a writable layer tile as the stroke's style says; painting on
    /// an alpha-locked layer is Source-Atop.
    pub fn commit_scratch_tile(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scratch_tile: &TileTexture,
        layer_tile: &TileTexture,
        style: StrokeStyle,
        alpha_lock: bool,
    ) {
        if alpha_lock && style.mode == StrokeBlendMode::Erase {
            // Erasing on an alpha-locked layer cannot alter alpha (no-op).
            return;
        }

        let uniforms = CommitUniforms {
            opacity: style.opacity,
            wet_edge: style.wet_edge,
            _pad: [0.0; 2],
        };
        // Its own buffer: strokes of different opacity may share the encoder.
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tile Commit Uniforms"),
            size: size_of::<CommitUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        uniform_buf
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped_at_creation uniform buffer should be writable")
            .copy_from_slice(bytemuck::bytes_of(&uniforms));
        uniform_buf.unmap();

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tile Commit BG"),
            layout: &self.commit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scratch_tile.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });

        let pipeline = match (style.mode, alpha_lock) {
            (StrokeBlendMode::Normal, true) => &self.commit_alpha_lock_pipeline,
            (StrokeBlendMode::Normal, false) => &self.commit_normal_pipeline,
            (StrokeBlendMode::Erase, _) => &self.commit_erase_pipeline,
            (StrokeBlendMode::Retouch, _) => &self.commit_retouch_pipeline,
        };

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Commit Scratch Tile Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &layer_tile.view,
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
        let opacity = f64::from(style.opacity);
        rpass.set_blend_constant(wgpu::Color {
            r: opacity,
            g: opacity,
            b: opacity,
            a: opacity,
        });
        rpass.set_pipeline(pipeline);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..6, 0..1);
    }

    /// GPU-blends `src_tile` onto `dst_tile` (in-place via `self.ping_tile`) using the exact
    /// 14-mode blend shader (optionally clipped by `dst_tile` itself when
    /// `clip_to_dst` is true, as in Merge Down of a clipped layer).
    pub fn merge_tile_pair(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst_tile: &TileTexture,
        src_tile: &TileTexture,
        blend_mode: BlendMode,
        opacity: f32,
        clip_to_dst: bool,
    ) {
        let uniforms = TileBlendUniforms {
            opacity,
            blend_mode: blend_mode.index(),
            scratch_mode: 0,
            flags: if clip_to_dst { 1 } else { 0 },
            solid_color: [0.0; 4],
            scratch_opacity: 1.0,
            scratch_wet_edge: 0.0,
            hidden: 0.0,
            _pad: 0.0,
        };
        let mut staging = [0u8; UNIFORM_STRIDE];
        let bytes = bytemuck::bytes_of(&uniforms);
        staging[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(&self.blend_uniform_buf, 0, &staging);

        // Copy dst_tile into ping_tile first so we can read ping_tile and write dst_tile
        encoder.copy_texture_to_texture(
            dst_tile.texture.as_image_copy(),
            self.ping_tile.texture.as_image_copy(),
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );

        let clip_view = if clip_to_dst {
            &self.ping_tile.view
        } else {
            &self.empty_tile_view
        };

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Merge Tile Pair BG"),
            layout: &self.tile_blend_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.blend_uniform_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<TileBlendUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.ping_tile.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&src_tile.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.empty_tile_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(clip_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.empty_tile_view),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Merge Tile Pair Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_tile.view,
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
        rpass.set_pipeline(&self.tile_blend_pipeline);
        rpass.set_bind_group(0, &bg, &[0]);
        rpass.draw(0..6, 0..1);
    }

    /// Re-composites a batch of `(TileCoord, &TileTexture destination)` tiles across all visible layers
    /// (plus the active scratch buffer, folder visibility/opacity cascades, alpha lock preview,
    /// and `clip_to_below` clipping masks).
    pub fn composite_tiles_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &[(TileCoord, &TileTexture)],
        layers: &[Layer],
        active_layer_idx: usize,
        scratch: &ScratchBuffer,
    ) {
        if targets.is_empty() {
            return;
        }

        // Precompute per-layer effective visibility, opacity, clip base, and whether
        // any visible clipped layer above references this layer as its clip base.
        let n_layers = layers.len();
        let mut eff_vis = vec![false; n_layers];
        let mut eff_op = vec![0.0f32; n_layers];
        let mut clip_base = vec![None; n_layers];
        let mut is_clip_base_target = vec![false; n_layers];

        for li in 0..n_layers {
            if layers[li].is_folder() {
                continue;
            }
            let vis = effective_visibility(layers, li);
            let op = effective_opacity(layers, li);
            if !vis || op <= 0.001 {
                continue;
            }
            let base = find_clip_base_index(layers, li);
            if let Some(bi) = base {
                // Clipped layer is only visible if its base layer is also visible
                if !eff_vis[bi] {
                    continue;
                }
                is_clip_base_target[bi] = true;
            }
            eff_vis[li] = true;
            eff_op[li] = op;
            clip_base[li] = base;
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum StepTarget {
            Main,
            CaptureClipBase,
        }

        struct Step<'a> {
            tile_idx: usize,
            target: StepTarget,
            src_view: &'a wgpu::TextureView,
            scratch_view: &'a wgpu::TextureView,
            mask_view: &'a wgpu::TextureView,
            use_clip_mask: bool,
            uniforms: TileBlendUniforms,
        }

        let mut steps: Vec<Step<'_>> = Vec::new();
        let mut main_counts = vec![0usize; targets.len()];

        for (tile_idx, &(coord, _)) in targets.iter().enumerate() {
            let mut active_clip_base_has_pixels = vec![false; n_layers];

            for (li, layer) in layers.iter().enumerate() {
                if !eff_vis[li] {
                    continue;
                }
                let layer_slot = layer.tiles.get_slot(coord);
                let is_active = li == active_layer_idx;
                let scratch_tile = if is_active { scratch.tiles.get(coord) } else { None };

                let on_mask = scratch.part == LayerPart::Mask;
                let has_pixels = layer_slot.is_some() || (scratch_tile.is_some() && !on_mask);
                if is_clip_base_target[li] {
                    active_clip_base_has_pixels[li] = has_pixels;
                }
                if !has_pixels {
                    continue;
                }

                // If clipped to a base layer that has no pixels at this tile, skip entirely!
                let use_clip_mask = if let Some(bi) = clip_base[li] {
                    if !active_clip_base_has_pixels[bi] {
                        continue;
                    }
                    true
                } else {
                    false
                };

                let scratch_mode = match scratch_tile {
                    Some(_) => match (scratch.style.mode, layer.alpha_lock && !on_mask) {
                        (StrokeBlendMode::Normal, true) => 3u32,
                        (StrokeBlendMode::Normal, false) => 1u32,
                        (StrokeBlendMode::Erase, true) => 0u32,
                        (StrokeBlendMode::Erase, false) => 2u32,
                        (StrokeBlendMode::Retouch, _) => 4u32,
                    },
                    None => 0u32,
                };

                let (src_view, solid_flag, solid_color) = match layer_slot {
                    Some(TileSlot::Gpu(t)) => (&t.view, 0u32, [0.0; 4]),
                    Some(TileSlot::Solid(c)) => (&self.empty_tile_view, 2u32, *c),
                    _ => (&self.empty_tile_view, 0u32, [0.0; 4]),
                };
                let scratch_view = scratch_tile.map_or(&self.empty_tile_view, |t| &t.view);

                let (mask_view, mask_flags, hidden) = match layer.hiding().and_then(|m| m.get_slot(coord)) {
                    Some(TileSlot::Gpu(t)) => (&t.view, 4u32, 0.0),
                    Some(TileSlot::Solid(c)) => (&self.empty_tile_view, 0u32, c[3]),
                    _ => (&self.empty_tile_view, 0u32, 0.0),
                };
                let flags = solid_flag | mask_flags | if on_mask && scratch_tile.is_some() { 8 } else { 0 };

                // If clipped layers above depend on this base layer, capture its effective alpha into `clip_base_tile`
                if is_clip_base_target[li] {
                    steps.push(Step {
                        tile_idx,
                        target: StepTarget::CaptureClipBase,
                        src_view,
                        scratch_view,
                        mask_view,
                        use_clip_mask: false,
                        uniforms: TileBlendUniforms {
                            opacity: eff_op[li],
                            blend_mode: 0,
                            scratch_mode,
                            flags,
                            solid_color,
                            scratch_opacity: scratch.style.opacity,
                            scratch_wet_edge: scratch.style.wet_edge,
                            hidden,
                            _pad: 0.0,
                        },
                    });
                }

                steps.push(Step {
                    tile_idx,
                    target: StepTarget::Main,
                    src_view,
                    scratch_view,
                    mask_view,
                    use_clip_mask,
                    uniforms: TileBlendUniforms {
                        opacity: eff_op[li],
                        blend_mode: layer.blend_mode.index(),
                        scratch_mode,
                        flags: (if use_clip_mask { 1 } else { 0 }) | flags,
                        solid_color,
                        scratch_opacity: scratch.style.opacity,
                        scratch_wet_edge: scratch.style.wet_edge,
                        hidden,
                        _pad: 0.0,
                    },
                });
                main_counts[tile_idx] += 1;
            }
        }

        if steps.len() > self.blend_uniform_cap {
            self.blend_uniform_cap = (steps.len() * 2).max(self.blend_uniform_cap * 2);
            self.blend_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tile Blend Dynamic Uniforms (Expanded)"),
                size: (self.blend_uniform_cap * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !steps.is_empty() {
            let mut staging = vec![0u8; steps.len() * UNIFORM_STRIDE];
            for (i, step) in steps.iter().enumerate() {
                let bytes = bytemuck::bytes_of(&step.uniforms);
                let start = i * UNIFORM_STRIDE;
                staging[start..start + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.blend_uniform_buf, 0, &staging);
        }

        // Clear every destination tile first
        for (_, dst_tile) in targets {
            dst_tile.clear(encoder);
        }

        // Execute shader blend passes tile by tile using ping-pong between `dst_tile` and `self.ping_tile`
        let mut step_cursor = 0usize;
        for (tile_idx, (_, dst_tile)) in targets.iter().enumerate() {
            let start = step_cursor;
            while step_cursor < steps.len() && steps[step_cursor].tile_idx == tile_idx {
                step_cursor += 1;
            }
            let tile_steps = &steps[start..step_cursor];
            if tile_steps.is_empty() {
                continue;
            }

            let odd = (main_counts[tile_idx] % 2) == 1;
            let mut write_to_dst = odd;
            if odd {
                self.ping_tile.clear(encoder);
            }

            for (offset_in_tile, step) in tile_steps.iter().enumerate() {
                let global_step_idx = start + offset_in_tile;
                let dyn_offset = (global_step_idx * UNIFORM_STRIDE) as u32;

                let (read_view, write_view, clip_view) = match step.target {
                    StepTarget::CaptureClipBase => (
                        &self.empty_tile_view,
                        &self.clip_base_tile.view,
                        &self.empty_tile_view,
                    ),
                    StepTarget::Main => {
                        let (rv, wv) = if write_to_dst {
                            (&self.ping_tile.view, &dst_tile.view)
                        } else {
                            (&dst_tile.view, &self.ping_tile.view)
                        };
                        let cv = if step.use_clip_mask {
                            &self.clip_base_tile.view
                        } else {
                            &self.empty_tile_view
                        };
                        (rv, wv, cv)
                    }
                };

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Tile Blend BG"),
                    layout: &self.tile_blend_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.blend_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<TileBlendUniforms>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(read_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(step.src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(step.scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(clip_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(step.mask_view),
                        },
                    ],
                });

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Tile Blend Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: write_view,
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
                rpass.set_pipeline(&self.tile_blend_pipeline);
                rpass.set_bind_group(0, &bg, &[dyn_offset]);
                rpass.draw(0..6, 0..1);

                if step.target == StepTarget::Main {
                    write_to_dst = !write_to_dst;
                }
            }
        }
    }

    /// Presents the canvas background, visible composited tiles ,
    /// and optional GPU brush cursor ring onto `display_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_display(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        display_view: &wgpu::TextureView,
        visible_tiles: &[(TileCoord, &TileTexture)],
        transform: &CanvasTransform,
        background: CanvasBackground,
        cursor: Option<&CursorOverlay>,
        selection_ants: Option<(&wgpu::TextureView, f32)>,
        guides: Option<&CanvasGuides>,
    ) {
        let [bg_color, bg_other] = background.colors().map(|[r, g, b]| {
            self.pixel_format.blend_space.enter([r, g, b, 1.0])
        });

        let disp_u = DisplayUniforms {
            canvas_size: [transform.canvas_size.x, transform.canvas_size.y],
            viewport_size: [transform.viewport_size.x, transform.viewport_size.y],
            view_proj: transform.view_projection_matrix().to_cols_array(),
            bg_color,
            bg_other,
        };
        queue.write_buffer(&self.display_uniform_buf, 0, bytemuck::bytes_of(&disp_u));

        if visible_tiles.len() > self.tile_draw_uniform_cap {
            self.tile_draw_uniform_cap = (visible_tiles.len() * 2).max(self.tile_draw_uniform_cap * 2);
            self.tile_draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tile Draw Dynamic Uniforms (Expanded)"),
                size: (self.tile_draw_uniform_cap * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        let canvas_w = transform.canvas_size.x;
        let canvas_h = transform.canvas_size.y;
        if !visible_tiles.is_empty() {
            let mut staging = vec![0u8; visible_tiles.len() * UNIFORM_STRIDE];
            for (i, (coord, _)) in visible_tiles.iter().enumerate() {
                let (ox, oy) = coord.pixel_origin();
                let ox_f = ox as f32;
                let oy_f = oy as f32;
                let extent_x = (canvas_w - ox_f).clamp(0.0, TILE_SIZE as f32);
                let extent_y = (canvas_h - oy_f).clamp(0.0, TILE_SIZE as f32);
                let u = TileDrawUniforms {
                    tile_origin: [ox_f, oy_f],
                    tile_extent: [extent_x, extent_y],
                    tile_uv_max: [extent_x / TILE_SIZE as f32, extent_y / TILE_SIZE as f32],
                    _pad: [0.0; 2],
                };
                let bytes = bytemuck::bytes_of(&u);
                let start = i * UNIFORM_STRIDE;
                staging[start..start + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.tile_draw_uniform_buf, 0, &staging);
        }

        let active_cursor = cursor.filter(|c| c.visible && c.radius_px > 0.0);
        if let Some(c) = active_cursor {
            let cur_u = CursorUniforms {
                screen_pos: [c.screen_pos.x, c.screen_pos.y],
                viewport_size: [transform.viewport_size.x, transform.viewport_size.y],
                radius_px: c.radius_px,
                aspect_ratio: c.aspect_ratio,
                rotation: c.rotation,
                _pad: 0.0,
            };
            queue.write_buffer(&self.cursor_uniform_buf, 0, bytemuck::bytes_of(&cur_u));
        }

        // Pre-build bind groups for visible tiles before opening the single display render pass
        let sampler = if transform.zoom >= 4.0 {
            &self.sampler_nearest
        } else {
            &self.sampler_linear
        };
        let tile_bgs: Vec<wgpu::BindGroup> = visible_tiles
            .iter()
            .map(|(_, tile)| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Display Tile BG"),
                    layout: &self.display_tile_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.tile_draw_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<TileDrawUniforms>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&tile.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            })
            .collect();

        let ants_bg = selection_ants.map(|(mask_view, time)| {
            let ants_u = AntsUniforms {
                canvas_size: [transform.canvas_size.x, transform.canvas_size.y],
                time,
                _pad: 0.0,
                view_proj: transform.view_projection_matrix().to_cols_array(),
            };
            queue.write_buffer(&self.ants_uniform_buf, 0, bytemuck::bytes_of(&ants_u));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Marching Ants BG"),
                layout: &self.ants_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.ants_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                    },
                ],
            })
        });

        let active_guides = guides.filter(|g| g.any_visible());
        if let Some(g) = active_guides {
            let mut flags = 0u32;
            if g.grid.visible {
                flags |= 1;
            }
            if g.symmetry.is_active() {
                flags |= 2;
            }
            if g.perspective.is_active() {
                flags |= 4;
            }
            if g.shape_preview.active {
                flags |= 8;
                if g.shape_preview.filled {
                    flags |= 16;
                }
            }
            let sym_c = g.symmetry.center_px(canvas_w, canvas_h);
            let vp1 = g.perspective.vp1_px(canvas_w, canvas_h);
            let vp2 = g.perspective.vp2_px(canvas_w, canvas_h);
            let gu = GuidesUniforms {
                canvas_size: [canvas_w, canvas_h],
                grid_spacing: g.grid.spacing_px.clamp(8.0, 512.0),
                grid_subdiv: g.grid.subdivisions.clamp(1, 8) as f32,
                view_proj: transform.view_projection_matrix().to_cols_array(),
                flags,
                sym_mode: g.symmetry.gpu_id(),
                sym_radial_count: g.symmetry.radial_count.clamp(2, 16),
                persp_mode: g.perspective.gpu_id(),
                sym_center: [sym_c.x, sym_c.y],
                horizon_y_px: g.perspective.horizon_px(canvas_h),
                persp_ray_count: g.perspective.ray_count.clamp(4, 32) as f32,
                vp1_px: [vp1.x, vp1.y],
                vp2_px: [vp2.x, vp2.y],
                shape_start: [g.shape_preview.start.x, g.shape_preview.start.y],
                shape_end: [g.shape_preview.end.x, g.shape_preview.end.y],
                shape_kind: g.shape_preview.kind.gpu_id(),
                shape_stroke_px: g.shape_preview.stroke_width_px.max(1.0),
                _pad0: 0.0,
                _pad1: 0.0,
            };
            queue.write_buffer(&self.guides_uniform_buf, 0, bytemuck::bytes_of(&gu));
        }

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Canvas Display Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: display_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.14,
                        g: 0.14,
                        b: 0.16,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        // 1. Canvas paper/checkerboard background
        rpass.set_pipeline(&self.bg_pipeline);
        rpass.set_bind_group(0, &self.display_global_bg, &[]);
        rpass.draw(0..6, 0..1);

        // 2. Visible composited tiles
        if !tile_bgs.is_empty() {
            rpass.set_pipeline(&self.tile_display_pipeline);
            rpass.set_bind_group(0, &self.display_global_bg, &[]);
            for (i, bg) in tile_bgs.iter().enumerate() {
                let dyn_offset = (i * UNIFORM_STRIDE) as u32;
                rpass.set_bind_group(1, bg, &[dyn_offset]);
                rpass.draw(0..6, 0..1);
            }
        }

        // 3. Pixel Grid, Symmetry / Perspective Rulers & Live Shape Preview
        if active_guides.is_some() {
            rpass.set_pipeline(&self.guides_pipeline);
            rpass.set_bind_group(0, &self.guides_bg, &[]);
            rpass.draw(0..6, 0..1);
        }

        // 4. Animated screen-space Marching Ants selection overlay
        if let Some(ref bg) = ants_bg {
            rpass.set_pipeline(&self.ants_pipeline);
            rpass.set_bind_group(0, bg, &[]);
            rpass.draw(0..6, 0..1);
        }

        // 5. GPU dual-contrast brush cursor ring
        if active_cursor.is_some() {
            rpass.set_pipeline(&self.cursor_pipeline);
            rpass.set_bind_group(0, &self.cursor_bg, &[]);
            rpass.draw(0..6, 0..1);
        }
    }
}
