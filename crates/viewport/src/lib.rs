use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use laminis_core::{Texture, Vertex};
use laminis_scene::{Camera, Scene};

const SHADER_SRC: &str = include_str!("shader.wgsl");
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.05,
    b: 0.08,
    a: 1.0,
};
const CHECKER_SIZE: u32 = 8; // 8x8 placeholder texture, RGBA8

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuVertex {
    position: [f32; 3],
    color: [f32; 3],
    uv: [f32; 2],
}

impl From<&Vertex> for GpuVertex {
    fn from(v: &Vertex) -> Self {
        Self {
            position: v.position,
            color: v.color,
            uv: v.uv,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DrawUniforms {
    mvp: [[f32; 4]; 4],
    tint: [f32; 4],
}

struct DrawItem {
    first_vertex: u32,
    vertex_count: u32,
    uniform_offset: u32,
    tex_key: Option<usize>,
    always_on_top: bool,
}

struct DepthTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl DepthTarget {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("laminis_viewport_depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            _texture: texture,
            view,
            width,
            height,
        }
    }
}

struct GpuTexture {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

/// Renders every renderable node of a `laminis_scene::Scene` into a
/// `wgpu::Texture` (such as one managed by `origiri_viewport::ViewportBridge`)
/// using pure `wgpu` with a persistent depth attachment and an always-on-top
/// overlay pass for gizmos.
pub struct Viewport {
    depth: Option<DepthTarget>,
    default_texture: GpuTexture,
    /// Keyed by `Arc::as_ptr(&texture) as usize` -- same-`Arc` identity.
    material_textures: HashMap<usize, GpuTexture>,
    sampler: wgpu::Sampler,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_capacity: usize,
    uniform_buffer: Option<wgpu::Buffer>,
    uniform_capacity: usize,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    uniform_bind_group: Option<wgpu::BindGroup>,
    uniform_stride: u32,
}

impl Viewport {
    /// Creates a new 3D scene viewport renderer on `device` / `queue`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("laminis_viewport_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("laminis_viewport_texture_bgl"),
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
                ],
            });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("laminis_viewport_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DrawUniforms>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("laminis_viewport_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("laminis_viewport_pipeline_layout"),
            bind_group_layouts: &[
                Some(&texture_bind_group_layout),
                Some(&uniform_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = create_pipeline(device, &pipeline_layout, &shader, true);
        let overlay_pipeline = create_pipeline(device, &pipeline_layout, &shader, false);

        let default_tex = make_checkerboard_texture();
        let default_texture = upload_texture(
            device,
            queue,
            &texture_bind_group_layout,
            &sampler,
            &default_tex,
        );

        let align = device.limits().min_uniform_buffer_offset_alignment.max(1);
        let raw_size = std::mem::size_of::<DrawUniforms>() as u32;
        let uniform_stride = raw_size.div_ceil(align) * align;

        Self {
            depth: None,
            default_texture,
            material_textures: HashMap::new(),
            sampler,
            texture_bind_group_layout,
            pipeline,
            overlay_pipeline,
            vertex_buffer: None,
            vertex_capacity: 0,
            uniform_buffer: None,
            uniform_capacity: 0,
            uniform_bind_group_layout,
            uniform_bind_group: None,
            uniform_stride,
        }
    }

    fn ensure_depth(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let needs_recreate = match &self.depth {
            Some(d) => d.width != width || d.height != height,
            None => true,
        };
        if needs_recreate {
            self.depth = Some(DepthTarget::new(device, width, height));
        }
    }

    fn ensure_material_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &Arc<Texture>,
    ) -> usize {
        let key = Arc::as_ptr(texture) as usize;
        if !self.material_textures.contains_key(&key) {
            let gpu_tex = upload_texture(
                device,
                queue,
                &self.texture_bind_group_layout,
                &self.sampler,
                texture,
            );
            self.material_textures.insert(key, gpu_tex);
        }
        key
    }

    fn ensure_vertex_buffer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[GpuVertex]) {
        if data.is_empty() {
            return;
        }
        if data.len() > self.vertex_capacity || self.vertex_buffer.is_none() {
            let new_cap = data.len().next_power_of_two().max(64);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("laminis_viewport_vertices"),
                size: (new_cap * std::mem::size_of::<GpuVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_buffer = Some(buffer);
            self.vertex_capacity = new_cap;
        }
        if let Some(buf) = &self.vertex_buffer {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
        }
    }

    fn ensure_uniform_buffer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, raw_bytes: &[u8], draw_count: usize) {
        if draw_count == 0 {
            return;
        }
        if draw_count > self.uniform_capacity || self.uniform_buffer.is_none() {
            let new_cap = draw_count.next_power_of_two().max(16);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("laminis_viewport_uniforms"),
                size: (new_cap * self.uniform_stride as usize) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("laminis_viewport_uniform_bg"),
                layout: &self.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniforms>() as u64),
                    }),
                }],
            });
            self.uniform_buffer = Some(buffer);
            self.uniform_bind_group = Some(bind_group);
            self.uniform_capacity = new_cap;
        }
        if let Some(buf) = &self.uniform_buffer {
            queue.write_buffer(buf, 0, raw_bytes);
        }
    }

    /// Renders `scene` from `camera` into `texture` (e.g. a `ViewportBridge` target).
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        scene: &mut Scene,
        camera: &Camera,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }

        let aspect = width as f32 / height as f32;
        let view_proj = camera.projection_matrix(aspect) * camera.view_matrix();

        let mut vertices: Vec<GpuVertex> = Vec::new();
        let mut draws: Vec<DrawItem> = Vec::new();
        let mut uniform_bytes: Vec<u8> = Vec::new();

        for renderable in scene.renderables() {
            let first_vertex = vertices.len() as u32;
            vertices.extend(renderable.mesh.vertices.iter().map(GpuVertex::from));
            let tex_key = renderable
                .texture
                .as_ref()
                .map(|tex| self.ensure_material_texture(device, queue, tex));

            let uniform_offset = (draws.len() as u32) * self.uniform_stride;
            let uniforms = DrawUniforms {
                mvp: (view_proj * renderable.world).to_cols_array_2d(),
                tint: [
                    renderable.tint.x,
                    renderable.tint.y,
                    renderable.tint.z,
                    1.0,
                ],
            };
            let start = uniform_bytes.len();
            uniform_bytes.resize(start + self.uniform_stride as usize, 0);
            let src = bytemuck::bytes_of(&uniforms);
            uniform_bytes[start..start + src.len()].copy_from_slice(src);

            draws.push(DrawItem {
                first_vertex,
                vertex_count: renderable.mesh.vertices.len() as u32,
                uniform_offset,
                tex_key,
                always_on_top: renderable.always_on_top,
            });
        }

        self.ensure_depth(device, width, height);
        self.ensure_vertex_buffer(device, queue, &vertices);
        self.ensure_uniform_buffer(device, queue, &uniform_bytes, draws.len());

        let color_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = &self
            .depth
            .as_ref()
            .expect("depth target was just ensured")
            .view;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("laminis_viewport_encoder"),
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("laminis_viewport_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if let (Some(vb), Some(ubg)) = (&self.vertex_buffer, &self.uniform_bind_group) {
                pass.set_vertex_buffer(0, vb.slice(..));

                pass.set_pipeline(&self.pipeline);
                for draw in draws.iter().filter(|d| !d.always_on_top) {
                    self.record_draw(&mut pass, ubg, draw);
                }

                pass.set_pipeline(&self.overlay_pipeline);
                for draw in draws.iter().filter(|d| d.always_on_top) {
                    self.record_draw(&mut pass, ubg, draw);
                }
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn record_draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        uniform_bg: &'a wgpu::BindGroup,
        draw: &DrawItem,
    ) {
        if draw.vertex_count == 0 {
            return;
        }
        let tex_bg = draw
            .tex_key
            .and_then(|k| self.material_textures.get(&k))
            .map(|t| &t.bind_group)
            .unwrap_or(&self.default_texture.bind_group);
        pass.set_bind_group(0, tex_bg, &[]);
        pass.set_bind_group(1, uniform_bg, &[draw.uniform_offset]);
        pass.draw(draw.first_vertex..draw.first_vertex + draw.vertex_count, 0..1);
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    depth_test: bool,
) -> wgpu::RenderPipeline {
    let vertex_attributes = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
    ];

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if depth_test {
            "laminis_viewport_pipeline"
        } else {
            "laminis_viewport_overlay_pipeline"
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex_attributes,
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_test),
            depth_compare: Some(if depth_test {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::Always
            }),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    tex: &Texture,
) -> GpuTexture {
    let size = wgpu::Extent3d {
        width: tex.width.max(1),
        height: tex.height.max(1),
        depth_or_array_layers: 1,
    };
    let gpu_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("laminis_viewport_material_tex"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &tex.pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let view = gpu_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("laminis_viewport_texture_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    GpuTexture {
        _texture: gpu_tex,
        bind_group,
    }
}

fn make_checkerboard_texture() -> Texture {
    let mut pixels = Vec::with_capacity((CHECKER_SIZE * CHECKER_SIZE * 4) as usize);
    for y in 0..CHECKER_SIZE {
        for x in 0..CHECKER_SIZE {
            let light = (x ^ y) & 1 == 0;
            let v = if light { 215 } else { 140 };
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    Texture {
        width: CHECKER_SIZE,
        height: CHECKER_SIZE,
        pixels,
    }
}
