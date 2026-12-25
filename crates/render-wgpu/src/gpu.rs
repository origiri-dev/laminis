//! Pipelines, textures and buffers.

use bytemuck::Pod;
use glam::Vec2;
use laminis_color::{BLEND_WGSL, BlendMode, BlendSpace, COLOR_WGSL, PixelFormat, Precision};
use laminis_render::{Image, Samples};
use wgpu::util::DeviceExt;

use crate::plan::Instance;
use crate::texture_format;

/// A texture and the two ways draws read it.
#[derive(Clone)]
pub struct Texture {
    pub view: wgpu::TextureView,
    pub as_source: wgpu::BindGroup,
    pub as_layer: wgpu::BindGroup,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    samples: u32,
    source_layout: wgpu::BindGroupLayout,
    layer_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    normal: wgpu::RenderPipeline,
    add: wgpu::RenderPipeline,
    screen: wgpu::RenderPipeline,
    mixing: wgpu::RenderPipeline,
    screen_output: wgpu::RenderPipeline,
}

impl Gpu {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: PixelFormat,
        samples: Samples,
    ) -> Self {
        let texture_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = |label, entries: &[_]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let source_layout = layout(
            "laminis source",
            &[
                texture_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        );
        let layer_layout = layout("laminis layer", &[texture_entry]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("laminis render"),
            bind_group_layouts: &[
                Some(&source_layout),
                Some(&layer_layout),
                Some(&layer_layout),
            ],
            immediate_size: 0,
        });
        let code = [COLOR_WGSL, BLEND_WGSL, include_str!("shader.wgsl")].join("\n");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("laminis render"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let point = size_of::<Vec2>() as u64;
        let per_vertex = |attributes| wgpu::VertexBufferLayout {
            array_stride: point,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes,
        };
        let samples = samples.count();
        let pipeline = |entry: &str, color_keeps, alpha_keeps| {
            let blend = |dst_factor| wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor,
                operation: wgpu::BlendOperation::Add,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("laminis render"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(per_vertex(&wgpu::vertex_attr_array![0 => Float32x2])),
                        Some(per_vertex(&wgpu::vertex_attr_array![1 => Float32x2])),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Instance>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &Instance::ATTRIBUTES,
                        }),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: texture_format(format),
                        blend: Some(wgpu::BlendState {
                            color: blend(color_keeps),
                            alpha: blend(alpha_keeps),
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let screen_output = {
            let code = [COLOR_WGSL, include_str!("screen.wgsl")].join("\n");
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("laminis screen"),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("laminis screen"),
                bind_group_layouts: &[Some(&layer_layout)],
                immediate_size: 0,
            });
            let constant = |on: bool| f64::from(u8::from(on));
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("laminis screen"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fragment"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[
                            (
                                "blend_linear",
                                constant(format.blend_space == BlendSpace::Linear),
                            ),
                            ("dither", constant(format.precision == Precision::F16)),
                        ],
                        ..Default::default()
                    },
                    targets: &[Some(crate::SCREEN_FORMAT.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::BlendFactor::{One, OneMinusSrc, OneMinusSrcAlpha};
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("laminis source"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            format: texture_format(format),
            samples,
            sampler,
            normal: pipeline("plain", OneMinusSrcAlpha, OneMinusSrcAlpha),
            add: pipeline("plain", One, OneMinusSrcAlpha),
            screen: pipeline("plain", OneMinusSrc, OneMinusSrcAlpha),
            mixing: pipeline("mixing", OneMinusSrcAlpha, OneMinusSrcAlpha),
            screen_output,
            source_layout,
            layer_layout,
            device: device.clone(),
            queue: queue.clone(),
        }
    }

    pub fn pipeline(&self, blend: BlendMode) -> &wgpu::RenderPipeline {
        match blend {
            BlendMode::Normal => &self.normal,
            BlendMode::Add => &self.add,
            BlendMode::Screen => &self.screen,
            _ => &self.mixing,
        }
    }

    /// Records showing a finished layer in a texture of [`SCREEN_FORMAT`](crate::SCREEN_FORMAT).
    pub fn show(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Texture,
        target: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("laminis screen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.screen_output);
        pass.set_bind_group(0, &layer.as_layer, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn vertices<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.buffer(
            label,
            bytemuck::cast_slice(data),
            wgpu::BufferUsages::VERTEX,
        )
    }

    pub fn indices(&self, data: &[u32]) -> wgpu::Buffer {
        let bytes = bytemuck::cast_slice(data);
        self.buffer("laminis indices", bytes, wgpu::BufferUsages::INDEX)
    }

    fn buffer(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    }

    fn texture(&self, descriptor: &wgpu::TextureDescriptor<'_>) -> (wgpu::Texture, Texture) {
        let texture = self.device.create_texture(descriptor);
        let view = texture.create_view(&Default::default());
        let as_texture = wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        };
        let group = |layout, entries: &[_]| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: descriptor.label,
                layout,
                entries,
            })
        };
        let sampler = wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        };
        let as_source = group(&self.source_layout, &[as_texture.clone(), sampler]);
        let as_layer = group(&self.layer_layout, &[as_texture]);
        let bound = Texture {
            as_source,
            as_layer,
            view,
        };
        (texture, bound)
    }

    pub fn image(&self, image: &Image) -> Texture {
        let stored = PixelFormat::new(image.space(), Precision::U8);
        let size = |level| {
            let (width, height) = image.level_size(level);
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            }
        };
        let (texture, bound) = self.texture(&wgpu::TextureDescriptor {
            label: Some("laminis image"),
            size: size(0),
            mip_level_count: image.levels().len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: texture_format(stored),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, pixels) in image.levels().iter().enumerate() {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: level as u32,
                    ..texture.as_image_copy()
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size(level).width * 4),
                    rows_per_image: None,
                },
                size(level),
            );
        }
        bound
    }

    fn layer<'a>(
        &self,
        [width, height]: [u32; 2],
        sample_count: u32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::TextureDescriptor<'a> {
        wgpu::TextureDescriptor {
            label: Some("laminis layer"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        }
    }

    /// A texture to draw in.
    pub fn sampled_layer(&self, size: [u32; 2]) -> wgpu::TextureView {
        let descriptor = self.layer(size, self.samples, wgpu::TextureUsages::empty());
        self.device
            .create_texture(&descriptor)
            .create_view(&Default::default())
    }

    /// A texture finished pictures are read from.
    pub fn flat_layer(&self, size: [u32; 2]) -> Texture {
        self.texture(&self.layer(size, 1, wgpu::TextureUsages::TEXTURE_BINDING))
            .1
    }
}
