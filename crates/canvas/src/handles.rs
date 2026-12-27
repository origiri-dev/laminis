//! The box around what is transformed, and its handles.

use bytemuck::{Pod, Zeroable};
use glam::{Affine2, Vec2, Vec2Swizzles};
use wgpu::util::DeviceExt;

/// How a box and its handles look, in screen pixels. Colors are straight sRGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandleStyle {
    pub fill: [f32; 4],
    pub line: [f32; 4],
    /// Outside of the line around the box.
    pub edge: [f32; 4],
    pub line_width_px: f32,
    pub edge_width_px: f32,
    /// Around a handle, inside of its size.
    pub handle_line_width_px: f32,
    /// The side of a square handle, and across the round one.
    pub size_px: f32,
}

/// A box with handles, on the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct HandleBox {
    /// Takes the unit square to the box.
    pub frame: Affine2,
    /// The middles of the square handles.
    pub squares: Vec<Vec2>,
    /// That of the round one, and where the line to it begins.
    pub turn: Option<(Vec2, Vec2)>,
    pub style: HandleStyle,
}

const NOTHING: [f32; 4] = [0.0; 4];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Shape {
    center: [f32; 2],
    along: [f32; 2],
    half_size: [f32; 2],
    radius: f32,
    line_width: f32,
    fill: [f32; 4],
    line: [f32; 4],
}

/// A rectangle whose width goes `along`.
#[derive(Clone, Copy)]
struct Placed {
    center: Vec2,
    along: Vec2,
    half: Vec2,
}

impl Placed {
    /// An upright one lies on whole pixels, for sharp lines.
    fn sharp(self) -> Self {
        let Self {
            center,
            along,
            half,
        } = self;
        if along.x.abs().min(along.y.abs()) > 1e-4 {
            return self;
        }
        let on_screen = if along.x.abs() > 0.5 { half } else { half.yx() };
        let size = (on_screen * 2.0).round();
        let center = (center - size / 2.0).round() + size / 2.0;
        let half = size / 2.0;
        Self {
            center,
            along: along.round(),
            half: if along.x.abs() > 0.5 { half } else { half.yx() },
        }
    }

    fn shape(self, radius: f32, line_width: f32, fill: [f32; 4], line: [f32; 4]) -> Shape {
        Shape {
            center: self.center.to_array(),
            along: self.along.to_array(),
            half_size: self.half.to_array(),
            radius,
            line_width,
            fill,
            line,
        }
    }
}

impl HandleBox {
    /// Back to front.
    fn shapes(&self) -> Vec<Shape> {
        let style = &self.style;
        let (line, edge) = (style.line_width_px, style.edge_width_px);
        let (x, y) = (self.frame.matrix2.x_axis, self.frame.matrix2.y_axis);
        let along = x.try_normalize().unwrap_or(Vec2::X);
        let center = self.frame.transform_point2(Vec2::splat(0.5));
        let mut shapes = Vec::with_capacity(self.squares.len() + 5);

        // Rounded once, so that the edge keeps its distance to the line.
        let around = Placed {
            center,
            along,
            half: Vec2::new(x.length(), y.length()) / 2.0 + line / 2.0,
        }
        .sharp();
        let outside = Placed {
            half: around.half + edge,
            ..around
        };
        let Placed { center, along, .. } = outside;
        shapes.push(outside.shape(0.0, edge, NOTHING, style.edge));
        let half = Vec2::from(shapes[0].half_size) - edge;
        shapes.push(
            Placed {
                center,
                along,
                half,
            }
            .shape(0.0, line, NOTHING, style.line),
        );

        if let Some((turn, from)) = self.turn {
            let stem = turn - from;
            let place = |wider: f32| {
                let half = Vec2::new(stem.length() / 2.0, line / 2.0 + wider);
                let along = stem.try_normalize().unwrap_or(Vec2::X);
                Placed {
                    center: (turn + from) / 2.0,
                    along,
                    half,
                }
                .sharp()
            };
            shapes.push(place(edge).shape(0.0, edge, NOTHING, style.edge));
            shapes.push(place(0.0).shape(0.0, 0.0, style.line, NOTHING));
            let half = Vec2::splat(style.size_px / 2.0);
            let disc = Placed {
                center: turn,
                along: Vec2::X,
                half,
            }
            .sharp();
            let radius = disc.half.x;
            shapes.push(disc.shape(radius, style.handle_line_width_px, style.fill, style.line));
        }
        for &center in &self.squares {
            let half = Vec2::splat(style.size_px / 2.0);
            let square = Placed {
                center,
                along,
                half,
            }
            .sharp();
            shapes.push(square.shape(0.0, style.handle_line_width_px, style.fill, style.line));
        }
        shapes
    }
}

pub(crate) struct HandlesPipeline {
    pipeline: wgpu::RenderPipeline,
    view: wgpu::Buffer,
    view_bg: wgpu::BindGroup,
}

/// What one frame draws.
pub(crate) struct HandlesFrame {
    shapes: wgpu::Buffer,
    count: u32,
}

impl HandlesPipeline {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Handles Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/handles.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Handles View BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Handles View"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Handles View BG"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: view.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Handles Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x2, 1 => Float32x2, 2 => Float32x2, 3 => Float32x2, 4 => Float32x4, 5 => Float32x4,
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Handles Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shape"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Shape>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &attributes,
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_shape"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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
        Self {
            pipeline,
            view,
            view_bg,
        }
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: Vec2,
        handles: &HandleBox,
    ) -> HandlesFrame {
        let size = viewport.max(Vec2::ONE);
        queue.write_buffer(
            &self.view,
            0,
            bytemuck::bytes_of(&[size.x, size.y, 0.0, 0.0]),
        );
        let shapes = handles.shapes();
        HandlesFrame {
            shapes: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Handles Shapes"),
                contents: bytemuck::cast_slice(&shapes),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            count: shapes.len() as u32,
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass, frame: &HandlesFrame) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.view_bg, &[]);
        pass.set_vertex_buffer(0, frame.shapes.slice(..));
        pass.draw(0..6, 0..frame.count);
    }
}
