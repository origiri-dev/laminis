//! The marching ants: the outline of the selection, and of one being dragged.

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use wgpu::util::DeviceExt;

use crate::selection::rect_bounds;
use crate::transform::CanvasTransform;

const POINT_SIZE: u64 = size_of::<[f32; 2]>() as u64;

/// How the outline of a selection looks, in screen pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntsStyle {
    /// Straight sRGB.
    pub light: [f32; 4],
    pub dark: [f32; 4],
    pub width_px: f32,
    /// The length of one dash; a light and a dark one take turns.
    pub dash_px: f32,
    /// How far the dashes move in a second.
    pub speed_px: f32,
}

impl Default for AntsStyle {
    fn default() -> Self {
        Self {
            light: [1.0; 4],
            dark: [0.0, 0.0, 0.0, 1.0],
            width_px: 1.0,
            dash_px: 4.0,
            speed_px: 18.0,
        }
    }
}

/// A selection being dragged, in canvas pixels: shown, but not selected yet.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionDraft {
    /// From a corner to the opposite one.
    Rect(Vec2, Vec2),
    /// In the rectangle between two corners.
    Ellipse(Vec2, Vec2),
    /// Where a lasso went so far.
    Lasso(Vec<Vec2>),
}

impl SelectionDraft {
    /// The points its outline goes through, for a picture shown at `zoom`.
    fn outline(&self, zoom: f32) -> Vec<Vec2> {
        match self {
            Self::Rect(a, b) => {
                let (min, max) = rect_bounds(*a, *b);
                vec![
                    min,
                    Vec2::new(max.x, min.y),
                    max,
                    Vec2::new(min.x, max.y),
                    min,
                ]
            }
            Self::Ellipse(a, b) => {
                let center = (*a + *b) * 0.5;
                let radius = (*b - *a).abs() * 0.5;
                // Straight pieces no further off the curve than a fraction of a screen pixel.
                let steps = (radius.max_element() * zoom).sqrt() * 5.0;
                let steps = steps.clamp(16.0, 512.0) as u32;
                (0..=steps)
                    .map(|i| {
                        let turn = (i % steps) as f32 / steps as f32 * std::f32::consts::TAU;
                        center + radius * Vec2::from_angle(turn)
                    })
                    .collect()
            }
            Self::Lasso(points) => points.clone(),
        }
    }
}

/// What the outline shows now.
pub struct Ants<'a> {
    pub style: AntsStyle,
    /// Seconds since the dashes began to move.
    pub time: f32,
    pub mask: Option<&'a wgpu::TextureView>,
    /// How far from its place the mask's outline is, in canvas pixels.
    pub offset: Vec2,
    pub draft: Option<&'a SelectionDraft>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [f32; 16],
    light: [f32; 4],
    dark: [f32; 4],
    canvas_size: [f32; 2],
    viewport_size: [f32; 2],
    width_px: f32,
    dash_px: f32,
    shift_px: f32,
    zoom: f32,
    offset: [f32; 2],
    _pad: [f32; 2],
}

pub(crate) struct AntsPipeline {
    mask_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    mask_bgl: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    uniforms_bg: wgpu::BindGroup,
}

/// What one frame draws.
pub(crate) struct AntsFrame {
    mask: Option<wgpu::BindGroup>,
    /// Points, and how many lines there are between them.
    lines: Option<(wgpu::Buffer, u32)>,
}

impl AntsPipeline {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Ants Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/selection_ants.wgsl").into()),
        });
        let uniforms_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ants Uniforms BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<Uniforms>() as u64),
                },
                count: None,
            }],
        });
        let mask_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ants Mask BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Ants Uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniforms_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Ants Uniforms BG"),
            layout: &uniforms_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });

        // The same points twice, the second time from the next one on: each
        // line begins where the last ended.
        let from = wgpu::vertex_attr_array![0 => Float32x2];
        let to = wgpu::vertex_attr_array![1 => Float32x2];
        let lines = [&from, &to].map(|attributes| {
            Some(wgpu::VertexBufferLayout {
                array_stride: POINT_SIZE,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes,
            })
        });
        let pipeline =
            |label, vertex, fragment, layouts: &[Option<&wgpu::BindGroupLayout>], buffers: &[_]| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: layouts,
                    immediate_size: 0,
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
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
                })
            };
        let masked = [Some(&uniforms_bgl), Some(&mask_bgl)];
        let mask_pipeline = pipeline("Ants Mask Pipeline", "vs_mask", "fs_mask", &masked, &[]);
        let line_pipeline = pipeline(
            "Ants Line Pipeline",
            "vs_line",
            "fs_line",
            &[Some(&uniforms_bgl)],
            &lines,
        );
        Self {
            mask_pipeline,
            line_pipeline,
            mask_bgl,
            uniforms,
            uniforms_bg,
        }
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        transform: &CanvasTransform,
        ants: &Ants,
    ) -> AntsFrame {
        let style = ants.style;
        let dash_px = style.dash_px.max(1.0);
        let uniforms = Uniforms {
            view_proj: transform.view_projection_matrix().to_cols_array(),
            light: style.light,
            dark: style.dark,
            canvas_size: transform.canvas_size.to_array(),
            viewport_size: transform.viewport_size.max(Vec2::ONE).to_array(),
            width_px: style.width_px.max(1.0),
            dash_px,
            shift_px: (ants.time * style.speed_px).rem_euclid(dash_px * 2.0),
            zoom: transform.zoom.max(1e-4),
            offset: ants.offset.to_array(),
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mask = ants.mask.map(|view| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ants Mask BG"),
                layout: &self.mask_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        });
        let points = ants.draft.map(|draft| draft.outline(transform.zoom));
        let lines = points.filter(|points| points.len() > 1).map(|points| {
            let points: Vec<[f32; 2]> = points.iter().map(Vec2::to_array).collect();
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Ants Lines"),
                contents: bytemuck::cast_slice(&points),
                usage: wgpu::BufferUsages::VERTEX,
            });
            (buffer, points.len() as u32 - 1)
        });
        AntsFrame { mask, lines }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass, frame: &AntsFrame) {
        pass.set_bind_group(0, &self.uniforms_bg, &[]);
        if let Some(mask) = &frame.mask {
            pass.set_pipeline(&self.mask_pipeline);
            pass.set_bind_group(1, mask, &[]);
            pass.draw(0..6, 0..1);
        }
        if let Some((points, lines)) = &frame.lines {
            pass.set_pipeline(&self.line_pipeline);
            pass.set_vertex_buffer(0, points.slice(..));
            pass.set_vertex_buffer(1, points.slice(POINT_SIZE..));
            pass.draw(0..6, 0..*lines);
        }
    }
}
