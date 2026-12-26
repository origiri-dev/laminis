//! Small pictures of single layers.

use std::mem::size_of;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use laminis_color::PixelFormat;

use crate::tile::{TILE_SIZE, TileCoord, TileTexture, texture_format};

/// A small picture of a layer: straight sRGB RGBA pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerThumbnail {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThumbnailUniforms {
    origin: [f32; 2],
    reduction: f32,
    _pad: f32,
}

/// How many pixels in a row one stands for, so that a canvas fits `max_size`. A power of two:
/// tiles then meet at whole pixels, without seams.
pub(crate) fn reduction(width: u32, height: u32, max_size: u32) -> u32 {
    let mut reduction = 1;
    while reduction < TILE_SIZE && width.max(height).div_ceil(reduction) > max_size.max(1) {
        reduction *= 2;
    }
    reduction
}

pub(crate) struct ThumbnailPipeline {
    pixel_format: PixelFormat,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl ThumbnailPipeline {
    pub fn new(device: &wgpu::Device, pixel_format: PixelFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Layer Thumbnail Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/thumbnail.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Layer Thumbnail Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(texture_format(pixel_format).into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Layer Thumbnail Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            pixel_format,
            pipeline,
            sampler,
        }
    }

    /// Draws the tiles of each layer into a picture of `size`, and reads the pictures back.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<(TileCoord, Arc<TileTexture>)>],
        size: (u32, u32),
        reduction: u32,
    ) -> Vec<LayerThumbnail> {
        if layers.is_empty() {
            return Vec::new();
        }
        let (width, height) = size;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let row = width * self.pixel_format.bytes_per_pixel() as u32;
        let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let picture = u64::from(padded_row * height);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Layer Thumbnail Readback"),
            size: picture * layers.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Layer Thumbnail Encoder"),
        });
        for (n, tiles) in layers.iter().enumerate() {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Layer Thumbnail"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: texture_format(self.pixel_format),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.draw(device, &mut encoder, &texture, tiles, reduction);
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: picture * n as u64,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: Some(height),
                    },
                },
                extent,
            );
        }
        queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let bytes = match rx.recv() {
            Ok(Ok(())) => slice.get_mapped_range().map(|view| view.to_vec()).ok(),
            _ => None,
        }
        .unwrap_or_else(|| vec![0; staging.size() as usize]);

        let space = self.pixel_format.blend_space;
        bytes
            .chunks_exact(picture as usize)
            .map(|picture| LayerThumbnail {
                width,
                height,
                rgba: picture
                    .chunks_exact(padded_row as usize)
                    .flat_map(|line| self.pixel_format.decode(&line[..row as usize]))
                    .flat_map(|pixel| space.leave_u8(pixel))
                    .collect(),
            })
            .collect()
    }

    fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        picture: &wgpu::Texture,
        tiles: &[(TileCoord, Arc<TileTexture>)],
        reduction: u32,
    ) {
        let view = picture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Layer Thumbnail Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
        let cell = TILE_SIZE / reduction;
        for (coord, tile) in tiles {
            let (x, y) = (coord.tx * cell, coord.ty * cell);
            let width = cell.min(picture.width().saturating_sub(x));
            let height = cell.min(picture.height().saturating_sub(y));
            if width == 0 || height == 0 {
                continue;
            }
            let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Layer Thumbnail Uniforms"),
                size: size_of::<ThumbnailUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            uniforms
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped_at_creation uniform buffer should be writable")
                .copy_from_slice(bytemuck::bytes_of(&ThumbnailUniforms {
                    origin: [x as f32, y as f32],
                    reduction: reduction as f32,
                    _pad: 0.0,
                }));
            uniforms.unmap();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Layer Thumbnail Tile"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&tile.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_scissor_rect(x, y, width, height);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::reduction;

    #[test]
    fn a_canvas_is_reduced_until_it_fits() {
        assert_eq!(reduction(64, 64, 64), 1);
        assert_eq!(reduction(65, 10, 64), 2);
        assert_eq!(reduction(2048, 1024, 64), 32);
        assert_eq!(reduction(8192, 8192, 64), 128);
    }
}
