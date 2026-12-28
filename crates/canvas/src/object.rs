//! Layers that show something other than their own pixels: making, changing and rasterizing them.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec2;

use crate::canvas::Canvas;
use crate::history::{CanvasSize, HistoryEntry, KindChange, TileChange};
use crate::image::{EmbeddedImage, Level, Placement, tiles_under};
use crate::layer::{Layer, LayerKind, LayerPart, is_effectively_locked};
use crate::tile::{SparseTileGrid, TileCoord, TileSlot, tiles_for_rect};
use crate::transform_pipeline::{Cutout, Landing};
use crate::transform_session::{TransformParams, TransformSession, back_to_pixels};

impl Canvas {
    /// Adds a layer of one color, straight sRGB, as [`Self::add_layer`] adds an empty one.
    pub fn add_fill_layer(&mut self, name: &str, color: [f32; 4]) -> u32 {
        let tiles = self.filled_tiles(color, self.size());
        let id = self.insert_layer(LayerKind::Fill { color }, tiles, name);
        self.mark_all_occupied_dirty();
        id
    }

    /// Gives a fill layer another color. One that `continues` the last change, as while a color
    /// is being picked, is one undo step with it.
    pub fn set_fill_color(&mut self, index: usize, color: [f32; 4], continues: bool) -> bool {
        let Some(&LayerKind::Fill { color: old }) = self.layers.get(index).map(|l| &l.kind) else {
            return false;
        };
        if old == color || is_effectively_locked(&self.layers, index) {
            return false;
        }
        let tiles = self.filled_tiles(color, self.size());
        self.change_kind(index, LayerKind::Fill { color }, Some(tiles), continues);
        true
    }

    /// Makes an image part of the document, to be shown by layers. `rgba` is straight sRGB,
    /// `file` what it was read from: the same file is there once, however often it is embedded.
    /// `None` if there are no such pixels.
    pub fn embed_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
        file: Arc<[u8]>,
    ) -> Option<Arc<EmbeddedImage>> {
        if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
            return None;
        }
        self.images.retain(|image| image.strong_count() > 0);
        let known = self.images.iter().filter_map(|image| image.upgrade());
        if let Some(image) = known.into_iter().find(|image| *image.file() == file) {
            return Some(image);
        }
        let format = self.pixel_format;
        let image = EmbeddedImage::new(device, queue, format, [width, height], rgba, file);
        let image = Arc::new(image);
        self.images.push(Arc::downgrade(&image));
        Some(image)
    }

    /// Adds a layer that shows an image with its middle at `center`, or else in the middle of the
    /// canvas. One larger than the canvas is made to fit it.
    pub fn add_image_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        image: Arc<EmbeddedImage>,
        center: Option<Vec2>,
    ) -> u32 {
        let middle = Vec2::new(self.width as f32, self.height as f32) * 0.5;
        // On whole pixels, so that in its own size it is shown exactly
        let half = (image.size() * 0.5).fract();
        let center = (center.unwrap_or(middle) - half).round() + half;
        let placement = Placement::fitting(&image, center, self.size());
        self.add_made_layer(device, queue, name, LayerKind::Image { image, placement })
    }

    pub(crate) fn add_made_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        kind: LayerKind,
    ) -> u32 {
        let tiles = self.made_tiles(device, queue, &kind, self.size());
        let id = self.insert_layer(kind, tiles.unwrap_or_default(), name);
        self.mark_all_occupied_dirty();
        id
    }

    /// Puts the image or the text of a layer somewhere else. What `continues` the last change is
    /// one undo step with it.
    pub fn place_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        placement: Placement,
        continues: bool,
    ) -> bool {
        let Some(kind) = self.layers.get(index).map(|layer| &layer.kind) else {
            return false;
        };
        let moves = kind.placement().is_some_and(|old| *old != placement);
        if !moves || self.is_transforming() || is_effectively_locked(&self.layers, index) {
            return false;
        }
        let kind = kind.clone().placed(placement);
        self.remake(device, queue, index, kind, continues);
        true
    }

    /// Makes a layer another kind and the tiles that show it.
    pub(crate) fn remake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        kind: LayerKind,
        continues: bool,
    ) {
        let tiles = self.made_tiles(device, queue, &kind, self.size());
        self.change_kind(index, kind, tiles, continues);
    }

    /// Makes a layer the pixels it shows, to be painted on.
    pub fn rasterize_layer(&mut self, index: usize) -> bool {
        let layer = self.layers.get(index);
        if layer.is_none_or(Layer::is_raster) || is_effectively_locked(&self.layers, index) {
            return false;
        }
        self.change_kind(index, LayerKind::Raster, None, false);
        true
    }

    /// Makes a layer another kind, with the tiles that show it if they are others, as one undo
    /// step, or as part of the last one if that was about the same layer and this `continues` it.
    fn change_kind(&mut self, index: usize, kind: LayerKind, made: Option<SparseTileGrid>, continues: bool) {
        let continues = continues && self.history.ends_with_kind_of(self.layers[index].id);
        let coords = self.grid_coords();
        let layer = &mut self.layers[index];
        let layer_id = layer.id;
        let tiles = made.map(|made| {
            // All there can be, for what continues this may be on others
            let slots = coords.into_iter().map(|c| (c, made.get_slot(c).cloned())).collect();
            TileChange {
                layer_id,
                part: LayerPart::Pixels,
                tiles: layer.tiles.swap_tiles(slots),
            }
        });
        let kind = KindChange {
            layer_id,
            kind: std::mem::replace(&mut layer.kind, kind),
        };
        if continues {
            for (_, slot) in tiles.into_iter().flat_map(|change| change.tiles) {
                self.tile_pool.release_slot_opt(slot);
            }
        } else {
            self.record(HistoryEntry {
                kind: Some(kind),
                tiles,
                ..Default::default()
            });
        }
        self.mark_all_occupied_dirty();
    }

    /// Starts a transform of where the active layer's image or text is, if it has one.
    pub(crate) fn begin_placing(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let layer_index = self.active_layer_idx;
        if self.is_transforming() || is_effectively_locked(&self.layers, layer_index) {
            return false;
        }
        let layer = self.active_layer();
        let (Some(&placement), Some(size)) = (layer.kind.placement(), layer.kind.own_size()) else {
            return false;
        };
        let Some(cutout) = self.pixels_of(device, queue, &layer.kind) else {
            return false;
        };
        self.transform_session = Some(TransformSession {
            layer_index,
            layer_id: layer.id,
            original_tiles: layer.tiles.snapshot_tiles(&self.grid_coords()),
            // Nothing stays behind
            base: layer.tiles.coords().map(|coord| (coord, None)).collect(),
            cutout,
            is_placing: true,
            corner: placement.center - size * 0.5,
            size,
            canvas_w: self.width,
            canvas_h: self.height,
            params: placing_params(&placement),
            drawn: HashMap::new(),
            spare: Vec::new(),
        });
        true
    }

    /// Leaves the image or text where the transform put it, as one undo step if that is
    /// elsewhere.
    pub(crate) fn commit_placing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        session: TransformSession,
    ) {
        let index = session.layer_index;
        let layer = &mut self.layers[index];
        let moved = layer.kind.placement().is_some_and(|was| placing_params(was) != session.params);
        let kind = layer.kind.clone().placed(session.placement());
        for (_, slot) in layer.tiles.swap_tiles(session.original_tiles) {
            self.tile_pool.release_slot_opt(slot);
        }
        if moved {
            // Text is drawn for the size it has now
            self.remake(device, queue, index, kind, false);
        }
        self.mark_all_occupied_dirty();
    }

    /// A layer of a kind, with the tiles that show it. It is not in the document yet.
    pub fn new_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u32,
        kind: LayerKind,
        name: &str,
    ) -> Layer {
        let tiles = self.made_tiles(device, queue, &kind, self.size());
        Layer {
            kind,
            tiles: tiles.unwrap_or_default(),
            ..Layer::new(id, name.to_string())
        }
    }

    /// The tiles that show a kind on a canvas of a size; `None` for one that has its own or none.
    pub(crate) fn made_tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kind: &LayerKind,
        size: CanvasSize,
    ) -> Option<SparseTileGrid> {
        if let LayerKind::Fill { color } = kind {
            return Some(self.filled_tiles(*color, size));
        }
        let (placement, own) = (*kind.placement()?, kind.own_size()?);
        let pixels = self.pixels_of(device, queue, kind);
        Some(pixels.map_or_else(SparseTileGrid::new, |pixels| {
            self.placed_tiles(device, queue, &pixels, own, placement, size)
        }))
    }

    /// What an image or text layer shows, to be placed; `None` if that is nothing.
    fn pixels_of(&self, device: &wgpu::Device, queue: &wgpu::Queue, kind: &LayerKind) -> Option<Cutout> {
        match kind {
            LayerKind::Raster | LayerKind::Folder { .. } | LayerKind::Fill { .. } => None,
            LayerKind::Image { image, .. } => Some(image.pixels.clone()),
            LayerKind::Text { text, placement } => {
                // Twice as many pixels as it takes on the canvas, for smooth edges
                let density = placement.scale.abs().max_element() * 2.0;
                if text.layout().is_empty() || density <= 0.0 {
                    return None;
                }
                let largest = device.limits().max_texture_dimension_2d;
                let picture = text.layout().draw(density, largest, self.pixel_format);
                let level = Level { size: picture.size, bytes: picture.bytes };
                Some(Cutout::with_levels(device, queue, self.pixel_format, &[level]))
            }
        }
    }

    fn filled_tiles(&self, color: [f32; 4], size: CanvasSize) -> SparseTileGrid {
        // As a tile stores it, so that it is the same color with a texture and without
        let format = self.pixel_format;
        let color = format.decode(&format.encode(&[format.blend_space.enter(color)]))[0];
        let mut tiles = SparseTileGrid::new();
        if color[3] > 0.0 {
            let (w, h) = (size.width, size.height);
            for coord in tiles_for_rect(0.0, 0.0, w as f32, h as f32, w, h) {
                tiles.insert_slot(coord, TileSlot::Solid(color));
            }
        }
        tiles
    }

    fn placed_tiles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pixels: &Cutout,
        own: Vec2,
        placement: Placement,
        size: CanvasSize,
    ) -> SparseTileGrid {
        let mut tiles = SparseTileGrid::new();
        let frame = placement.frame(own);
        let onto = placement.onto_canvas(own);
        let Some(back) = back_to_pixels(onto, own, pixels) else {
            return tiles;
        };
        let made: Vec<(TileCoord, _)> = tiles_under(frame, size.width, size.height)
            .into_iter()
            .map(|coord| (coord, Arc::new(self.tile_pool.acquire_uninitialized(device))))
            .collect();
        let landing: Vec<Landing> = made
            .iter()
            .map(|(coord, tile)| Landing {
                coord: *coord,
                base: None,
                onto: tile,
            })
            .collect();
        self.transform_pipeline.draw(device, queue, pixels, back, &landing);
        for (coord, tile) in made {
            tiles.insert(coord, tile);
        }
        tiles
    }
}

/// What a transform of an image or text begins with.
fn placing_params(placement: &Placement) -> TransformParams {
    TransformParams {
        tx: 0.0,
        ty: 0.0,
        scale_x: placement.scale.x,
        scale_y: placement.scale.y,
        rotation: placement.rotation,
        skew: placement.skew,
    }
}
