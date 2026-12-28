//! Masks of layers: making, editing and applying them.

use std::sync::Arc;

use crate::canvas::Canvas;
use crate::history::{HistoryEntry, MaskChange, TileChange};
use crate::layer::{LayerMask, LayerPart, is_effectively_locked};
use crate::tile::{SparseTileGrid, TILE_PIXELS, TileCoord, TileSlot};

const HIDDEN: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

impl Canvas {
    /// Whether painting changes the mask of the active layer rather than its pixels.
    pub fn is_editing_mask(&self) -> bool {
        self.layers
            .get(self.active_layer_idx)
            .is_some_and(|layer| layer.mask.is_some() && self.mask_edited == Some(layer.id))
    }

    /// Chooses what of the active layer painting changes. It is its pixels again once another
    /// layer's mask is edited.
    pub fn edit_part(&mut self, part: LayerPart) {
        let layer = self.active_layer();
        self.mask_edited = match part {
            LayerPart::Mask if layer.mask.is_some() => Some(layer.id),
            _ => None,
        };
    }

    /// Gives the active layer a mask, and edits it. It hides what is outside the selection, or
    /// nothing if there is none.
    pub fn add_mask(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let idx = self.active_layer_idx;
        if self.layers[idx].mask.is_some() || is_effectively_locked(&self.layers, idx) {
            return false;
        }
        let mut tiles = SparseTileGrid::new();
        if self.selection.active {
            for coord in self.grid_coords() {
                let mut pixels = vec![[0.0; 4]; TILE_PIXELS];
                for (at, x, y) in self.tile_area(coord) {
                    pixels[at][3] = 1.0 - f32::from(self.selection.value_at(x, y)) / 255.0;
                }
                if pixels.iter().any(|p| p[3] > 0.0) {
                    let tile = self.tile_pool.acquire_uninitialized(device);
                    tile.upload(queue, self.pixel_format, &self.pixel_format.encode(&pixels));
                    tiles.insert(coord, Arc::new(tile));
                }
            }
        }
        let mask = LayerMask {
            tiles,
            enabled: true,
        };
        self.replace_mask(Some(mask), None);
        self.edit_part(LayerPart::Mask);
        true
    }

    /// Takes the mask off the active layer; everything shows again.
    pub fn remove_mask(&mut self) -> bool {
        let idx = self.active_layer_idx;
        if self.layers[idx].mask.is_none() || is_effectively_locked(&self.layers, idx) {
            return false;
        }
        self.replace_mask(None, None);
        true
    }

    /// Takes the mask off the active layer together with what it hides. Only a raster layer can
    /// lose a part of itself.
    pub fn apply_mask(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let idx = self.active_layer_idx;
        let layer = &self.layers[idx];
        if layer.mask.is_none() || !layer.is_raster() || is_effectively_locked(&self.layers, idx) {
            return false;
        }
        let coords: Vec<TileCoord> = layer
            .hiding()
            .into_iter()
            .flat_map(|hiding| hiding.coords())
            .collect();
        let tiles = TileChange {
            layer_id: layer.id,
            part: LayerPart::Pixels,
            tiles: layer.tiles.snapshot_tiles(&coords),
        };
        self.bake_mask(idx, device, queue);
        self.replace_mask(None, Some(tiles));
        true
    }

    /// Turns the mask of a layer on or off.
    pub fn toggle_mask_enabled(&mut self, index: usize) -> bool {
        let Some(mask) = self.layers.get_mut(index).and_then(|l| l.mask.as_mut()) else {
            return false;
        };
        mask.enabled = !mask.enabled;
        self.mark_all_occupied_dirty();
        true
    }

    /// Hides all of the active layer.
    pub(crate) fn hide_all(&mut self) -> bool {
        let coords = self.grid_coords();
        let layer = &mut self.layers[self.active_layer_idx];
        let layer_id = layer.id;
        let Some(grid) = layer.grid_mut(LayerPart::Mask) else {
            return false;
        };
        let hidden = coords.iter().map(|&c| (c, Some(TileSlot::Solid(HIDDEN))));
        let before = grid.swap_tiles(hidden.collect());
        self.history
            .push_tiles(layer_id, LayerPart::Mask, before, &mut self.tile_pool);
        self.dirty_tiles.extend(coords);
        true
    }

    /// Makes what the mask of a layer hides transparent. The mask stays, and nothing is recorded.
    pub(crate) fn bake_mask(&mut self, idx: usize, device: &wgpu::Device, queue: &wgpu::Queue) {
        let layer = &self.layers[idx];
        let Some(hiding) = layer.hiding() else {
            return;
        };
        let coords: Vec<TileCoord> = hiding.coords().filter(|&c| layer.tiles.contains(c)).collect();
        for coord in coords {
            let pixels = self.shown_tile_pixels(device, queue, idx, coord);
            self.put_layer_tile(device, queue, idx, LayerPart::Pixels, coord, &pixels);
        }
    }

    /// Changes the mask of the active layer, as one undo step with `tiles`.
    fn replace_mask(&mut self, mask: Option<LayerMask>, tiles: Option<TileChange>) {
        let layer = &mut self.layers[self.active_layer_idx];
        let change = MaskChange {
            layer_id: layer.id,
            mask: std::mem::replace(&mut layer.mask, mask),
        };
        self.record(HistoryEntry {
            mask: Some(change),
            tiles,
            ..Default::default()
        });
        self.mark_all_occupied_dirty();
    }
}
