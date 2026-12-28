//! Layer kinds and their attributes, in sparse tiles, and 14 W3C blend modes.

use std::sync::Arc;

use glam::Vec2;
use laminis_color::BlendMode;

use crate::image::{EmbeddedImage, Placement};
use crate::text::SetText;
use crate::tile::{SparseTileGrid, TilePool};

/// What a layer is.
///
/// Only a raster layer is its tiles. The tiles of any other but a folder show what the kind says,
/// and are made anew whenever that or the canvas's size changes: they are not painted on.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerKind {
    Raster,
    Folder { expanded: bool },
    /// One color everywhere, straight sRGB.
    Fill { color: [f32; 4] },
    /// An image that is part of the document.
    Image {
        image: Arc<EmbeddedImage>,
        placement: Placement,
    },
    Text {
        text: Arc<SetText>,
        placement: Placement,
    },
}

impl LayerKind {
    /// Where it is, for one that is somewhere.
    pub fn placement(&self) -> Option<&Placement> {
        match self {
            Self::Image { placement, .. } | Self::Text { placement, .. } => Some(placement),
            Self::Raster | Self::Folder { .. } | Self::Fill { .. } => None,
        }
    }

    pub(crate) fn placement_mut(&mut self) -> Option<&mut Placement> {
        match self {
            Self::Image { placement, .. } | Self::Text { placement, .. } => Some(placement),
            Self::Raster | Self::Folder { .. } | Self::Fill { .. } => None,
        }
    }

    /// The same somewhere else. Text that is made larger evenly has larger characters instead.
    pub(crate) fn placed(mut self, at: Placement) -> Self {
        if let Some(placement) = self.placement_mut() {
            *placement = at;
        }
        if let Self::Text { text, placement } = &self
            && let Some((text, placement)) = text.sized(placement)
        {
            return Self::Text { text: text.into(), placement };
        }
        self
    }

    /// How large it is without its placement.
    pub fn own_size(&self) -> Option<Vec2> {
        match self {
            Self::Image { image, .. } => Some(image.size()),
            Self::Text { text, .. } => Some(text.size()),
            Self::Raster | Self::Folder { .. } | Self::Fill { .. } => None,
        }
    }
}

impl Default for LayerKind {
    fn default() -> Self {
        Self::Raster
    }
}

/// What hides parts of a layer without changing it.
#[derive(Clone)]
pub struct LayerMask {
    /// How much is hidden: the alpha of black. Where there is no tile, the layer shows.
    pub tiles: SparseTileGrid,
    /// A mask that is off hides nothing.
    pub enabled: bool,
}

/// Which pixels of a layer are meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LayerPart {
    /// What it shows.
    #[default]
    Pixels,
    /// Its [`LayerMask`].
    Mask,
}

/// Lightweight snapshot of layer properties for UI models.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMetadata {
    pub id: u32,
    pub name: String,
    pub kind: LayerKind,
    pub parent_id: Option<u32>,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub alpha_lock: bool,
    pub clip_to_below: bool,
    pub reference: bool,
    pub locked: bool,
    /// Whether there is a mask, and if so whether it is on.
    pub mask_enabled: Option<bool>,
}

/// A single layer of any kind, backed by sparse `256 × 256` GPU tiles.
///
/// Unpainted tiles and folder nodes occupy zero GPU memory.
#[derive(Clone)]
pub struct Layer {
    pub id: u32,
    pub name: String,
    pub kind: LayerKind,
    /// Optional ID of the parent folder (`LayerKind::Folder`).
    pub parent_id: Option<u32>,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    /// Lock transparent pixels (Source-Atop compositing when painting).
    pub alpha_lock: bool,
    /// Clip alpha to the nearest non-clipped base layer immediately below.
    pub clip_to_below: bool,
    /// Mark this layer as a flood-fill / selection reference layer.
    pub reference: bool,
    /// Prevent painting, erasing, or clearing this layer.
    pub locked: bool,
    pub tiles: SparseTileGrid,
    /// Only a raster layer has one: a folder is not composited as a whole.
    pub mask: Option<LayerMask>,
}

impl Layer {
    /// Creates an empty sparse raster layer (allocates zero GPU tiles initially).
    pub fn new(id: u32, name: String) -> Self {
        Self {
            id,
            name,
            kind: LayerKind::Raster,
            parent_id: None,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            alpha_lock: false,
            clip_to_below: false,
            reference: false,
            locked: false,
            tiles: SparseTileGrid::new(),
            mask: None,
        }
    }

    /// Creates a new organizational layer folder (expanded by default).
    pub fn new_folder(id: u32, name: String) -> Self {
        Self {
            kind: LayerKind::Folder { expanded: true },
            ..Self::new(id, name)
        }
    }

    pub fn is_folder(&self) -> bool {
        matches!(self.kind, LayerKind::Folder { .. })
    }

    /// Whether its pixels can be painted on.
    pub fn is_raster(&self) -> bool {
        matches!(self.kind, LayerKind::Raster)
    }

    pub fn is_expanded(&self) -> bool {
        matches!(self.kind, LayerKind::Folder { expanded: true })
    }

    pub fn set_expanded(&mut self, exp: bool) {
        if let LayerKind::Folder { expanded } = &mut self.kind {
            *expanded = exp;
        }
    }

    /// Clears all pixels of this layer, returning uniquely owned tiles to `pool`.
    pub fn clear(&mut self, pool: &mut TilePool) {
        self.tiles.clear_into_pool(pool);
    }

    /// The end of the layer: returns the tiles it alone owned to `pool`.
    pub fn release(mut self, pool: &mut TilePool) {
        for part in [LayerPart::Pixels, LayerPart::Mask] {
            if let Some(grid) = self.grid_mut(part) {
                grid.clear_into_pool(pool);
            }
        }
    }

    pub fn grid(&self, part: LayerPart) -> Option<&SparseTileGrid> {
        match part {
            LayerPart::Pixels => Some(&self.tiles),
            LayerPart::Mask => self.mask.as_ref().map(|mask| &mask.tiles),
        }
    }

    pub fn grid_mut(&mut self, part: LayerPart) -> Option<&mut SparseTileGrid> {
        match part {
            LayerPart::Pixels => Some(&mut self.tiles),
            LayerPart::Mask => self.mask.as_mut().map(|mask| &mut mask.tiles),
        }
    }

    /// The tiles of its mask, if that hides anything.
    pub fn hiding(&self) -> Option<&SparseTileGrid> {
        self.mask
            .as_ref()
            .filter(|mask| mask.enabled && !mask.tiles.is_empty())
            .map(|mask| &mask.tiles)
    }

    pub fn metadata(&self) -> LayerMetadata {
        LayerMetadata {
            id: self.id,
            name: self.name.clone(),
            kind: self.kind.clone(),
            parent_id: self.parent_id,
            visible: self.visible,
            opacity: self.opacity,
            blend_mode: self.blend_mode,
            alpha_lock: self.alpha_lock,
            clip_to_below: self.clip_to_below,
            reference: self.reference,
            locked: self.locked,
            mask_enabled: self.mask.as_ref().map(|mask| mask.enabled),
        }
    }
}

/// Computes effective visibility (layer + all ancestor folders must be visible).
pub fn effective_visibility(layers: &[Layer], index: usize) -> bool {
    let Some(layer) = layers.get(index) else {
        return false;
    };
    if !layer.visible {
        return false;
    }
    let mut cur_parent = layer.parent_id;
    let mut guard = 0;
    while let Some(pid) = cur_parent {
        if guard > 32 {
            break;
        }
        guard += 1;
        let Some(parent) = layers.iter().find(|l| l.id == pid) else {
            break;
        };
        if !parent.visible {
            return false;
        }
        cur_parent = parent.parent_id;
    }
    true
}

/// Computes effective opacity (product of layer and all ancestor folder opacities).
pub fn effective_opacity(layers: &[Layer], index: usize) -> f32 {
    let Some(layer) = layers.get(index) else {
        return 0.0;
    };
    let mut op = layer.opacity;
    let mut cur_parent = layer.parent_id;
    let mut guard = 0;
    while let Some(pid) = cur_parent {
        if guard > 32 {
            break;
        }
        guard += 1;
        let Some(parent) = layers.iter().find(|l| l.id == pid) else {
            break;
        };
        op *= parent.opacity;
        cur_parent = parent.parent_id;
    }
    op.clamp(0.0, 1.0)
}

/// Returns true if nothing about the layer's looks can be changed (is a folder, is locked, or has a
/// locked ancestor).
pub fn is_effectively_locked(layers: &[Layer], index: usize) -> bool {
    let Some(layer) = layers.get(index) else {
        return true;
    };
    if layer.is_folder() || layer.locked {
        return true;
    }
    let mut cur_parent = layer.parent_id;
    let mut guard = 0;
    while let Some(pid) = cur_parent {
        if guard > 32 {
            break;
        }
        guard += 1;
        let Some(parent) = layers.iter().find(|l| l.id == pid) else {
            break;
        };
        if parent.locked {
            return true;
        }
        cur_parent = parent.parent_id;
    }
    false
}

/// Computes folder nesting depth for UI indentation (`0` = root level).
pub fn layer_depth(layers: &[Layer], index: usize) -> usize {
    let Some(layer) = layers.get(index) else {
        return 0;
    };
    let mut depth = 0;
    let mut cur_parent = layer.parent_id;
    while let Some(pid) = cur_parent {
        if depth >= 16 {
            break;
        }
        depth += 1;
        cur_parent = layers.iter().find(|l| l.id == pid).and_then(|l| l.parent_id);
    }
    depth
}

/// Returns true if any ancestor folder of `index` is collapsed (hidden in UI tree).
pub fn is_hidden_by_collapsed_ancestor(layers: &[Layer], index: usize) -> bool {
    let Some(layer) = layers.get(index) else {
        return false;
    };
    let mut cur_parent = layer.parent_id;
    let mut guard = 0;
    while let Some(pid) = cur_parent {
        if guard > 32 {
            break;
        }
        guard += 1;
        let Some(parent) = layers.iter().find(|l| l.id == pid) else {
            break;
        };
        if !parent.is_expanded() {
            return true;
        }
        cur_parent = parent.parent_id;
    }
    false
}

/// Finds the stack index of the clipping base raster layer below `index` if `layers[index].clip_to_below`.
pub fn find_clip_base_index(layers: &[Layer], index: usize) -> Option<usize> {
    let layer = layers.get(index)?;
    if !layer.clip_to_below || layer.is_folder() {
        return None;
    }
    let parent_id = layer.parent_id;
    let mut i = index;
    while i > 0 {
        i -= 1;
        let cand = &layers[i];
        if cand.parent_id != parent_id {
            return None;
        }
        if cand.is_folder() {
            continue;
        }
        if !cand.clip_to_below {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_folder_visibility_opacity_and_clipping_helpers() {
        let mut base = Layer::new(1, "Base".into());
        base.parent_id = Some(10);
        let mut shade = Layer::new(2, "Shade".into());
        shade.parent_id = Some(10);
        shade.clip_to_below = true;
        shade.opacity = 0.5;
        let mut folder = Layer::new_folder(10, "Character".into());
        folder.opacity = 0.8;

        let layers = vec![base, shade, folder];
        assert!(effective_visibility(&layers, 1));
        assert!((effective_opacity(&layers, 1) - 0.4).abs() < 1e-5);
        assert_eq!(layer_depth(&layers, 1), 1);
        assert_eq!(find_clip_base_index(&layers, 1), Some(0));
        assert_eq!(find_clip_base_index(&layers, 0), None);
        assert!(is_effectively_locked(&layers, 2)); // folder cannot be painted
        assert!(!is_effectively_locked(&layers, 1));
    }
}
