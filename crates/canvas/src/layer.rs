//! Sparse-tile raster & folder layer definitions, attributes, and 14 W3C blend modes.

use crate::tile::{SparseTileGrid, TilePool};

/// Layer blend modes for GPU linear premultiplied compositing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Add,
    Subtract,
}

impl BlendMode {
    pub const ALL: [BlendMode; 14] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::HardLight,
        BlendMode::SoftLight,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Add,
        BlendMode::Subtract,
    ];

    pub fn to_u32(&self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Overlay => 3,
            Self::Darken => 4,
            Self::Lighten => 5,
            Self::ColorDodge => 6,
            Self::ColorBurn => 7,
            Self::HardLight => 8,
            Self::SoftLight => 9,
            Self::Difference => 10,
            Self::Exclusion => 11,
            Self::Add => 12,
            Self::Subtract => 13,
        }
    }

    pub fn from_u32(val: u32) -> Self {
        match val {
            1 => Self::Multiply,
            2 => Self::Screen,
            3 => Self::Overlay,
            4 => Self::Darken,
            5 => Self::Lighten,
            6 => Self::ColorDodge,
            7 => Self::ColorBurn,
            8 => Self::HardLight,
            9 => Self::SoftLight,
            10 => Self::Difference,
            11 => Self::Exclusion,
            12 => Self::Add,
            13 => Self::Subtract,
            _ => Self::Normal,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Screen => "Screen",
            Self::Overlay => "Overlay",
            Self::Darken => "Darken",
            Self::Lighten => "Lighten",
            Self::ColorDodge => "Color Dodge",
            Self::ColorBurn => "Color Burn",
            Self::HardLight => "Hard Light",
            Self::SoftLight => "Soft Light",
            Self::Difference => "Difference",
            Self::Exclusion => "Exclusion",
            Self::Add => "Add (Glow)",
            Self::Subtract => "Subtract",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "Multiply" => Self::Multiply,
            "Screen" => Self::Screen,
            "Overlay" => Self::Overlay,
            "Darken" => Self::Darken,
            "Lighten" => Self::Lighten,
            "Color Dodge" | "ColorDodge" => Self::ColorDodge,
            "Color Burn" | "ColorBurn" => Self::ColorBurn,
            "Hard Light" | "HardLight" => Self::HardLight,
            "Soft Light" | "SoftLight" => Self::SoftLight,
            "Difference" => Self::Difference,
            "Exclusion" => Self::Exclusion,
            "Add" | "Add (Glow)" => Self::Add,
            "Subtract" => Self::Subtract,
            _ => Self::Normal,
        }
    }

    pub fn next(&self) -> Self {
        let idx = Self::ALL.iter().position(|m| m == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

/// Distinguishes a paintable raster layer from an organizational folder group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Raster,
    Folder { expanded: bool },
}

impl Default for LayerKind {
    fn default() -> Self {
        Self::Raster
    }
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
}

/// A single raster or folder layer backed by sparse `256 × 256` `Rgba16Float` GPU tiles.
///
/// Unpainted tiles and folder nodes occupy zero GPU memory.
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

    pub fn is_expanded(&self) -> bool {
        matches!(self.kind, LayerKind::Folder { expanded: true })
    }

    pub fn set_expanded(&mut self, exp: bool) {
        if let LayerKind::Folder { expanded } = &mut self.kind {
            *expanded = exp;
        }
    }

    /// Clears all tiles in this layer, returning uniquely owned ones to `pool`.
    pub fn clear(&mut self, pool: &mut TilePool) {
        self.tiles.clear_into_pool(pool);
    }

    pub fn metadata(&self) -> LayerMetadata {
        LayerMetadata {
            id: self.id,
            name: self.name.clone(),
            kind: self.kind,
            parent_id: self.parent_id,
            visible: self.visible,
            opacity: self.opacity,
            blend_mode: self.blend_mode,
            alpha_lock: self.alpha_lock,
            clip_to_below: self.clip_to_below,
            reference: self.reference,
            locked: self.locked,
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

/// Returns true if the layer cannot be painted on (is a folder, is locked, or has a locked ancestor).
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
    fn test_blend_mode_roundtrip() {
        assert_eq!(BlendMode::ALL.len(), 14);
        for mode in BlendMode::ALL {
            let s = mode.name();
            assert_eq!(BlendMode::from_name(s), mode);
            let id = mode.to_u32();
            assert_eq!(BlendMode::from_u32(id), mode);
        }
    }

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
