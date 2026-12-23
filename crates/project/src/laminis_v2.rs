//! `.laminis` v2 lossless 16-bit (`Rgba16Float`) compressed sparse-tile project archive.
//!
//! Archive layout (ZIP + Deflate):
//! - `manifest.json`: Canvas dimensions, DPI, background, active layer, and full hierarchical layer metadata
//!   (folders, parent links, clipping masks, alpha lock, reference flag, edit lock, 14 blend modes).
//! - `tiles/layer_<id>/tile_<tx>_<ty>.f16`: Raw `256 × 256 × 8` bytes of linear premultiplied `Rgba16Float`
//!   tile data (stored only for occupied sparse tiles).
//! - `thumbnail.png`: Flattened sRGB PNG preview.
//!
//! Includes transparent backward-compatible fallback loading for v1 `.laminis` archives.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;

use laminis_canvas::layer::{BlendMode, Layer};
use laminis_canvas::{Canvas, CanvasBackground, CanvasColorDepth, TileCoord};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::ProjectError;
use crate::image_export::{ImageExportOptions, export_canvas_to_png};
use crate::laminis_proj;
use crate::ora;

pub const LAMINIS_V2_FORMAT_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct V2LayerMeta {
    pub id: u32,
    pub name: String,
    pub is_folder: bool,
    pub expanded: bool,
    pub parent_id: Option<u32>,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: String,
    pub alpha_lock: bool,
    pub clip_to_below: bool,
    pub reference: bool,
    pub locked: bool,
    /// Coordinates `[tx, ty]` of occupied sparse `256 × 256` tiles for this layer.
    pub tile_coords: Vec<[u32; 2]>,
}

fn default_color_depth() -> String {
    CanvasColorDepth::Rgba16Float.tag().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct V2Manifest {
    pub format_version: u32,
    pub app_version: String,
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    #[serde(default = "default_color_depth")]
    pub color_depth: String,
    pub background: String,
    pub active_layer_idx: usize,
    pub next_layer_id: u32,
    pub layers: Vec<V2LayerMeta>,
}

#[derive(Debug, Clone)]
pub struct LaminisV2Archive {
    pub manifest: V2Manifest,
    /// Map `(layer_id, tx, ty) -> raw Rgba16Float bytes`.
    pub tiles: HashMap<(u32, u32, u32), Vec<u8>>,
    pub thumbnail_png: Option<Vec<u8>>,
}

impl LaminisV2Archive {
    /// Captures a live GPU `Canvas` into a lossless 16-bit `LaminisV2Archive`.
    pub fn from_canvas(
        canvas: &mut Canvas,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Self {
        let mut layers_meta = Vec::with_capacity(canvas.layers.len());
        let mut tiles = HashMap::new();

        for layer in &canvas.layers {
            let mut coords: Vec<TileCoord> = layer.tiles.coords().collect();
            coords.sort_unstable();

            let mut coord_pairs = Vec::with_capacity(coords.len());
            for coord in coords {
                if let Some(slot) = layer.tiles.get_slot(coord) {
                    let raw = canvas.read_slot_raw(device, queue, slot);
                    tiles.insert((layer.id, coord.tx, coord.ty), raw);
                    coord_pairs.push([coord.tx, coord.ty]);
                }
            }

            layers_meta.push(V2LayerMeta {
                id: layer.id,
                name: layer.name.clone(),
                is_folder: layer.is_folder(),
                expanded: layer.is_expanded(),
                parent_id: layer.parent_id,
                visible: layer.visible,
                opacity: layer.opacity,
                blend_mode: layer.blend_mode.name().to_string(),
                alpha_lock: layer.alpha_lock,
                clip_to_below: layer.clip_to_below,
                reference: layer.reference,
                locked: layer.locked,
                tile_coords: coord_pairs,
            });
        }

        let preview_rgba = canvas.export_preview_pixels(device, queue);
        let thumbnail_png = export_canvas_to_png(
            &preview_rgba,
            canvas.width,
            canvas.height,
            &ImageExportOptions::default(),
        )
        .ok();

        let manifest = V2Manifest {
            format_version: LAMINIS_V2_FORMAT_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            width: canvas.width,
            height: canvas.height,
            dpi: canvas.dpi,
            color_depth: canvas.color_depth.tag().to_string(),
            background: background_to_tag(canvas.background).to_string(),
            active_layer_idx: canvas.active_layer_idx,
            next_layer_id: canvas.next_layer_id,
            layers: layers_meta,
        };

        Self {
            manifest,
            tiles,
            thumbnail_png,
        }
    }

    /// Writes this v2 archive to any `Write + Seek` stream.
    pub fn save_to_writer<W: Write + Seek>(&self, writer: W) -> Result<(), ProjectError> {
        let mut zip = ZipWriter::new(writer);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        // 1. manifest.json
        zip.start_file("manifest.json", opts)?;
        let manifest_bytes = serde_json::to_vec_pretty(&self.manifest)?;
        zip.write_all(&manifest_bytes)?;

        // 2. Sparse tile payloads
        let ext = if self.manifest.color_depth == "rgba8" {
            "u8"
        } else {
            "f16"
        };
        for layer in &self.manifest.layers {
            for &[tx, ty] in &layer.tile_coords {
                if let Some(raw) = self.tiles.get(&(layer.id, tx, ty)) {
                    let entry = format!("tiles/layer_{}/tile_{}_{}.{}", layer.id, tx, ty, ext);
                    zip.start_file(entry, opts)?;
                    zip.write_all(raw)?;
                }
            }
        }

        // 3. thumbnail.png
        if let Some(ref thumb) = self.thumbnail_png {
            zip.start_file("thumbnail.png", opts)?;
            zip.write_all(thumb)?;
        }

        zip.finish()?;
        Ok(())
    }

    /// Atomically writes this v2 archive to `path` via a temporary sibling file + rename,
    /// protecting existing files and autosave recovery snapshots against mid-write crashes.
    pub fn save_to_file_atomic<P: AsRef<Path>>(&self, path: P) -> Result<(), ProjectError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = path.with_extension("laminis.tmp");
        {
            let file = File::create(&tmp_path)?;
            let writer = BufWriter::new(file);
            self.save_to_writer(writer)?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Reads a v2 archive from any `Read + Seek` stream.
    pub fn load_from_reader<R: Read + Seek>(reader: R) -> Result<Self, ProjectError> {
        let mut archive = ZipArchive::new(reader)?;
        let manifest: V2Manifest = {
            let mut file = archive
                .by_name("manifest.json")
                .map_err(|_| ProjectError::InvalidProject("Missing manifest.json".into()))?;
            serde_json::from_reader(&mut file)?
        };
        if manifest.format_version != LAMINIS_V2_FORMAT_VERSION {
            return Err(ProjectError::InvalidProject(format!(
                "Expected v2 archive, got version {}",
                manifest.format_version
            )));
        }

        let mut tiles = HashMap::new();
        let ext = if manifest.color_depth == "rgba8" {
            "u8"
        } else {
            "f16"
        };
        for layer in &manifest.layers {
            for &[tx, ty] in &layer.tile_coords {
                let entry = format!("tiles/layer_{}/tile_{}_{}.{}", layer.id, tx, ty, ext);
                if let Ok(mut f) = archive.by_name(&entry) {
                    let mut buf = Vec::new();
                    f.read_to_end(&mut buf)?;
                    tiles.insert((layer.id, tx, ty), buf);
                }
            }
        }

        let thumbnail_png = if let Ok(mut f) = archive.by_name("thumbnail.png") {
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            Some(buf)
        } else {
            None
        };

        Ok(Self {
            manifest,
            tiles,
            thumbnail_png,
        })
    }

    /// Restores this v2 archive losslessly into a live GPU `Canvas`.
    pub fn restore_into_canvas(
        &self,
        canvas: &mut Canvas,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let bg = background_from_tag(&self.manifest.background);
        let depth = CanvasColorDepth::from_tag(&self.manifest.color_depth);
        canvas.reset_document_with_depth(
            device,
            queue,
            self.manifest.width,
            self.manifest.height,
            self.manifest.dpi,
            bg,
            depth,
        );

        if self.manifest.layers.is_empty() {
            return;
        }

        canvas.layers.clear();
        let mut max_id = 0u32;
        for meta in &self.manifest.layers {
            max_id = max_id.max(meta.id);
            let mut layer = if meta.is_folder {
                let mut f = Layer::new_folder(meta.id, meta.name.clone());
                f.set_expanded(meta.expanded);
                f
            } else {
                Layer::new(meta.id, meta.name.clone())
            };
            layer.parent_id = meta.parent_id;
            layer.visible = meta.visible;
            layer.opacity = meta.opacity.clamp(0.0, 1.0);
            layer.blend_mode = BlendMode::from_name(&meta.blend_mode);
            layer.alpha_lock = meta.alpha_lock;
            layer.clip_to_below = meta.clip_to_below;
            layer.reference = meta.reference;
            layer.locked = meta.locked;
            canvas.layers.push(layer);
        }

        for (li, meta) in self.manifest.layers.iter().enumerate() {
            if meta.is_folder {
                continue;
            }
            for &[tx, ty] in &meta.tile_coords {
                if let Some(raw) = self.tiles.get(&(meta.id, tx, ty)) {
                    canvas.write_tile_raw(device, queue, li, TileCoord::new(tx, ty), raw);
                }
            }
        }

        canvas.next_layer_id = self.manifest.next_layer_id.max(max_id + 1);
        canvas.active_layer_idx = self
            .manifest
            .active_layer_idx
            .min(canvas.layers.len().saturating_sub(1));
        canvas.mark_all_occupied_dirty();
    }
}

/// Saves a live GPU `Canvas` to `path` as an atomic `.laminis` v2 16-bit archive.
pub fn save_canvas_v2<P: AsRef<Path>>(
    canvas: &mut Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: P,
) -> Result<(), ProjectError> {
    let archive = LaminisV2Archive::from_canvas(canvas, device, queue);
    archive.save_to_file_atomic(path)
}

/// Loads either a `.laminis` v2 (16-bit sparse tiles) OR legacy v1 (`.ora`) project file
/// directly into `canvas`.
pub fn load_canvas_from_laminis<P: AsRef<Path>>(
    canvas: &mut Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: P,
) -> Result<u32, ProjectError> {
    let path = path.as_ref();
    // Peek manifest format_version first
    let version: u32 = {
        let file = File::open(path)?;
        let mut archive = ZipArchive::new(BufReader::new(file))?;
        let mut mf = archive
            .by_name("manifest.json")
            .map_err(|_| ProjectError::InvalidProject("Missing manifest.json".into()))?;
        let val: serde_json::Value = serde_json::from_reader(&mut mf)?;
        val.get("format_version")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32
    };

    if version >= 2 {
        let file = File::open(path)?;
        let v2 = LaminisV2Archive::load_from_reader(BufReader::new(file))?;
        v2.restore_into_canvas(canvas, device, queue);
        Ok(version)
    } else {
        let v1 = laminis_proj::load_project_from_file(path)?;
        canvas.reset_document(
            device,
            queue,
            v1.canvas_doc.width,
            v1.canvas_doc.height,
            350,
            CanvasBackground::White,
        );
        ora::load_ora_into_canvas(canvas, &v1.canvas_doc, device, queue);
        canvas.active_layer_idx = v1
            .manifest
            .canvas
            .active_layer_idx
            .min(canvas.layers.len().saturating_sub(1));
        canvas.mark_all_occupied_dirty();
        Ok(1)
    }
}

pub fn background_to_tag(bg: CanvasBackground) -> &'static str {
    match bg {
        CanvasBackground::White => "white",
        CanvasBackground::Checkerboard => "checker",
        CanvasBackground::Solid(_) => "dark",
    }
}

pub fn background_from_tag(tag: &str) -> CanvasBackground {
    match tag {
        "checker" | "Checker" => CanvasBackground::Checkerboard,
        "dark" | "Dark" => CanvasBackground::Solid([0.16, 0.16, 0.18, 1.0]),
        _ => CanvasBackground::White,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn v2_archive_preserves_folders_attributes_and_16bit_tiles() {
        let mut tiles = HashMap::new();
        let fake_tile = vec![0x3Cu8; 1024]; // synthetic payload
        tiles.insert((2, 1, 0), fake_tile.clone());

        let archive = LaminisV2Archive {
            manifest: V2Manifest {
                format_version: LAMINIS_V2_FORMAT_VERSION,
                app_version: "0.1.0".into(),
                width: 2048,
                height: 2048,
                dpi: 350,
                color_depth: "rgba16f".into(),
                background: "checker".into(),
                active_layer_idx: 1,
                next_layer_id: 11,
                layers: vec![
                    V2LayerMeta {
                        id: 1,
                        name: "Base".into(),
                        is_folder: false,
                        expanded: false,
                        parent_id: Some(10),
                        visible: true,
                        opacity: 1.0,
                        blend_mode: "Normal".into(),
                        alpha_lock: true,
                        clip_to_below: false,
                        reference: true,
                        locked: false,
                        tile_coords: vec![],
                    },
                    V2LayerMeta {
                        id: 2,
                        name: "Shadow".into(),
                        is_folder: false,
                        expanded: false,
                        parent_id: Some(10),
                        visible: true,
                        opacity: 0.65,
                        blend_mode: "Multiply".into(),
                        alpha_lock: false,
                        clip_to_below: true,
                        reference: false,
                        locked: false,
                        tile_coords: vec![[1, 0]],
                    },
                    V2LayerMeta {
                        id: 10,
                        name: "Character".into(),
                        is_folder: true,
                        expanded: true,
                        parent_id: None,
                        visible: true,
                        opacity: 0.9,
                        blend_mode: "Normal".into(),
                        alpha_lock: false,
                        clip_to_below: false,
                        reference: false,
                        locked: true,
                        tile_coords: vec![],
                    },
                ],
            },
            tiles,
            thumbnail_png: Some(vec![137, 80, 78, 71]),
        };

        let mut buf = Vec::new();
        archive.save_to_writer(Cursor::new(&mut buf)).expect("save v2");

        let loaded = LaminisV2Archive::load_from_reader(Cursor::new(buf)).expect("load v2");
        assert_eq!(loaded.manifest, archive.manifest);
        assert_eq!(loaded.tiles.get(&(2, 1, 0)), Some(&fake_tile));
        assert_eq!(loaded.thumbnail_png, Some(vec![137, 80, 78, 71]));
    }
}
