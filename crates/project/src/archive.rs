//! The `.laminis` document: a ZIP archive with every layer and its pixels.
//!
//! - `manifest.json`: size, resolution, how colors are mixed and stored,
//!   background, and the layers with their attributes and hierarchy.
//! - `tiles/layer_<id>/tile_<tx>_<ty>.<precision>`: the pixels of each occupied
//!   `256 × 256` tile exactly as stored: premultiplied, 8-bit sRGB-encoded or
//!   16-bit float in the document's blend space (`laminis_color::PixelFormat`).
//! - `tiles/layer_<id>/mask_<tx>_<ty>.<precision>`: the tiles of a layer's mask, stored alike;
//!   their alpha is how much is hidden.
//! - `thumbnail.png`: the flattened picture, sRGB.
//!
//! Format 4 added masks; format 3 is read as one without. Any other is refused.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;

use laminis_canvas::layer::{Layer, LayerMask, LayerPart};
use laminis_canvas::{Canvas, CanvasBackground, SparseTileGrid, TileCoord, tile::tile_byte_size};
use laminis_color::{BlendMode, BlendSpace, PixelFormat, Precision};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::ProjectError;
use crate::image_export::{ImageExportOptions, export_canvas_to_png};

pub const FORMAT_VERSION: u32 = 4;
/// The oldest format that is still read.
const OLDEST_FORMAT: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LayerMeta {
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<MaskMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MaskMeta {
    pub enabled: bool,
    /// Coordinates `[tx, ty]` of the tiles that hide something.
    pub tile_coords: Vec<[u32; 2]>,
}

impl LayerMeta {
    /// The tiles of the layer and its mask, each with its name within the archive.
    fn tile_entries<'a>(
        &'a self,
        ext: &'a str,
    ) -> impl Iterator<Item = (TileKey, String)> + 'a {
        let masks = self.mask.iter().flat_map(|mask| &mask.tile_coords);
        let pixels = self.tile_coords.iter().map(|at| (LayerPart::Pixels, at));
        let id = self.id;
        pixels
            .chain(masks.map(|at| (LayerPart::Mask, at)))
            .map(move |(part, &[tx, ty])| {
                let kind = match part {
                    LayerPart::Pixels => "tile",
                    LayerPart::Mask => "mask",
                };
                let entry = format!("tiles/layer_{id}/{kind}_{tx}_{ty}.{ext}");
                ((id, part, tx, ty), entry)
            })
    }
}

/// Which tile: `(layer id, part, tx, ty)`.
pub type TileKey = (u32, LayerPart, u32, u32);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub format_version: u32,
    pub app_version: String,
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    /// The space colors are mixed in: `srgb` or `linear`.
    pub blend_space: String,
    /// How channels are stored: `u8` or `f16`.
    pub precision: String,
    pub background: String,
    pub active_layer_idx: usize,
    pub next_layer_id: u32,
    pub layers: Vec<LayerMeta>,
}

#[derive(Debug, Clone)]
pub struct Archive {
    pub manifest: Manifest,
    /// The stored bytes of each tile.
    pub tiles: HashMap<TileKey, Vec<u8>>,
    pub thumbnail_png: Option<Vec<u8>>,
}

impl Manifest {
    pub fn pixel_format(&self) -> Result<PixelFormat, ProjectError> {
        let unknown = |what: &str, tag: &str| {
            ProjectError::InvalidProject(format!("unknown {what} `{tag}`"))
        };
        Ok(PixelFormat::new(
            BlendSpace::from_tag(&self.blend_space)
                .ok_or_else(|| unknown("blend_space", &self.blend_space))?,
            Precision::from_tag(&self.precision)
                .ok_or_else(|| unknown("precision", &self.precision))?,
        ))
    }
}

impl Archive {
    /// Captures a live GPU `Canvas` into a `Archive`.
    pub fn from_canvas(
        canvas: &mut Canvas,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Self {
        let mut layers_meta = Vec::with_capacity(canvas.layers.len());
        let mut tiles = HashMap::new();

        for layer in &canvas.layers {
            let mut store = |part, grid: &SparseTileGrid| {
                let mut coords: Vec<TileCoord> = grid.coords().collect();
                coords.sort_unstable();
                coords.retain(|&coord| {
                    let raw = grid.get_slot(coord).map(|slot| canvas.read_slot_raw(device, queue, slot));
                    raw.is_some_and(|raw| {
                        tiles.insert((layer.id, part, coord.tx, coord.ty), raw);
                        true
                    })
                });
                coords.iter().map(|coord| [coord.tx, coord.ty]).collect::<Vec<_>>()
            };
            let tile_coords = store(LayerPart::Pixels, &layer.tiles);
            let mask = layer.mask.as_ref().map(|mask| MaskMeta {
                enabled: mask.enabled,
                tile_coords: store(LayerPart::Mask, &mask.tiles),
            });

            layers_meta.push(LayerMeta {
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
                tile_coords,
                mask,
            });
        }

        let preview_rgba = canvas.export_preview_pixels(device, queue);
        let thumbnail_png = export_canvas_to_png(
            &preview_rgba,
            canvas.width,
            canvas.height,
            &ImageExportOptions::new(canvas.pixel_format().blend_space),
        )
        .ok();

        let manifest = Manifest {
            format_version: FORMAT_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            width: canvas.width,
            height: canvas.height,
            dpi: canvas.dpi,
            blend_space: canvas.pixel_format().blend_space.tag().to_string(),
            precision: canvas.pixel_format().precision.tag().to_string(),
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

    /// Writes this archive to any `Write + Seek` stream.
    pub fn save_to_writer<W: Write + Seek>(&self, writer: W) -> Result<(), ProjectError> {
        let mut zip = ZipWriter::new(writer);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        // 1. manifest.json
        zip.start_file("manifest.json", opts)?;
        let manifest_bytes = serde_json::to_vec_pretty(&self.manifest)?;
        zip.write_all(&manifest_bytes)?;

        // 2. Sparse tile payloads
        let ext = &self.manifest.precision;
        for layer in &self.manifest.layers {
            for (key, entry) in layer.tile_entries(ext) {
                if let Some(raw) = self.tiles.get(&key) {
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

    /// Atomically writes this archive to `path` via a temporary sibling file + rename,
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

    /// Reads an archive from any `Read + Seek` stream.
    pub fn load_from_reader<R: Read + Seek>(reader: R) -> Result<Self, ProjectError> {
        let mut archive = ZipArchive::new(reader)?;
        // The version first: another one may have other fields.
        let json: serde_json::Value = {
            let file = archive
                .by_name("manifest.json")
                .map_err(|_| ProjectError::InvalidProject("Missing manifest.json".into()))?;
            serde_json::from_reader(file)?
        };
        let version = &json["format_version"];
        let readable = u64::from(OLDEST_FORMAT)..=u64::from(FORMAT_VERSION);
        if !version.as_u64().is_some_and(|version| readable.contains(&version)) {
            return Err(ProjectError::InvalidProject(format!(
                "unsupported .laminis format {version}"
            )));
        }
        let manifest: Manifest = serde_json::from_value(json)?;

        let mut tiles = HashMap::new();
        let size = tile_byte_size(manifest.pixel_format()?);
        let ext = &manifest.precision;
        for layer in &manifest.layers {
            for (key, entry) in layer.tile_entries(ext) {
                let mut buf = Vec::new();
                archive.by_name(&entry)?.read_to_end(&mut buf)?;
                if buf.len() != size {
                    return Err(ProjectError::InvalidProject(format!("damaged tile {entry}")));
                }
                tiles.insert(key, buf);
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

    /// Restores this archive losslessly into a live GPU `Canvas`.
    pub fn restore_into_canvas(
        &self,
        canvas: &mut Canvas,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), ProjectError> {
        // Everything that can be wrong, before the canvas is touched
        let pixel_format = self.manifest.pixel_format()?;
        let blend_modes = self
            .manifest
            .layers
            .iter()
            .map(|meta| {
                BlendMode::from_name(&meta.blend_mode).ok_or_else(|| {
                    let name = &meta.blend_mode;
                    ProjectError::InvalidProject(format!("unknown blend mode `{name}`"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bg = background_from_tag(&self.manifest.background);
        canvas.reset_document(
            device,
            queue,
            self.manifest.width,
            self.manifest.height,
            self.manifest.dpi,
            bg,
            pixel_format,
        );

        if self.manifest.layers.is_empty() {
            return Ok(());
        }

        canvas.layers.clear();
        let mut max_id = 0u32;
        for (meta, blend_mode) in self.manifest.layers.iter().zip(blend_modes) {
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
            layer.blend_mode = blend_mode;
            layer.alpha_lock = meta.alpha_lock;
            layer.clip_to_below = meta.clip_to_below;
            layer.reference = meta.reference;
            layer.locked = meta.locked;
            layer.mask = meta.mask.as_ref().map(|mask| LayerMask {
                tiles: SparseTileGrid::new(),
                enabled: mask.enabled,
            });
            canvas.layers.push(layer);
        }

        for (li, meta) in self.manifest.layers.iter().enumerate() {
            if meta.is_folder {
                continue;
            }
            for ((id, part, tx, ty), _) in meta.tile_entries(&self.manifest.precision) {
                if let Some(raw) = self.tiles.get(&(id, part, tx, ty)) {
                    let coord = TileCoord::new(tx, ty);
                    canvas.write_tile_raw(device, queue, li, part, coord, raw);
                }
            }
        }

        canvas.next_layer_id = self.manifest.next_layer_id.max(max_id + 1);
        canvas.active_layer_idx = self
            .manifest
            .active_layer_idx
            .min(canvas.layers.len().saturating_sub(1));
        canvas.mark_all_occupied_dirty();
        Ok(())
    }
}

/// Saves a live GPU `Canvas` to `path` as an `.laminis` file, atomically.
pub fn save_canvas<P: AsRef<Path>>(
    canvas: &mut Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: P,
) -> Result<(), ProjectError> {
    let archive = Archive::from_canvas(canvas, device, queue);
    archive.save_to_file_atomic(path)
}

/// Opens a `.laminis` file into `canvas`.
pub fn load_canvas<P: AsRef<Path>>(
    canvas: &mut Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: P,
) -> Result<(), ProjectError> {
    let file = File::open(path)?;
    Archive::load_from_reader(BufReader::new(file))?.restore_into_canvas(canvas, device, queue)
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
    fn an_archive_comes_back_as_it_was() {
        let mut tiles = HashMap::new();
        let fake_tile = vec![0x3Cu8; tile_byte_size(PixelFormat::new(BlendSpace::Linear, Precision::F16))]; // synthetic payload
        tiles.insert((2, LayerPart::Mask, 1, 0), fake_tile.clone());

        let archive = Archive {
            manifest: Manifest {
                format_version: FORMAT_VERSION,
                app_version: "0.1.0".into(),
                width: 2048,
                height: 2048,
                dpi: 350,
                blend_space: "linear".into(),
                precision: "f16".into(),
                background: "checker".into(),
                active_layer_idx: 1,
                next_layer_id: 11,
                layers: vec![
                    LayerMeta {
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
                        mask: None,
                    },
                    LayerMeta {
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
                        tile_coords: vec![],
                        mask: Some(MaskMeta {
                            enabled: true,
                            tile_coords: vec![[1, 0]],
                        }),
                    },
                    LayerMeta {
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
                        mask: None,
                    },
                ],
            },
            tiles,
            thumbnail_png: Some(vec![137, 80, 78, 71]),
        };

        let mut buf = Vec::new();
        archive.save_to_writer(Cursor::new(&mut buf)).expect("save");

        let loaded = Archive::load_from_reader(Cursor::new(buf)).expect("load");
        assert_eq!(loaded.manifest, archive.manifest);
        assert_eq!(loaded.tiles.get(&(2, LayerPart::Mask, 1, 0)), Some(&fake_tile));
        assert_eq!(loaded.thumbnail_png, Some(vec![137, 80, 78, 71]));
    }
}
