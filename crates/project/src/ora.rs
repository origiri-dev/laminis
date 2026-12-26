use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use image::{ImageBuffer, ImageFormat, Rgba};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::{ProjectError, Result};
use laminis_color::BlendMode;

/// An individual layer in an OpenRaster (.ora) document.
#[derive(Clone, Debug)]
pub struct OraLayer {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub opacity: f32,
    pub visible: bool,
    pub blend_mode: BlendMode,
    /// Uncompressed RGBA8 pixel bytes of length width * height * 4.
    pub rgba_pixels: Vec<u8>,
}

impl OraLayer {
    pub fn new(
        name: impl Into<String>,
        width: u32,
        height: u32,
        blend_mode: BlendMode,
        rgba_pixels: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            x: 0,
            y: 0,
            width,
            height,
            opacity: 1.0,
            visible: true,
            blend_mode,
            rgba_pixels,
        }
    }

    /// Converts OpenRaster SVG composite-op string to Laminis BlendMode.
    pub fn composite_op_to_blend_mode(op: &str) -> BlendMode {
        match op {
            "svg:multiply" => BlendMode::Multiply,
            "svg:screen" => BlendMode::Screen,
            "svg:overlay" => BlendMode::Overlay,
            "svg:darken" => BlendMode::Darken,
            "svg:lighten" => BlendMode::Lighten,
            "svg:color-dodge" => BlendMode::ColorDodge,
            "svg:color-burn" => BlendMode::ColorBurn,
            "svg:hard-light" => BlendMode::HardLight,
            "svg:soft-light" => BlendMode::SoftLight,
            "svg:difference" => BlendMode::Difference,
            "svg:exclusion" => BlendMode::Exclusion,
            "svg:plus" => BlendMode::Add,
            "krita:subtract" | "svg:subtract" => BlendMode::Subtract,
            _ => BlendMode::Normal,
        }
    }

    /// Converts Laminis BlendMode to OpenRaster SVG composite-op string.
    pub fn blend_mode_to_composite_op(mode: BlendMode) -> &'static str {
        match mode {
            BlendMode::Normal => "svg:src-over",
            BlendMode::Multiply => "svg:multiply",
            BlendMode::Screen => "svg:screen",
            BlendMode::Overlay => "svg:overlay",
            BlendMode::Darken => "svg:darken",
            BlendMode::Lighten => "svg:lighten",
            BlendMode::ColorDodge => "svg:color-dodge",
            BlendMode::ColorBurn => "svg:color-burn",
            BlendMode::HardLight => "svg:hard-light",
            BlendMode::SoftLight => "svg:soft-light",
            BlendMode::Difference => "svg:difference",
            BlendMode::Exclusion => "svg:exclusion",
            BlendMode::Add => "svg:plus",
            BlendMode::Subtract => "svg:subtract",
        }
    }
}

/// An OpenRaster (.ora) document containing multiple image layers and metadata.
#[derive(Clone, Debug)]
pub struct OraDocument {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<OraLayer>,
    /// Optional flattened preview image RGBA8.
    pub merged_preview: Option<Vec<u8>>,
}

impl OraDocument {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            layers: Vec::new(),
            merged_preview: None,
        }
    }

    pub fn add_layer(&mut self, layer: OraLayer) {
        self.layers.push(layer);
    }

    /// Saves the document into an OpenRaster (.ora) ZIP archive.
    pub fn save<W: Write + Seek>(&self, writer: W) -> Result<()> {
        let mut zip = ZipWriter::new(writer);

        // 1. mimetype MUST be the first entry, stored uncompressed (Stored)
        let stored_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        zip.start_file("mimetype", stored_opts)?;
        zip.write_all(b"image/openraster")?;

        let deflated_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        // 2. stack.xml
        zip.start_file("stack.xml", deflated_opts)?;
        let stack_xml = self.generate_stack_xml();
        zip.write_all(stack_xml.as_bytes())?;

        // 3. Layer PNG images
        for (i, layer) in self.layers.iter().enumerate() {
            let path = format!("data/layer{i}.png");
            zip.start_file(path, deflated_opts)?;
            let png_bytes = encode_rgba_to_png(layer.width, layer.height, &layer.rgba_pixels)?;
            zip.write_all(&png_bytes)?;
        }

        // 4. mergedimage.png (flattened preview)
        let merged_bytes = if let Some(ref merged) = self.merged_preview {
            encode_rgba_to_png(self.width, self.height, merged)?
        } else if let Some(first) = self.layers.first() {
            encode_rgba_to_png(first.width, first.height, &first.rgba_pixels)?
        } else {
            let blank = vec![255u8; (self.width * self.height * 4) as usize];
            encode_rgba_to_png(self.width, self.height, &blank)?
        };
        zip.start_file("mergedimage.png", deflated_opts)?;
        zip.write_all(&merged_bytes)?;

        // 5. Thumbnails/thumbnail.png (256px max thumbnail)
        zip.start_file("Thumbnails/thumbnail.png", deflated_opts)?;
        zip.write_all(&merged_bytes)?;

        zip.finish()?;
        Ok(())
    }

    /// Saves the document directly to a file path.
    pub fn save_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let file = std::fs::File::create(path)?;
        self.save(file)
    }
}

/// Saves an OpenRaster document to a writer stream.
pub fn save_ora_to_writer<W: Write + Seek>(writer: W, doc: &OraDocument) -> Result<()> {
    doc.save(writer)
}

/// Saves an OpenRaster document to a file path.
pub fn save_ora<P: AsRef<Path>>(path: P, doc: &OraDocument) -> Result<()> {
    doc.save_file(path)
}

/// Loads an OpenRaster document from a reader stream.
pub fn load_ora_from_reader<R: Read + Seek>(reader: R) -> Result<OraDocument> {
    OraDocument::load(reader)
}

/// Loads an OpenRaster document from a file path.
pub fn load_ora<P: AsRef<Path>>(path: P) -> Result<OraDocument> {
    OraDocument::load_file(path)
}

/// Converts live GPU `Canvas` layer stack into an in-memory `OraDocument`.
pub fn canvas_to_ora_document(
    canvas: &mut laminis_canvas::Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> OraDocument {
    let mut layers = Vec::with_capacity(canvas.layers.len());
    for (i, layer) in canvas.layers.iter().enumerate() {
        if layer.is_folder() {
            continue;
        }
        let rgba_pixels = canvas.read_layer_pixels(i, device, queue);
        let mut ora_layer = OraLayer::new(
            &layer.name,
            canvas.width,
            canvas.height,
            layer.blend_mode,
            rgba_pixels,
        );
        ora_layer.opacity = laminis_canvas::layer::effective_opacity(&canvas.layers, i);
        ora_layer.visible = laminis_canvas::layer::effective_visibility(&canvas.layers, i);
        layers.push(ora_layer);
    }

    let merged_preview = Some(canvas.export_preview_pixels(device, queue));

    OraDocument {
        width: canvas.width,
        height: canvas.height,
        layers,
        merged_preview,
    }
}

/// Restores layers from an `OraDocument` into a live GPU `Canvas`.
pub fn load_ora_into_canvas(
    canvas: &mut laminis_canvas::Canvas,
    doc: &OraDocument,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    if doc.layers.is_empty() {
        return;
    }

    // Expand layers if document has more
    while canvas.layers.len() < doc.layers.len() {
        let name = format!("Layer {}", canvas.layers.len() + 1);
        canvas.add_layer(device, &name);
    }
    // Trim layers if document has fewer (preserving at least 1)
    while canvas.layers.len() > doc.layers.len() && canvas.layers.len() > 1 {
        canvas.remove_layer(canvas.layers.len() - 1);
    }

    // Populate each layer
    for (i, ora_layer) in doc.layers.iter().enumerate() {
        if i < canvas.layers.len() {
            canvas.layers[i].name = ora_layer.name.clone();
            canvas.layers[i].opacity = ora_layer.opacity;
            canvas.layers[i].visible = ora_layer.visible;
            canvas.layers[i].blend_mode = ora_layer.blend_mode;
            canvas.write_layer_pixels(i, device, queue, &ora_layer.rgba_pixels);
        }
    }
    canvas.active_layer_idx = 0;
    // Making room for the layers is not something to undo.
    canvas.history.clear(&mut canvas.tile_pool);
}

impl OraDocument {

    /// Loads an OpenRaster (.ora) document from any Read + Seek stream.
    pub fn load<R: Read + Seek>(reader: R) -> Result<Self> {
        let mut zip = ZipArchive::new(reader)?;

        // Validate mimetype
        {
            let mut mimetype_file = zip.by_name("mimetype").map_err(|_| {
                ProjectError::InvalidOra("Missing 'mimetype' file in archive".into())
            })?;
            let mut mimetype = String::new();
            mimetype_file.read_to_string(&mut mimetype)?;
            if mimetype.trim() != "image/openraster" {
                return Err(ProjectError::InvalidOra(format!(
                    "Invalid mimetype: '{mimetype}', expected 'image/openraster'"
                )));
            }
        }

        // Read stack.xml
        let stack_xml = {
            let mut file = zip.by_name("stack.xml").map_err(|_| {
                ProjectError::InvalidOra("Missing 'stack.xml' in OpenRaster archive".into())
            })?;
            let mut content = String::new();
            file.read_to_string(&mut content)?;
            content
        };

        // Parse stack.xml attributes
        let (width, height, parsed_layers) = parse_stack_xml(&stack_xml)?;

        // Load layer PNG files
        let mut layers = Vec::with_capacity(parsed_layers.len());
        for meta in parsed_layers {
            let mut file = zip.by_name(&meta.src).map_err(|_| {
                ProjectError::InvalidOra(format!("Missing layer image file '{}'", meta.src))
            })?;
            let mut png_bytes = Vec::new();
            file.read_to_end(&mut png_bytes)?;

            let (img_w, img_h, rgba) = decode_png_to_rgba(&png_bytes)?;
            layers.push(OraLayer {
                name: meta.name,
                x: meta.x,
                y: meta.y,
                width: img_w,
                height: img_h,
                opacity: meta.opacity,
                visible: meta.visible,
                blend_mode: OraLayer::composite_op_to_blend_mode(&meta.composite_op),
                rgba_pixels: rgba,
            });
        }

        // Read mergedimage.png if present
        let merged_preview = if let Ok(mut file) = zip.by_name("mergedimage.png") {
            let mut bytes = Vec::new();
            if file.read_to_end(&mut bytes).is_ok() {
                decode_png_to_rgba(&bytes).ok().map(|(_, _, rgba)| rgba)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            width,
            height,
            layers,
            merged_preview,
        })
    }

    /// Loads an OpenRaster (.ora) file directly from disk.
    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        Self::load(file)
    }

    fn generate_stack_xml(&self) -> String {
        let mut out = String::new();
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        out.push_str(&format!(
            "<image version=\"0.0.3\" w=\"{}\" h=\"{}\">\n",
            self.width, self.height
        ));
        out.push_str("  <stack>\n");

        for (i, layer) in self.layers.iter().enumerate() {
            let op = OraLayer::blend_mode_to_composite_op(layer.blend_mode);
            let vis = if layer.visible { "visible" } else { "hidden" };
            out.push_str(&format!(
                "    <layer name=\"{}\" src=\"data/layer{}.png\" x=\"{}\" y=\"{}\" opacity=\"{:.3}\" visibility=\"{}\" composite-op=\"{}\"/>\n",
                escape_xml(&layer.name),
                i,
                layer.x,
                layer.y,
                layer.opacity,
                vis,
                op
            ));
        }

        out.push_str("  </stack>\n");
        out.push_str("</image>\n");
        out
    }
}

struct ParsedLayerMeta {
    name: String,
    src: String,
    x: i32,
    y: i32,
    opacity: f32,
    visible: bool,
    composite_op: String,
}

fn parse_stack_xml(xml: &str) -> Result<(u32, u32, Vec<ParsedLayerMeta>)> {
    let mut doc_width = 1024u32;
    let mut doc_height = 1024u32;
    let mut layers = Vec::new();

    for line in xml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("<image ") {
            if let Some(w) = extract_attr(trimmed, "w") {
                doc_width = w.parse().unwrap_or(doc_width);
            }
            if let Some(h) = extract_attr(trimmed, "h") {
                doc_height = h.parse().unwrap_or(doc_height);
            }
        } else if trimmed.starts_with("<layer ") {
            let name = extract_attr(trimmed, "name").unwrap_or_else(|| "Layer".to_string());
            let src = extract_attr(trimmed, "src").unwrap_or_default();
            let x = extract_attr(trimmed, "x").and_then(|v| v.parse().ok()).unwrap_or(0);
            let y = extract_attr(trimmed, "y").and_then(|v| v.parse().ok()).unwrap_or(0);
            let opacity = extract_attr(trimmed, "opacity").and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let vis_str = extract_attr(trimmed, "visibility").unwrap_or_else(|| "visible".to_string());
            let visible = vis_str != "hidden";
            let composite_op = extract_attr(trimmed, "composite-op").unwrap_or_else(|| "svg:src-over".to_string());

            if !src.is_empty() {
                layers.push(ParsedLayerMeta {
                    name,
                    src,
                    x,
                    y,
                    opacity,
                    visible,
                    composite_op,
                });
            }
        }
    }

    Ok((doc_width, doc_height, layers))
}

fn extract_attr(tag: &str, attr_name: &str) -> Option<String> {
    let needle = format!("{attr_name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(unescape_xml(&rest[..end]))
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn unescape_xml(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

pub fn encode_rgba_to_png(width: u32, height: u32, rgba_pixels: &[u8]) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    let img: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_raw(width, height, rgba_pixels)
        .ok_or_else(|| ProjectError::InvalidOra("Invalid RGBA buffer dimensions".into()))?;
    img.write_to(&mut Cursor::new(&mut buffer), ImageFormat::Png)?;
    Ok(buffer)
}

pub fn decode_png_to_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory_with_format(png_bytes, ImageFormat::Png)?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((w, h, rgba.into_raw()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ora_save_and_load_roundtrip() {
        let mut doc = OraDocument::new(64, 64);
        let red_layer_pixels = vec![255, 0, 0, 255].repeat(64 * 64);
        let blue_layer_pixels = vec![0, 0, 255, 128].repeat(64 * 64);

        doc.add_layer(OraLayer::new(
            "Background",
            64,
            64,
            BlendMode::Normal,
            red_layer_pixels.clone(),
        ));
        doc.add_layer(OraLayer::new(
            "Sketch",
            64,
            64,
            BlendMode::Multiply,
            blue_layer_pixels.clone(),
        ));

        // Save to in-memory cursor
        let mut cursor = Cursor::new(Vec::new());
        doc.save(&mut cursor).expect("Save to ORA must succeed");

        // Rewind and load
        cursor.set_position(0);
        let loaded = OraDocument::load(cursor).expect("Load from ORA must succeed");

        assert_eq!(loaded.width, 64);
        assert_eq!(loaded.height, 64);
        assert_eq!(loaded.layers.len(), 2);

        assert_eq!(loaded.layers[0].name, "Background");
        assert_eq!(loaded.layers[0].blend_mode, BlendMode::Normal);
        assert_eq!(loaded.layers[0].rgba_pixels, red_layer_pixels);

        assert_eq!(loaded.layers[1].name, "Sketch");
        assert_eq!(loaded.layers[1].blend_mode, BlendMode::Multiply);
        assert_eq!(loaded.layers[1].rgba_pixels, blue_layer_pixels);
    }
}
