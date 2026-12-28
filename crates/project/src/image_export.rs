//! Flattened image export (PNG, JPEG, WebP) and image import helpers.

use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use laminis_color::{BlendSpace, over};
use image::{DynamicImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader, Rgba};

use crate::error::ProjectError;

/// Supported flattened raster export formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageExportFormat {
    Png,
    Jpeg { quality: u8 },
    WebP,
}

impl ImageExportFormat {
    /// Infers export format from a file path's extension (defaults to PNG).
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("jpg" | "jpeg") => Self::Jpeg { quality: 92 },
            Some("webp") => Self::WebP,
            _ => Self::Png,
        }
    }
}

/// Configuration options for image export.
#[derive(Clone, Debug)]
pub struct ImageExportOptions {
    /// Optional solid background color `[r, g, b, a]` to composite under transparent pixels.
    /// If `None`, transparency is preserved in PNG/WebP (JPEG always flattens onto white).
    pub background_color: Option<[u8; 4]>,
    /// The document's blend space, in which the background shows through.
    pub blend_space: BlendSpace,
}

impl ImageExportOptions {
    /// Transparent pixels stay transparent, where the format has them.
    pub fn new(blend_space: BlendSpace) -> Self {
        Self {
            background_color: None,
            blend_space,
        }
    }
}

fn composite_background(rgba_pixels: &[u8], bg: [u8; 4], space: BlendSpace) -> Vec<u8> {
    let background = space.enter_u8(bg);
    let (pixels, _) = rgba_pixels.as_chunks::<4>();
    pixels
        .iter()
        .flat_map(|&pixel| space.leave_u8(over(space.enter_u8(pixel), background)))
        .collect()
}

/// Exports raw RGBA8 pixels to an encoded byte buffer in `format` (`Png`, `Jpeg`, or `WebP`).
pub fn export_canvas_to_format(
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    format: ImageExportFormat,
    options: &ImageExportOptions,
) -> Result<Vec<u8>, ProjectError> {
    let expected_len = (width * height * 4) as usize;
    if rgba_pixels.len() != expected_len {
        return Err(ProjectError::InvalidProject(format!(
            "Pixel buffer size mismatch: expected {expected_len} bytes, got {}",
            rgba_pixels.len()
        )));
    }

    let bg = match format {
        ImageExportFormat::Jpeg { .. } => options.background_color.or(Some([255, 255, 255, 255])),
        _ => options.background_color,
    };

    let processed = match bg {
        Some(c) => composite_background(rgba_pixels, c, options.blend_space),
        None => rgba_pixels.to_vec(),
    };

    let img: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_raw(width, height, processed)
        .ok_or_else(|| ProjectError::InvalidProject("Failed to construct image buffer".into()))?;

    let mut bytes = Vec::new();
    match format {
        ImageExportFormat::Png => {
            img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)?;
        }
        ImageExportFormat::WebP => {
            img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::WebP)?;
        }
        ImageExportFormat::Jpeg { quality } => {
            let rgb = DynamicImage::ImageRgba8(img).to_rgb8();
            let mut enc = JpegEncoder::new_with_quality(&mut bytes, quality);
            enc.encode_image(&rgb)?;
        }
    }
    Ok(bytes)
}

/// Exports raw RGBA8 pixels to an encoded PNG byte buffer.
pub fn export_canvas_to_png(
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    options: &ImageExportOptions,
) -> Result<Vec<u8>, ProjectError> {
    export_canvas_to_format(rgba_pixels, width, height, ImageExportFormat::Png, options)
}

/// Exports raw RGBA8 pixels directly to a PNG file on disk.
pub fn export_canvas_to_png_file<P: AsRef<Path>>(
    path: P,
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    options: &ImageExportOptions,
) -> Result<(), ProjectError> {
    let png_bytes = export_canvas_to_png(rgba_pixels, width, height, options)?;
    let mut file = File::create(path)?;
    file.write_all(&png_bytes)?;
    Ok(())
}

/// Exports raw RGBA8 pixels to a file on disk, inferring PNG / JPEG / WebP from extension.
pub fn export_canvas_to_image_file<P: AsRef<Path>>(
    path: P,
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    options: &ImageExportOptions,
) -> Result<ImageExportFormat, ProjectError> {
    let path = path.as_ref();
    let format = ImageExportFormat::from_path(path);
    let bytes = export_canvas_to_format(rgba_pixels, width, height, format, options)?;
    let mut file = File::create(path)?;
    file.write_all(&bytes)?;
    Ok(format)
}

/// Loads any supported raster image file (PNG, JPEG, WebP) as `(width, height, rgba8_bytes)`.
pub fn load_image_file<P: AsRef<Path>>(path: P) -> Result<(u32, u32, Vec<u8>), ProjectError> {
    decode_image(&std::fs::read(path)?)
}

/// The same of the bytes of such a file, whatever it is called. A photo is turned the way it was
/// taken.
pub fn decode_image(file: &[u8]) -> Result<(u32, u32, Vec<u8>), ProjectError> {
    let mut decoder = ImageReader::new(Cursor::new(file))
        .with_guessed_format()?
        .into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let image = image.to_rgba8();
    let (w, h) = image.dimensions();
    Ok((w, h, image.into_raw()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_canvas_to_png() {
        let width = 2;
        let height = 2;
        let rgba = vec![
            255, 0, 0, 128,
            0, 255, 0, 255,
            0, 0, 255, 64,
            0, 0, 0, 0,
        ];

        let transparent_png = export_canvas_to_png(
            &rgba,
            width,
            height,
            &ImageExportOptions::new(BlendSpace::Srgb),
        )
        .expect("Transparent PNG export should succeed");
        assert_eq!(&transparent_png[0..8], b"\x89PNG\r\n\x1a\n");

        let white_bg_opts = ImageExportOptions {
            background_color: Some([255, 255, 255, 255]),
            blend_space: BlendSpace::Srgb,
        };
        let opaque_png = export_canvas_to_png(&rgba, width, height, &white_bg_opts)
            .expect("Opaque PNG export should succeed");
        let decoded = image::load_from_memory(&opaque_png).unwrap().to_rgba8();
        let p = decoded.get_pixel(0, 0);
        assert!(p[0] >= 250);
        assert!(p[1] >= 120 && p[1] <= 135);
        assert!(p[2] >= 120 && p[2] <= 135);
        assert_eq!(p[3], 255);
    }

    #[test]
    fn test_export_jpeg_and_webp_formats() {
        let rgba = vec![200, 100, 50, 255].repeat(4 * 4);

        let jpg = export_canvas_to_format(
            &rgba,
            4,
            4,
            ImageExportFormat::Jpeg { quality: 90 },
            &ImageExportOptions::new(BlendSpace::Srgb),
        )
        .expect("JPEG export");
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);

        let webp = export_canvas_to_format(
            &rgba,
            4,
            4,
            ImageExportFormat::WebP,
            &ImageExportOptions::new(BlendSpace::Srgb),
        )
        .expect("WebP export");
        assert_eq!(&webp[0..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");
    }
}
