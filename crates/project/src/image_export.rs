//! Flattened image export (PNG, JPEG, WebP) and image import helpers.

use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;

use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgba};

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
}

impl Default for ImageExportOptions {
    fn default() -> Self {
        Self {
            background_color: None,
        }
    }
}

fn composite_background(rgba_pixels: &[u8], bg: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba_pixels.len());
    let bg_r = bg[0] as f32 / 255.0;
    let bg_g = bg[1] as f32 / 255.0;
    let bg_b = bg[2] as f32 / 255.0;
    let bg_a = bg[3] as f32 / 255.0;

    for chunk in rgba_pixels.chunks_exact(4) {
        let src_r = chunk[0] as f32 / 255.0;
        let src_g = chunk[1] as f32 / 255.0;
        let src_b = chunk[2] as f32 / 255.0;
        let src_a = chunk[3] as f32 / 255.0;

        let out_a = src_a + bg_a * (1.0 - src_a);
        if out_a > 1e-6 {
            let out_r = (src_r * src_a + bg_r * bg_a * (1.0 - src_a)) / out_a;
            let out_g = (src_g * src_a + bg_g * bg_a * (1.0 - src_a)) / out_a;
            let out_b = (src_b * src_a + bg_b * bg_a * (1.0 - src_a)) / out_a;

            out.push((out_r * 255.0).round().clamp(0.0, 255.0) as u8);
            out.push((out_g * 255.0).round().clamp(0.0, 255.0) as u8);
            out.push((out_b * 255.0).round().clamp(0.0, 255.0) as u8);
            out.push((out_a * 255.0).round().clamp(0.0, 255.0) as u8);
        } else {
            out.extend_from_slice(&[0, 0, 0, 0]);
        }
    }
    out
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
        Some(c) => composite_background(rgba_pixels, c),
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
    let img = image::open(path)?.to_rgba8();
    let (w, h) = img.dimensions();
    Ok((w, h, img.into_raw()))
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
            &ImageExportOptions::default(),
        )
        .expect("Transparent PNG export should succeed");
        assert_eq!(&transparent_png[0..8], b"\x89PNG\r\n\x1a\n");

        let white_bg_opts = ImageExportOptions {
            background_color: Some([255, 255, 255, 255]),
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
            &ImageExportOptions::default(),
        )
        .expect("JPEG export");
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);

        let webp = export_canvas_to_format(
            &rgba,
            4,
            4,
            ImageExportFormat::WebP,
            &ImageExportOptions::default(),
        )
        .expect("WebP export");
        assert_eq!(&webp[0..4], b"RIFF");
        assert_eq!(&webp[8..12], b"WEBP");
    }
}
