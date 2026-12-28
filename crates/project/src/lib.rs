//! Laminis project persistence and export crate.
//!
//! Provides:
//! - `.laminis`, the document with its whole layer hierarchy, lossless ([`archive`]).
//! - OpenRaster (`.ora`) multi-layer image save and load for Krita/GIMP interoperability ([`ora`]).
//! - Photoshop documents (`.psd`) with folders, masks and clipping, by `laminis-psd` ([`psd`]).
//! - Flattened image export & import for PNG, JPEG, and WebP ([`image_export`]).

pub mod archive;
pub mod error;
pub mod image_export;
pub mod ora;
pub mod psd;

pub use archive::{
    Archive, FORMAT_VERSION, LayerMeta, Manifest, background_from_tag, background_to_tag,
    load_canvas, save_canvas,
};
pub use error::ProjectError;
pub use image_export::{
    ImageExportFormat, ImageExportOptions, export_canvas_to_format, export_canvas_to_image_file,
    export_canvas_to_png, export_canvas_to_png_file, load_image_file,
};
pub use ora::{
    OraDocument, OraLayer, canvas_to_ora_document, load_ora, load_ora_from_reader,
    load_ora_into_canvas, save_ora, save_ora_to_writer,
};
pub use psd::{canvas_to_psd_document, load_psd, load_psd_into_canvas, save_canvas_as_psd};
