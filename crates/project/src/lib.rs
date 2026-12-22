//! Laminis project persistence and export crate.
//!
//! Provides:
//! - `.laminis` v2 lossless 16-bit compressed sparse-tile archive with full layer hierarchy ([`laminis_v2`]).
//! - Legacy `.laminis` v1 archive support ([`laminis_proj`]).
//! - OpenRaster (`.ora`) multi-layer image save and load for Krita/GIMP interoperability ([`ora`]).
//! - Flattened image export & import for PNG, JPEG, and WebP ([`image_export`]).
//! - glTF 2.0 / GLB 3D model export ([`gltf_export`]).

pub mod error;
pub mod gltf_export;
pub mod image_export;
pub mod laminis_proj;
pub mod laminis_v2;
pub mod ora;

pub use error::ProjectError;
pub use gltf_export::{GltfExportOptions, export_mesh_to_glb, export_mesh_to_glb_file};
pub use image_export::{
    ImageExportFormat, ImageExportOptions, export_canvas_to_format, export_canvas_to_image_file,
    export_canvas_to_png, export_canvas_to_png_file, load_image_file,
};
pub use laminis_proj::{
    LaminisProject, ProjectCamera, ProjectCanvasMeta, ProjectEntity, ProjectManifest,
    ProjectTransform, load_laminis_project, load_project_from_file, save_laminis_project,
    save_project_to_file,
};
pub use laminis_v2::{
    LAMINIS_V2_FORMAT_VERSION, LaminisV2Archive, V2LayerMeta, V2Manifest, background_from_tag,
    background_to_tag, load_canvas_from_laminis, save_canvas_v2,
};
pub use ora::{
    OraDocument, OraLayer, canvas_to_ora_document, load_ora, load_ora_from_reader,
    load_ora_into_canvas, save_ora, save_ora_to_writer,
};
