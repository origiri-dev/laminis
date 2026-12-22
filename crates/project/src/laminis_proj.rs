//! Unified `.laminis` project archive format.
//!
//! A `.laminis` file is a ZIP container bundling:
//! - `manifest.json`: 3D camera, entity transforms, material tints, canvas metadata.
//! - `canvas.ora`: 2D multi-layer painting canvas preserving layers, blend modes, opacities.
//! - `thumbnail.png`: Project preview thumbnail.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;
use std::sync::Arc;

use glam::{Quat, Vec3};
use laminis_core::{Material, Mesh, Transform};
use laminis_scene::{Camera, Entity, Scene};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

use crate::error::ProjectError;
use crate::ora::{self, OraDocument};

pub const LAMINIS_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectCamera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl From<&Camera> for ProjectCamera {
    fn from(c: &Camera) -> Self {
        Self {
            target: c.target.to_array(),
            yaw: c.yaw,
            pitch: c.pitch,
            distance: c.distance,
            fov_y_radians: c.fov_y_radians,
            near: c.near,
            far: c.far,
        }
    }
}

impl From<&ProjectCamera> for Camera {
    fn from(p: &ProjectCamera) -> Self {
        Self {
            target: Vec3::from_array(p.target),
            yaw: p.yaw,
            pitch: p.pitch,
            distance: p.distance,
            fov_y_radians: p.fov_y_radians,
            near: p.near,
            far: p.far,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ProjectTransform {
    pub translation: [f32; 3],
    pub rotation: [f32; 4], // x, y, z, w
    pub scale: [f32; 3],
}

impl From<&Transform> for ProjectTransform {
    fn from(t: &Transform) -> Self {
        Self {
            translation: t.translation.to_array(),
            rotation: [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w],
            scale: t.scale.to_array(),
        }
    }
}

impl From<&ProjectTransform> for Transform {
    fn from(p: &ProjectTransform) -> Self {
        Self {
            translation: Vec3::from_array(p.translation),
            rotation: Quat::from_xyzw(p.rotation[0], p.rotation[1], p.rotation[2], p.rotation[3]),
            scale: Vec3::from_array(p.scale),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectEntity {
    pub name: String,
    pub parent_index: Option<usize>,
    pub transform: ProjectTransform,
    pub tint: [f32; 3],
    pub mesh_asset: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectCanvasMeta {
    pub width: u32,
    pub height: u32,
    pub active_layer_idx: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectManifest {
    pub format_version: u32,
    pub app_version: String,
    pub camera: ProjectCamera,
    pub entities: Vec<ProjectEntity>,
    pub canvas: ProjectCanvasMeta,
}

#[derive(Debug, Clone)]
pub struct LaminisProject {
    pub manifest: ProjectManifest,
    pub canvas_doc: OraDocument,
    pub thumbnail_png: Option<Vec<u8>>,
}

impl LaminisProject {
    /// Builds a 2D-only project archive model from canvas state without needing
    /// an active 3D scene (populates a default camera and empty entity list).
    pub fn build_2d(
        canvas_doc: OraDocument,
        active_layer_idx: usize,
        thumbnail_png: Option<Vec<u8>>,
    ) -> Self {
        let manifest = ProjectManifest {
            format_version: LAMINIS_FORMAT_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            camera: ProjectCamera::from(&Camera::default()),
            entities: Vec::new(),
            canvas: ProjectCanvasMeta {
                width: canvas_doc.width,
                height: canvas_doc.height,
                active_layer_idx,
            },
        };

        Self {
            manifest,
            canvas_doc,
            thumbnail_png,
        }
    }

    /// Builds a project archive model from the live 3D scene and 2D canvas state.
    pub fn build(
        camera: &Camera,
        scene: &mut Scene,
        canvas_doc: OraDocument,
        active_layer_idx: usize,
        thumbnail_png: Option<Vec<u8>>,
    ) -> Self {
        let snapshots = scene.snapshot_entities();
        let entity_to_index: HashMap<Entity, usize> = snapshots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.entity, i))
            .collect();

        let entities: Vec<ProjectEntity> = snapshots
            .iter()
            .map(|s| {
                let parent_index = s.parent.and_then(|p| entity_to_index.get(&p).copied());
                ProjectEntity {
                    name: s.name.clone(),
                    parent_index,
                    transform: ProjectTransform::from(&s.transform),
                    tint: s.tint.unwrap_or(Vec3::ONE).to_array(),
                    mesh_asset: if s.has_mesh { "cube".into() } else { String::new() },
                }
            })
            .collect();

        let manifest = ProjectManifest {
            format_version: LAMINIS_FORMAT_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            camera: ProjectCamera::from(camera),
            entities,
            canvas: ProjectCanvasMeta {
                width: canvas_doc.width,
                height: canvas_doc.height,
                active_layer_idx,
            },
        };

        Self {
            manifest,
            canvas_doc,
            thumbnail_png,
        }
    }

    /// Restores the 3D camera and entities into a `Scene`.
    pub fn restore_scene(&self, scene: &mut Scene) -> (Camera, Vec<Entity>) {
        scene.clear();
        let camera = Camera::from(&self.manifest.camera);
        let mut spawned = Vec::with_capacity(self.manifest.entities.len());

        for entity_data in &self.manifest.entities {
            let ent = scene.spawn(&entity_data.name);
            scene.set_transform(ent, Transform::from(&entity_data.transform));
            let tint = Vec3::from_array(entity_data.tint);
            if !entity_data.mesh_asset.is_empty() {
                scene.set_mesh(ent, Arc::new(Mesh::cube()));
                scene.set_material(ent, Material { tint, texture: None });
            }
            spawned.push(ent);
        }

        // Second pass: establish parenting relationships
        for (idx, entity_data) in self.manifest.entities.iter().enumerate() {
            if let Some(parent_idx) = entity_data.parent_index {
                if parent_idx < spawned.len() && idx < spawned.len() {
                    scene.set_parent(spawned[idx], spawned[parent_idx]);
                }
            }
        }

        (camera, spawned)
    }
}

/// Saves a `LaminisProject` to any writeable seekable stream.
pub fn save_laminis_project<W: Write + Seek>(
    writer: W,
    project: &LaminisProject,
) -> Result<(), ProjectError> {
    let mut zip = ZipWriter::new(writer);
    let options = SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    // 1. manifest.json
    zip.start_file("manifest.json", options)?;
    let manifest_bytes = serde_json::to_vec_pretty(&project.manifest)?;
    zip.write_all(&manifest_bytes)?;

    // 2. canvas.ora
    zip.start_file("canvas.ora", options)?;
    let mut ora_buffer = Vec::new();
    ora::save_ora_to_writer(Cursor::new(&mut ora_buffer), &project.canvas_doc)?;
    zip.write_all(&ora_buffer)?;

    // 3. thumbnail.png (project preview)
    let thumb_bytes = project
        .thumbnail_png
        .as_deref()
        .or(project.canvas_doc.merged_preview.as_deref());

    if let Some(thumb) = thumb_bytes {
        zip.start_file("thumbnail.png", options)?;
        zip.write_all(thumb)?;
    }

    zip.finish()?;
    Ok(())
}

/// Saves a `LaminisProject` directly to a file on disk.
pub fn save_project_to_file<P: AsRef<Path>>(
    path: P,
    project: &LaminisProject,
) -> Result<(), ProjectError> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    save_laminis_project(writer, project)
}

/// Loads a `LaminisProject` from any readable seekable stream.
pub fn load_laminis_project<R: Read + Seek>(
    reader: R,
) -> Result<LaminisProject, ProjectError> {
    let mut archive = ZipArchive::new(reader)?;

    // 1. Read manifest.json
    let manifest: ProjectManifest = {
        let mut manifest_file = archive.by_name("manifest.json")
            .map_err(|_| ProjectError::InvalidProject("Missing manifest.json".into()))?;
        serde_json::from_reader(&mut manifest_file)?
    };

    // 2. Read canvas.ora
    let canvas_doc = {
        let mut ora_file = archive.by_name("canvas.ora")
            .map_err(|_| ProjectError::InvalidProject("Missing canvas.ora".into()))?;
        let mut ora_bytes = Vec::new();
        ora_file.read_to_end(&mut ora_bytes)?;
        ora::load_ora_from_reader(Cursor::new(ora_bytes))?
    };

    // 3. Read thumbnail.png if present
    let thumbnail_png = if let Ok(mut thumb_file) = archive.by_name("thumbnail.png") {
        let mut thumb_bytes = Vec::new();
        thumb_file.read_to_end(&mut thumb_bytes)?;
        Some(thumb_bytes)
    } else {
        None
    };

    Ok(LaminisProject {
        manifest,
        canvas_doc,
        thumbnail_png,
    })
}

/// Loads a `LaminisProject` directly from a file on disk.
pub fn load_project_from_file<P: AsRef<Path>>(
    path: P,
) -> Result<LaminisProject, ProjectError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    load_laminis_project(reader)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ora::OraLayer;
    use laminis_canvas::layer::BlendMode;

    #[test]
    fn test_laminis_project_roundtrip() {
        let mut scene = Scene::new();
        let camera = Camera {
            target: Vec3::new(1.0, 2.0, 3.0),
            yaw: 0.5,
            pitch: 0.2,
            distance: 12.0,
            fov_y_radians: 0.9,
            near: 0.05,
            far: 200.0,
        };

        let root_ent = scene.spawn("root_node");
        scene.set_transform(root_ent, Transform::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        scene.set_mesh(root_ent, Arc::new(Mesh::cube()));

        let child_ent = scene.spawn_child(root_ent, "child_node");
        scene.set_transform(child_ent, Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)));

        // Create sample canvas doc
        let layer1 = OraLayer::new(
            "Background",
            2,
            2,
            BlendMode::Normal,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255],
        );
        let mut layer2 = OraLayer::new(
            "Sketch",
            2,
            2,
            BlendMode::Multiply,
            vec![0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128],
        );
        layer2.opacity = 0.8;

        let canvas_doc = OraDocument {
            width: 2,
            height: 2,
            layers: vec![layer1, layer2],
            merged_preview: None,
        };

        let project = LaminisProject::build(
            &camera,
            &mut scene,
            canvas_doc,
            1,
            Some(vec![1, 2, 3, 4]),
        );

        // Serialize to buffer
        let mut archive_buffer = Vec::new();
        save_laminis_project(Cursor::new(&mut archive_buffer), &project)
            .expect("save_laminis_project should succeed");

        // Deserialize
        let loaded = load_laminis_project(Cursor::new(archive_buffer))
            .expect("load_laminis_project should succeed");

        assert_eq!(loaded.manifest.camera, project.manifest.camera);
        assert_eq!(loaded.manifest.entities.len(), 2);
        assert_eq!(loaded.manifest.canvas.width, 2);
        assert_eq!(loaded.manifest.canvas.height, 2);
        assert_eq!(loaded.manifest.canvas.active_layer_idx, 1);
        assert_eq!(loaded.canvas_doc.layers.len(), 2);
        assert_eq!(loaded.canvas_doc.layers[0].name, "Background");
        assert_eq!(loaded.canvas_doc.layers[1].name, "Sketch");
        assert_eq!(loaded.canvas_doc.layers[1].blend_mode, BlendMode::Multiply);

        // Test restoring into a fresh scene
        let mut fresh_scene = Scene::new();
        let (restored_camera, restored_entities) = loaded.restore_scene(&mut fresh_scene);

        assert_eq!(restored_camera.eye(), camera.eye());
        assert_eq!(restored_entities.len(), 2);
        let outliner = fresh_scene.outliner_rows();
        assert_eq!(outliner.len(), 2);
    }
}
