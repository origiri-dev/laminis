//! glTF 2.0 / GLB 3D model export with embedded painted textures.
//!
//! Generates spec-compliant binary glTF (`.glb`) containing geometry (positions,
//! normals, UVs, vertex colors) and PBR materials with live-painted canvas textures.

use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;

use glam::Vec3;
use image::{ImageBuffer, ImageFormat, Rgba};
use laminis_core::Mesh;
use serde_json::json;

use crate::error::ProjectError;

/// Configuration options for glTF / GLB export.
#[derive(Clone, Debug)]
pub struct GltfExportOptions {
    pub mesh_name: String,
    pub material_name: String,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
}

impl Default for GltfExportOptions {
    fn default() -> Self {
        Self {
            mesh_name: "LaminisMesh".into(),
            material_name: "PaintedMaterial".into(),
            metallic_factor: 0.0,
            roughness_factor: 0.8,
        }
    }
}

/// Aligns a buffer length to a 4-byte boundary by padding with zeros.
fn pad_to_4_bytes(buf: &mut Vec<u8>) {
    let remainder = buf.len() % 4;
    if remainder != 0 {
        let pad = 4 - remainder;
        buf.resize(buf.len() + pad, 0);
    }
}

/// Aligns a buffer length to a 4-byte boundary by padding with ASCII spaces (for JSON).
fn pad_json_to_4_bytes(buf: &mut Vec<u8>) {
    let remainder = buf.len() % 4;
    if remainder != 0 {
        let pad = 4 - remainder;
        buf.resize(buf.len() + pad, b' ');
    }
}

/// Exports a `Mesh` and optional canvas texture (RGBA8 pixels) to a GLB (binary glTF) byte buffer.
pub fn export_mesh_to_glb(
    mesh: &Mesh,
    texture_pixels: Option<(&[u8], u32, u32)>,
    options: &GltfExportOptions,
) -> Result<Vec<u8>, ProjectError> {
    if mesh.vertices.is_empty() {
        return Err(ProjectError::InvalidProject("Cannot export an empty mesh to glTF".into()));
    }

    let vertex_count = mesh.vertices.len();

    // 1. Calculate positions, normals, UVs, and bounding box
    let mut positions: Vec<f32> = Vec::with_capacity(vertex_count * 3);
    let mut normals: Vec<f32> = Vec::with_capacity(vertex_count * 3);
    let mut uvs: Vec<f32> = Vec::with_capacity(vertex_count * 2);
    let mut colors: Vec<f32> = Vec::with_capacity(vertex_count * 3);

    let mut min_pos = [f32::INFINITY; 3];
    let mut max_pos = [f32::NEG_INFINITY; 3];

    // Compute normals per triangle
    for chunk in mesh.vertices.chunks_exact(3) {
        let v0 = Vec3::from_array(chunk[0].position);
        let v1 = Vec3::from_array(chunk[1].position);
        let v2 = Vec3::from_array(chunk[2].position);

        let edge1 = v1 - v0;
        let edge2 = v2 - v0;
        let norm = edge1.cross(edge2).normalize_or_zero().to_array();

        for vert in chunk {
            for i in 0..3 {
                min_pos[i] = min_pos[i].min(vert.position[i]);
                max_pos[i] = max_pos[i].max(vert.position[i]);
            }
            positions.extend_from_slice(&vert.position);
            normals.extend_from_slice(&norm);
            uvs.extend_from_slice(&vert.uv);
            colors.extend_from_slice(&vert.color);
        }
    }

    // Handle any leftover vertices (if not multiple of 3)
    let remainder_start = vertex_count - (vertex_count % 3);
    for vert in &mesh.vertices[remainder_start..] {
        for i in 0..3 {
            min_pos[i] = min_pos[i].min(vert.position[i]);
            max_pos[i] = max_pos[i].max(vert.position[i]);
        }
        positions.extend_from_slice(&vert.position);
        normals.extend_from_slice(&[0.0, 1.0, 0.0]);
        uvs.extend_from_slice(&vert.uv);
        colors.extend_from_slice(&vert.color);
    }

    // 2. Build the binary BIN buffer
    let mut bin_data = Vec::new();

    // BufferView 0: POSITION
    let pos_offset = bin_data.len();
    for p in &positions {
        bin_data.extend_from_slice(&p.to_le_bytes());
    }
    let pos_length = bin_data.len() - pos_offset;
    pad_to_4_bytes(&mut bin_data);

    // BufferView 1: NORMAL
    let norm_offset = bin_data.len();
    for n in &normals {
        bin_data.extend_from_slice(&n.to_le_bytes());
    }
    let norm_length = bin_data.len() - norm_offset;
    pad_to_4_bytes(&mut bin_data);

    // BufferView 2: TEXCOORD_0
    let uv_offset = bin_data.len();
    for u in &uvs {
        bin_data.extend_from_slice(&u.to_le_bytes());
    }
    let uv_length = bin_data.len() - uv_offset;
    pad_to_4_bytes(&mut bin_data);

    // BufferView 3: COLOR_0
    let col_offset = bin_data.len();
    for c in &colors {
        bin_data.extend_from_slice(&c.to_le_bytes());
    }
    let col_length = bin_data.len() - col_offset;
    pad_to_4_bytes(&mut bin_data);

    // BufferView 4: Optional Texture PNG
    let mut texture_view_index = None;
    if let Some((rgba, w, h)) = texture_pixels {
        let img: ImageBuffer<Rgba<u8>, _> =
            ImageBuffer::from_raw(w, h, rgba.to_vec())
                .ok_or_else(|| ProjectError::InvalidProject("Invalid texture dimensions".into()))?;

        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;

        let tex_offset = bin_data.len();
        bin_data.extend_from_slice(&png_bytes);
        let tex_length = bin_data.len() - tex_offset;
        pad_to_4_bytes(&mut bin_data);

        texture_view_index = Some((tex_offset, tex_length));
    }

    let total_bin_len = bin_data.len();

    // 3. Construct glTF JSON structures
    let mut buffer_views = vec![
        json!({
            "buffer": 0,
            "byteOffset": pos_offset,
            "byteLength": pos_length,
            "target": 34962 // ARRAY_BUFFER
        }),
        json!({
            "buffer": 0,
            "byteOffset": norm_offset,
            "byteLength": norm_length,
            "target": 34962
        }),
        json!({
            "buffer": 0,
            "byteOffset": uv_offset,
            "byteLength": uv_length,
            "target": 34962
        }),
        json!({
            "buffer": 0,
            "byteOffset": col_offset,
            "byteLength": col_length,
            "target": 34962
        }),
    ];

    let accessors = vec![
        // Accessor 0: POSITION
        json!({
            "bufferView": 0,
            "byteOffset": 0,
            "componentType": 5126, // FLOAT
            "count": vertex_count,
            "type": "VEC3",
            "min": min_pos,
            "max": max_pos
        }),
        // Accessor 1: NORMAL
        json!({
            "bufferView": 1,
            "byteOffset": 0,
            "componentType": 5126,
            "count": vertex_count,
            "type": "VEC3"
        }),
        // Accessor 2: TEXCOORD_0
        json!({
            "bufferView": 2,
            "byteOffset": 0,
            "componentType": 5126,
            "count": vertex_count,
            "type": "VEC2"
        }),
        // Accessor 3: COLOR_0
        json!({
            "bufferView": 3,
            "byteOffset": 0,
            "componentType": 5126,
            "count": vertex_count,
            "type": "VEC3"
        }),
    ];

    let mut gltf_json = json!({
        "asset": {
            "version": "2.0",
            "generator": "Laminis 3D Paint Engine"
        },
        "scene": 0,
        "scenes": [
            { "nodes": [0] }
        ],
        "nodes": [
            {
                "mesh": 0,
                "name": options.mesh_name
            }
        ],
        "meshes": [
            {
                "name": options.mesh_name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "COLOR_0": 3
                        },
                        "material": 0
                    }
                ]
            }
        ],
        "buffers": [
            { "byteLength": total_bin_len }
        ]
    });

    // Material and Texture definitions
    if let Some((tex_offset, tex_length)) = texture_view_index {
        let image_buf_idx = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": tex_offset,
            "byteLength": tex_length
        }));

        gltf_json["images"] = json!([
            {
                "bufferView": image_buf_idx,
                "mimeType": "image/png"
            }
        ]);

        gltf_json["samplers"] = json!([
            {
                "magFilter": 9729, // LINEAR
                "minFilter": 9986, // LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,    // REPEAT
                "wrapT": 10497
            }
        ]);

        gltf_json["textures"] = json!([
            {
                "sampler": 0,
                "source": 0
            }
        ]);

        gltf_json["materials"] = json!([
            {
                "name": options.material_name,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {
                        "index": 0
                    },
                    "metallicFactor": options.metallic_factor,
                    "roughnessFactor": options.roughness_factor
                }
            }
        ]);
    } else {
        gltf_json["materials"] = json!([
            {
                "name": options.material_name,
                "pbrMetallicRoughness": {
                    "metallicFactor": options.metallic_factor,
                    "roughnessFactor": options.roughness_factor
                }
            }
        ]);
    }

    gltf_json["bufferViews"] = serde_json::Value::Array(buffer_views);
    gltf_json["accessors"] = serde_json::Value::Array(accessors);

    // 4. Assemble GLB container
    let mut json_bytes = serde_json::to_vec(&gltf_json)?;
    pad_json_to_4_bytes(&mut json_bytes);

    let json_chunk_len = json_bytes.len() as u32;
    let bin_chunk_len = bin_data.len() as u32;

    // Header: 12 bytes + JSON chunk: 8 bytes + json_len + BIN chunk: 8 bytes + bin_len
    let total_file_size = 12 + 8 + json_chunk_len + 8 + bin_chunk_len;

    let mut glb = Vec::with_capacity(total_file_size as usize);

    // GLB Header
    glb.extend_from_slice(b"glTF"); // magic: 0x46546C67
    glb.extend_from_slice(&2u32.to_le_bytes()); // version: 2
    glb.extend_from_slice(&total_file_size.to_le_bytes()); // total length

    // Chunk 0: JSON (type: 0x4E4F534A "JSON")
    glb.extend_from_slice(&json_chunk_len.to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);

    // Chunk 1: BIN (type: 0x004E4942 "BIN\0")
    glb.extend_from_slice(&bin_chunk_len.to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin_data);

    Ok(glb)
}

/// Exports a `Mesh` and optional canvas texture directly to a GLB file.
pub fn export_mesh_to_glb_file<P: AsRef<Path>>(
    path: P,
    mesh: &Mesh,
    texture_pixels: Option<(&[u8], u32, u32)>,
    options: &GltfExportOptions,
) -> Result<(), ProjectError> {
    let glb_bytes = export_mesh_to_glb(mesh, texture_pixels, options)?;
    let mut file = File::create(path)?;
    file.write_all(&glb_bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_mesh_to_glb_roundtrip() {
        let mesh = Mesh::cube();
        let options = GltfExportOptions {
            mesh_name: "TestCube".into(),
            material_name: "TestMaterial".into(),
            metallic_factor: 0.1,
            roughness_factor: 0.7,
        };

        // 4x4 test texture
        let tex_width = 4;
        let tex_height = 4;
        let tex_rgba = vec![255u8; (tex_width * tex_height * 4) as usize];

        let glb_bytes = export_mesh_to_glb(
            &mesh,
            Some((&tex_rgba, tex_width, tex_height)),
            &options,
        )
        .expect("export_mesh_to_glb should succeed");

        assert!(!glb_bytes.is_empty());
        assert_eq!(&glb_bytes[0..4], b"glTF");

        // Parse and validate using gltf crate
        let (doc, buffers, images) =
            gltf::import_slice(&glb_bytes).expect("gltf::import_slice should successfully parse GLB");

        assert_eq!(doc.meshes().count(), 1);
        let gltf_mesh = doc.meshes().next().unwrap();
        assert_eq!(gltf_mesh.name(), Some("TestCube"));

        let primitive = gltf_mesh.primitives().next().unwrap();
        let reader = primitive.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));

        let positions: Vec<[f32; 3]> = reader.read_positions().unwrap().collect();
        assert_eq!(positions.len(), mesh.vertices.len());

        let normals: Vec<[f32; 3]> = reader.read_normals().unwrap().collect();
        assert_eq!(normals.len(), mesh.vertices.len());

        let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).unwrap().into_f32().collect();
        assert_eq!(uvs.len(), mesh.vertices.len());

        // Verify embedded texture image
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].width, 4);
        assert_eq!(images[0].height, 4);
    }
}
