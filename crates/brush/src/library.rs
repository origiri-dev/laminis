//! Data-driven brush / sub-tool definitions and persistent library management.
//!
//! Each brush is serialized as an individual JSON file under the user's
//! `brushes/` directory (`AppPaths::brushes_dir()`), allowing artists to
//! duplicate, tweak, organize, and share custom sub-tools.

use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::curve::BezierCurve;
use crate::dynamic::DynamicSetting;
use crate::dynamics::{BrushDynamics, DynamicsCurve};
use crate::sensor::SensorKind;
use crate::settings::BrushSettings;
use crate::smoother::SmoothingMode;
use crate::tip::{BrushTipKind, PaperGrainKind};

/// High-level sub-tool category for palette grouping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushCategory {
    #[default]
    Pen,
    Pencil,
    Airbrush,
    Paint,
    Watercolor,
    Eraser,
    Custom,
}

impl BrushCategory {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Pen => "Pen",
            Self::Pencil => "Pencil",
            Self::Airbrush => "Airbrush",
            Self::Paint => "Paint",
            Self::Watercolor => "Watercolor",
            Self::Eraser => "Eraser",
            Self::Custom => "Custom",
        }
    }
}

/// Complete serializable definition of a brush / sub-tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BrushDefinition {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub category: BrushCategory,
    #[serde(default = "default_icon")]
    pub icon: String,
    #[serde(default)]
    pub is_eraser: bool,
    #[serde(default)]
    pub tip: BrushTipKind,
    #[serde(default)]
    pub grain: PaperGrainKind,
    #[serde(default)]
    pub settings: BrushSettings,
}

fn default_icon() -> String {
    "brush".to_string()
}

impl BrushDefinition {
    /// Builds runtime `BrushSettings` with the active color and resolved GPU texture indices.
    pub fn to_runtime_settings(
        &self,
        color: [f32; 4],
        tip_tex_index: Option<u32>,
        grain_tex_index: Option<u32>,
    ) -> BrushSettings {
        let mut s = self.settings.clone();
        s.color = if self.is_eraser {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            color
        };
        s.tip_mode = self.tip.procedural_tip_mode();
        s.tip_tex_index = tip_tex_index;
        s.grain_tex_index = grain_tex_index;
        s
    }
}

/// Collection of available brush definitions with disk persistence.
#[derive(Clone, Debug, Default)]
pub struct BrushLibrary {
    brushes: Vec<BrushDefinition>,
}

impl BrushLibrary {
    /// Creates a library populated with the 10 built-in illustration sub-tools.
    pub fn with_defaults() -> Self {
        Self {
            brushes: default_brushes(),
        }
    }

    pub fn all(&self) -> &[BrushDefinition] {
        &self.brushes
    }

    pub fn is_empty(&self) -> bool {
        self.brushes.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&BrushDefinition> {
        self.brushes.iter().find(|b| b.id == id)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut BrushDefinition> {
        self.brushes.iter_mut().find(|b| b.id == id)
    }

    pub fn find_by_name(&self, name: &str) -> Option<&BrushDefinition> {
        self.brushes.iter().find(|b| b.name == name)
    }

    pub fn add(&mut self, def: BrushDefinition) {
        if let Some(existing) = self.get_mut(&def.id) {
            *existing = def;
        } else {
            self.brushes.push(def);
        }
    }

    /// Duplicates an existing brush under a unique ID and returns the new definition.
    pub fn duplicate(&mut self, source_id: &str) -> Option<&BrushDefinition> {
        let source = self.get(source_id)?.clone();
        let mut suffix = 2u32;
        let mut new_id = format!("{}-copy", source.id);
        while self.get(&new_id).is_some() {
            new_id = format!("{}-copy-{}", source.id, suffix);
            suffix += 1;
        }
        let new_name = if suffix == 2 {
            format!("{} Copy", source.name)
        } else {
            format!("{} Copy {}", source.name, suffix - 1)
        };
        let mut copy = source;
        copy.id = new_id.clone();
        copy.name = new_name;
        copy.category = BrushCategory::Custom;
        self.brushes.push(copy);
        self.get(&new_id)
    }

    /// Removes a brush by ID (never removes the last remaining brush).
    pub fn remove(&mut self, id: &str) -> bool {
        if self.brushes.len() <= 1 {
            return false;
        }
        let before = self.brushes.len();
        self.brushes.retain(|b| b.id != id);
        self.brushes.len() < before
    }

    /// Loads brush JSON definitions from `dir`.
    ///
    /// If `dir` contains no valid `.json` files, seeds it with built-in defaults
    /// and writes them out so users can inspect and customize them immediately.
    pub fn load_from_dir(dir: &Path) -> Self {
        let mut loaded = Vec::new();
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            paths.sort();

            for path in paths {
                if let Ok(content) = fs::read_to_string(&path) {
                    if let Ok(def) = serde_json::from_str::<BrushDefinition>(&content) {
                        loaded.push(def);
                    }
                }
            }
        }

        if loaded.is_empty() {
            let defaults = Self::with_defaults();
            let _ = defaults.save_to_dir(dir);
            return defaults;
        }

        // Preserve default ordering for built-in IDs, followed by custom brushes alphabetically
        let default_order: Vec<String> = default_brushes().into_iter().map(|b| b.id).collect();
        loaded.sort_by(|a, b| {
            let ia = default_order.iter().position(|id| id == &a.id);
            let ib = default_order.iter().position(|id| id == &b.id);
            match (ia, ib) {
                (Some(x), Some(y)) => x.cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.name.cmp(&b.name),
            }
        });

        Self { brushes: loaded }
    }

    /// Saves all brushes in the library as `<id>.json` inside `dir`.
    pub fn save_to_dir(&self, dir: &Path) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        for brush in &self.brushes {
            self.write_brush_file(brush, dir)?;
        }
        Ok(())
    }

    /// Saves a single brush definition by ID to `<dir>/<id>.json`.
    pub fn save_brush(&self, id: &str, dir: &Path) -> io::Result<()> {
        if let Some(brush) = self.get(id) {
            fs::create_dir_all(dir)?;
            self.write_brush_file(brush, dir)?;
        }
        Ok(())
    }

    /// Deletes a brush file `<dir>/<id>.json` if present.
    pub fn delete_brush_file(id: &str, dir: &Path) -> io::Result<()> {
        let path = dir.join(format!("{}.json", sanitize_filename(id)));
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    fn write_brush_file(&self, brush: &BrushDefinition, dir: &Path) -> io::Result<()> {
        let path = dir.join(format!("{}.json", sanitize_filename(&brush.id)));
        let json = serde_json::to_string_pretty(brush)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(path, json)
    }
}

fn sanitize_filename(id: &str) -> String {
    id.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

fn default_brushes() -> Vec<BrushDefinition> {
    vec![
        BrushDefinition {
            id: "g-pen".into(),
            name: "G-Pen".into(),
            category: BrushCategory::Pen,
            icon: "fountain".into(),
            is_eraser: false,
            tip: BrushTipKind::Round,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 8.0,
                hardness: 0.96,
                spacing_ratio: 0.06,
                grain_depth: 0.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.08,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 1.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 12.0,
                    smoothness: 0.78,
                },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "maru-pen".into(),
            name: "Maru Pen".into(),
            category: BrushCategory::Pen,
            icon: "fountain".into(),
            is_eraser: false,
            tip: BrushTipKind::Round,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 4.5,
                hardness: 0.98,
                spacing_ratio: 0.05,
                grain_depth: 0.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.12,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.65,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 10.0,
                    smoothness: 0.72,
                },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "pencil".into(),
            name: "Real Pencil".into(),
            category: BrushCategory::Pencil,
            icon: "pencil".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "chalk".into() },
            grain: PaperGrainKind::Textured {
                id: "sketch_tooth".into(),
            },
            settings: BrushSettings {
                radius: 7.0,
                hardness: 0.85,
                spacing_ratio: 0.08,
                grain_scale: 1.4,
                grain_depth: 0.72,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.35,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.18,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.2 },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "charcoal".into(),
            name: "Charcoal Chalk".into(),
            category: BrushCategory::Pencil,
            icon: "pencil".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "chalk".into() },
            grain: PaperGrainKind::Textured {
                id: "watercolor_cold_press".into(),
            },
            settings: BrushSettings {
                radius: 18.0,
                hardness: 0.75,
                spacing_ratio: 0.12,
                aspect_ratio: 1.4,
                grain_scale: 1.0,
                grain_depth: 0.82,
                scatter_dynamic: Some(DynamicSetting::single(
                    SensorKind::Random,
                    BezierCurve::linear(),
                    0.0,
                )),
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.4,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.15,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "soft-airbrush".into(),
            name: "Soft Airbrush".into(),
            category: BrushCategory::Airbrush,
            icon: "spray".into(),
            is_eraser: false,
            tip: BrushTipKind::Gaussian,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 36.0,
                hardness: 0.0,
                spacing_ratio: 0.04,
                grain_depth: 0.0,
                airbrush_rate: Some(50.0),
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.45,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.05,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "calligraphy".into(),
            name: "Calligraphy Chisel".into(),
            category: BrushCategory::Pen,
            icon: "writing".into(),
            is_eraser: false,
            tip: BrushTipKind::FlatChisel,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 16.0,
                hardness: 0.94,
                spacing_ratio: 0.05,
                aspect_ratio: 2.8,
                is_isotropic: false,
                grain_depth: 0.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.3,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 1.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 14.0,
                    smoothness: 0.85,
                },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "watercolor-wet".into(),
            name: "Watercolor Wet".into(),
            category: BrushCategory::Watercolor,
            icon: "droplet".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "bristle".into() },
            grain: PaperGrainKind::Textured {
                id: "watercolor_cold_press".into(),
            },
            settings: BrushSettings {
                radius: 22.0,
                hardness: 0.65,
                spacing_ratio: 0.08,
                grain_scale: 1.1,
                grain_depth: 0.48,
                wet_edge: 0.72,
                smudge_rate: 0.32,
                color_rate: 0.68,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.4,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.22,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.3 },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "oil-bristle".into(),
            name: "Oil Flat Bristle".into(),
            category: BrushCategory::Paint,
            icon: "palette".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured {
                id: "flat_bristle".into(),
            },
            grain: PaperGrainKind::Textured {
                id: "canvas_weave".into(),
            },
            settings: BrushSettings {
                radius: 24.0,
                hardness: 0.82,
                spacing_ratio: 0.07,
                aspect_ratio: 1.25,
                grain_scale: 1.0,
                grain_depth: 0.35,
                smudge_rate: 0.65,
                color_rate: 0.38,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.35,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 1.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 8.0,
                    smoothness: 0.68,
                },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "hard-eraser".into(),
            name: "Hard Eraser".into(),
            category: BrushCategory::Eraser,
            icon: "eraser".into(),
            is_eraser: true,
            tip: BrushTipKind::Round,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 20.0,
                hardness: 0.92,
                spacing_ratio: 0.08,
                grain_depth: 0.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.25,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 1.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
        },
        BrushDefinition {
            id: "soft-eraser".into(),
            name: "Soft Eraser".into(),
            category: BrushCategory::Eraser,
            icon: "eraser".into(),
            is_eraser: true,
            tip: BrushTipKind::Gaussian,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 32.0,
                hardness: 0.0,
                spacing_ratio: 0.06,
                grain_depth: 0.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.35,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.12,
                    opacity_curve: DynamicsCurve::linear(),
                },
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_library_has_10_valid_brushes() {
        let lib = BrushLibrary::with_defaults();
        assert_eq!(lib.all().len(), 10);
        assert!(lib.get("g-pen").is_some());
        assert!(lib.get("hard-eraser").unwrap().is_eraser);
        assert!(lib.get("soft-eraser").unwrap().is_eraser);
        assert!(!lib.get("g-pen").unwrap().is_eraser);
    }

    #[test]
    fn duplicate_and_remove_work_safely() {
        let mut lib = BrushLibrary::with_defaults();
        let copy_id = lib.duplicate("g-pen").expect("duplicate should succeed").id.clone();
        assert_ne!(copy_id, "g-pen");
        assert_eq!(lib.all().len(), 11);
        assert!(lib.remove(&copy_id));
        assert_eq!(lib.all().len(), 10);
    }

    #[test]
    fn disk_roundtrip_preserves_custom_brushes() {
        let unique = format!(
            "laminis_brush_lib_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);

        let mut lib = BrushLibrary::load_from_dir(&dir);
        assert_eq!(lib.all().len(), 10);

        let copy_id = lib.duplicate("oil-bristle").unwrap().id.clone();
        lib.get_mut(&copy_id).unwrap().settings.radius = 42.0;
        lib.save_brush(&copy_id, &dir).unwrap();

        let reloaded = BrushLibrary::load_from_dir(&dir);
        assert_eq!(reloaded.all().len(), 11);
        let copy = reloaded.get(&copy_id).expect("custom brush should persist");
        assert!((copy.settings.radius - 42.0).abs() < 1e-4);
        assert_eq!(
            copy.tip,
            BrushTipKind::Textured {
                id: "flat_bristle".into()
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
