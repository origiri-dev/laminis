//! Data-driven brush / sub-tool definitions and persistent library management.
//!
//! Each brush is serialized as an individual JSON file under the user's
//! `brushes/` directory (`AppPaths::brushes_dir()`), allowing artists to
//! duplicate, tweak, organize, and share custom sub-tools.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::dynamic::DynamicSetting;
use crate::settings::{BrushEffect, BrushSettings, TipDirection};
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
    Blend,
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
            Self::Blend => "Blend",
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
    /// The settings to have at hand with this brush, by the names the application gives them;
    /// `None` for its usual ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_settings: Option<Vec<String>>,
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

/// What is stored in place of a built-in brush that the user removed.
#[derive(Serialize, Deserialize)]
struct RemovedBrush {
    id: String,
    removed: bool,
}

/// Collection of available brush definitions with disk persistence.
#[derive(Clone, Debug, Default)]
pub struct BrushLibrary {
    brushes: Vec<BrushDefinition>,
}

impl BrushLibrary {
    /// Creates a library populated with the built-in illustration sub-tools.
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

    /// The built-in brushes, with what is stored in `dir`: brushes that take the place of the
    /// built-in one of the same id or come after them, and which built-in ones were removed.
    pub fn load_from_dir(dir: &Path) -> Self {
        let mut library = Self::with_defaults();
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            paths.sort();

            for path in paths {
                let Ok(content) = fs::read_to_string(&path) else {
                    continue;
                };
                if let Ok(mut def) = serde_json::from_str::<BrushDefinition>(&content) {
                    def.settings.migrate();
                    if !is_outdated_original(&def) {
                        library.add(def);
                    }
                } else if let Ok(gone) = serde_json::from_str::<RemovedBrush>(&content)
                    && gone.removed
                {
                    library.remove(&gone.id);
                }
            }
        }

        // Preserve default ordering for built-in IDs, followed by custom brushes alphabetically
        let default_order: Vec<String> = default_brushes().into_iter().map(|b| b.id).collect();
        library.brushes.sort_by(|a, b| {
            let ia = default_order.iter().position(|id| id == &a.id);
            let ib = default_order.iter().position(|id| id == &b.id);
            match (ia, ib) {
                (Some(x), Some(y)) => x.cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.name.cmp(&b.name),
            }
        });

        library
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

    /// Forgets a stored brush. A built-in one stays removed.
    pub fn delete_brush_file(id: &str, dir: &Path) -> io::Result<()> {
        let path = dir.join(format!("{}.json", sanitize_filename(id)));
        if default_brushes().iter().any(|b| b.id == id) {
            let gone = RemovedBrush {
                id: id.to_string(),
                removed: true,
            };
            fs::create_dir_all(dir)?;
            fs::write(path, serde_json::to_string_pretty(&gone)?)?;
        } else if path.exists() {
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

/// Whether a stored brush is a built-in one as it was before it was improved. Every built-in
/// brush used to be stored, changed or not; such a copy is not what the user made of it.
fn is_outdated_original(stored: &BrushDefinition) -> bool {
    let brushes = default_brushes();
    let Some(mut original) = brushes.into_iter().find(|b| b.id == stored.id) else {
        return false;
    };
    match original.id.as_str() {
        "calligraphy" => {
            original.settings.tip_direction = TipDirection::Stroke;
            original.settings.tip_angle = 0.0;
            original.settings.radius = 16.0;
        }
        "oil-bristle" => {
            original.tip = BrushTipKind::Textured {
                id: "flat_bristle".into(),
            };
            original.settings.tip_angle = 0.0;
            original.settings.flow = 1.0;
        }
        "watercolor-wet" => original.settings.angle_dynamic = None,
        _ => return false,
    }
    *stored == original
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
                size_dynamic: Some(DynamicSetting::pressure(0.08)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 12.0,
                    smoothness: 0.78,
                },
                ..Default::default()
            },
            pinned_settings: None,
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
                size_dynamic: Some(DynamicSetting::pressure(0.12)),
                flow_dynamic: Some(DynamicSetting::pressure(0.65)),
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 10.0,
                    smoothness: 0.72,
                },
                ..Default::default()
            },
            pinned_settings: None,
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
                size_dynamic: Some(DynamicSetting::pressure(0.35)),
                flow_dynamic: Some(DynamicSetting::pressure(0.18)),
                smoothing: SmoothingMode::Weighted { factor: 0.2 },
                ..Default::default()
            },
            pinned_settings: None,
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
                scatter: 1.0,
                size_dynamic: Some(DynamicSetting::pressure(0.4)),
                flow_dynamic: Some(DynamicSetting::pressure(0.15)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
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
                size_dynamic: Some(DynamicSetting::pressure(0.45)),
                flow_dynamic: Some(DynamicSetting::pressure(0.05)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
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
                radius: 8.0,
                hardness: 0.94,
                spacing_ratio: 0.05,
                aspect_ratio: 2.8,
                tip_direction: TipDirection::Fixed,
                tip_angle: -FRAC_PI_4,
                is_isotropic: false,
                grain_depth: 0.0,
                size_dynamic: Some(DynamicSetting::pressure(0.3)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 14.0,
                    smoothness: 0.85,
                },
                ..Default::default()
            },
            pinned_settings: None,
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
                angle_dynamic: Some(DynamicSetting::random()),
                hardness: 0.65,
                spacing_ratio: 0.08,
                grain_scale: 1.1,
                grain_depth: 0.48,
                wet_edge: 0.72,
                smudge_rate: 0.32,
                color_rate: 0.68,
                size_dynamic: Some(DynamicSetting::pressure(0.4)),
                flow_dynamic: Some(DynamicSetting::pressure(0.22)),
                smoothing: SmoothingMode::Weighted { factor: 0.3 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "oil-bristle".into(),
            name: "Oil Flat Bristle".into(),
            category: BrushCategory::Paint,
            icon: "palette".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured {
                id: "flat_hair".into(),
            },
            grain: PaperGrainKind::Textured {
                id: "canvas_weave".into(),
            },
            settings: BrushSettings {
                radius: 24.0,
                hardness: 0.82,
                spacing_ratio: 0.07,
                aspect_ratio: 1.25,
                tip_angle: FRAC_PI_2,
                flow: 0.75,
                grain_scale: 1.0,
                grain_depth: 0.35,
                smudge_rate: 0.65,
                color_rate: 0.38,
                size_dynamic: Some(DynamicSetting::pressure(0.35)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 8.0,
                    smoothness: 0.68,
                },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "thick-flat".into(),
            name: "Thick Flat Brush".into(),
            category: BrushCategory::Paint,
            icon: "palette".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "flat_hair".into() },
            grain: PaperGrainKind::Textured { id: "canvas_weave".into() },
            settings: BrushSettings {
                radius: 28.0,
                flow: 0.35,
                hardness: 0.9,
                spacing_ratio: 0.04,
                tip_angle: FRAC_PI_2,
                grain_depth: 0.15,
                color_rate: 0.72,
                size_dynamic: Some(DynamicSetting::pressure(0.7)),
                flow_dynamic: Some(DynamicSetting::pressure(0.35)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "thick-round".into(),
            name: "Thick Round Brush".into(),
            category: BrushCategory::Paint,
            icon: "palette".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "bristle".into() },
            grain: PaperGrainKind::Textured { id: "canvas_weave".into() },
            settings: BrushSettings {
                radius: 22.0,
                flow: 0.3,
                hardness: 0.9,
                spacing_ratio: 0.05,
                grain_depth: 0.12,
                color_rate: 0.6,
                size_dynamic: Some(DynamicSetting::pressure(0.4)),
                flow_dynamic: Some(DynamicSetting::pressure(0.4)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "painting-knife".into(),
            name: "Painting Knife".into(),
            category: BrushCategory::Paint,
            icon: "slice".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "knife".into() },
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 34.0,
                hardness: 1.0,
                spacing_ratio: 0.03,
                tip_angle: FRAC_PI_2,
                grain_depth: 0.0,
                color_rate: 0.45,
                size_dynamic: Some(DynamicSetting::pressure(0.8)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "watercolor-bleed".into(),
            name: "Watercolor Bleed".into(),
            category: BrushCategory::Watercolor,
            icon: "droplet".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "wet_blot".into() },
            grain: PaperGrainKind::Textured { id: "watercolor_cold_press".into() },
            settings: BrushSettings {
                radius: 34.0,
                hardness: 0.3,
                spacing_ratio: 0.09,
                flow: 0.35,
                angle_dynamic: Some(DynamicSetting::random()),
                grain_depth: 0.2,
                wet_edge: 0.6,
                color_rate: 0.6,
                size_dynamic: Some(DynamicSetting::pressure(0.55)),
                flow_dynamic: Some(DynamicSetting::pressure(0.3)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "watercolor-wash".into(),
            name: "Watercolor Flat Wash".into(),
            category: BrushCategory::Watercolor,
            icon: "droplet".into(),
            is_eraser: false,
            tip: BrushTipKind::Round,
            grain: PaperGrainKind::Textured { id: "watercolor_cold_press".into() },
            settings: BrushSettings {
                radius: 30.0,
                opacity: 0.7,
                hardness: 0.7,
                spacing_ratio: 0.05,
                grain_depth: 0.15,
                wet_edge: 0.85,
                color_rate: 0.9,
                size_dynamic: Some(DynamicSetting::pressure(0.75)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "watercolor-dry".into(),
            name: "Watercolor Dry Brush".into(),
            category: BrushCategory::Watercolor,
            icon: "droplet".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "bristle".into() },
            grain: PaperGrainKind::Textured { id: "watercolor_cold_press".into() },
            settings: BrushSettings {
                radius: 24.0,
                opacity: 0.85,
                flow: 0.4,
                hardness: 0.6,
                spacing_ratio: 0.08,
                angle_dynamic: Some(DynamicSetting::random()),
                grain_scale: 1.3,
                grain_depth: 0.95,
                wet_edge: 0.2,
                size_dynamic: Some(DynamicSetting::pressure(0.6)),
                flow_dynamic: Some(DynamicSetting::pressure(0.15)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "blend-smear".into(),
            name: "Fingertip".into(),
            category: BrushCategory::Blend,
            icon: "hand-finger".into(),
            is_eraser: false,
            tip: BrushTipKind::Round,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                effect: BrushEffect::Smear,
                radius: 20.0,
                flow: 0.9,
                hardness: 0.35,
                spacing_ratio: 0.05,
                grain_depth: 0.0,
                size_dynamic: Some(DynamicSetting::pressure(0.6)),
                flow_dynamic: Some(DynamicSetting::pressure(0.4)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "blend-blur".into(),
            name: "Blur".into(),
            category: BrushCategory::Blend,
            icon: "blur".into(),
            is_eraser: false,
            tip: BrushTipKind::Gaussian,
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                effect: BrushEffect::Blur,
                radius: 26.0,
                flow: 0.9,
                hardness: 0.0,
                spacing_ratio: 0.1,
                grain_depth: 0.0,
                size_dynamic: Some(DynamicSetting::pressure(0.6)),
                flow_dynamic: Some(DynamicSetting::pressure(0.2)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
        BrushDefinition {
            id: "blend-mix".into(),
            name: "Color Mixer".into(),
            category: BrushCategory::Blend,
            icon: "ripple".into(),
            is_eraser: false,
            tip: BrushTipKind::Textured { id: "bristle".into() },
            grain: PaperGrainKind::None,
            settings: BrushSettings {
                radius: 24.0,
                flow: 0.6,
                hardness: 0.5,
                spacing_ratio: 0.06,
                grain_depth: 0.0,
                smudge_rate: 1.0,
                color_rate: 0.0,
                size_dynamic: Some(DynamicSetting::pressure(0.6)),
                flow_dynamic: Some(DynamicSetting::pressure(0.3)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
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
                size_dynamic: Some(DynamicSetting::pressure(0.25)),
                flow_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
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
                size_dynamic: Some(DynamicSetting::pressure(0.35)),
                flow_dynamic: Some(DynamicSetting::pressure(0.12)),
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            pinned_settings: None,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_library_has_valid_brushes() {
        let lib = BrushLibrary::with_defaults();
        let mut ids: Vec<&str> = lib.all().iter().map(|b| b.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), lib.all().len());
        assert!(lib.get("g-pen").is_some());
        assert!(lib.get("hard-eraser").unwrap().is_eraser);
        assert!(lib.get("soft-eraser").unwrap().is_eraser);
        assert!(!lib.get("g-pen").unwrap().is_eraser);
    }

    #[test]
    fn duplicate_and_remove_work_safely() {
        let mut lib = BrushLibrary::with_defaults();
        let built_in = lib.all().len();
        let copy_id = lib.duplicate("g-pen").expect("duplicate should succeed").id.clone();
        assert_ne!(copy_id, "g-pen");
        assert_eq!(lib.all().len(), built_in + 1);
        assert!(lib.remove(&copy_id));
        assert_eq!(lib.all().len(), built_in);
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
        let built_in = lib.all().len();

        let copy_id = lib.duplicate("oil-bristle").unwrap().id.clone();
        lib.get_mut(&copy_id).unwrap().settings.radius = 42.0;
        lib.save_brush(&copy_id, &dir).unwrap();

        let reloaded = BrushLibrary::load_from_dir(&dir);
        assert_eq!(reloaded.all().len(), built_in + 1);
        let copy = reloaded.get(&copy_id).expect("custom brush should persist");
        assert!((copy.settings.radius - 42.0).abs() < 1e-4);
        assert_eq!(
            copy.tip,
            BrushTipKind::Textured {
                id: "flat_hair".into()
            }
        );

        // A changed built-in brush takes the place of the original, a removed one stays away
        lib.get_mut("g-pen").unwrap().settings.radius = 3.0;
        lib.save_brush("g-pen", &dir).unwrap();
        BrushLibrary::delete_brush_file("pencil", &dir).unwrap();
        BrushLibrary::delete_brush_file(&copy_id, &dir).unwrap();
        let reloaded = BrushLibrary::load_from_dir(&dir);
        assert_eq!(reloaded.all().len(), built_in - 1);
        assert_eq!(reloaded.all()[0].settings.radius, 3.0);
        assert!(reloaded.get("pencil").is_none());

        // A stored original does not keep an improved one away, a changed one stays
        let mut old = lib.get("calligraphy").unwrap().clone();
        old.settings.tip_direction = TipDirection::Stroke;
        old.settings.tip_angle = 0.0;
        let changed = (5.0, 5.0, TipDirection::Stroke);
        for (stored, radius, direction) in [(16.0, 8.0, TipDirection::Fixed), changed] {
            old.settings.radius = stored;
            lib.add(old.clone());
            lib.save_brush("calligraphy", &dir).unwrap();
            let read = BrushLibrary::load_from_dir(&dir);
            let read = &read.get("calligraphy").unwrap().settings;
            assert_eq!((read.radius, read.tip_direction), (radius, direction));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn older_files_paint_as_they_did() {
        let old = r#"{
            "id": "old", "name": "Old",
            "settings": {
                "radius": 9.0,
                "dynamics": {
                    "pressure_size": true, "min_size_ratio": 0.3,
                    "size_curve": { "points": [] },
                    "pressure_opacity": true, "min_opacity_ratio": 0.5
                },
                "size_dynamic": null, "opacity_dynamic": null, "flow_dynamic": null,
                "scatter_dynamic": {
                    "channels": [{
                        "sensor": "Random", "weight": 1.0,
                        "curve": { "p1": [0.33, 0.33], "p2": [0.66, 0.66] }
                    }],
                    "min_ratio": 0.0
                }
            }
        }"#;
        let mut brush: BrushDefinition = serde_json::from_str(old).unwrap();
        brush.settings.migrate();
        let sensors = crate::SensorSnapshot {
            pressure: 0.5,
            ..Default::default()
        };
        let settings = &brush.settings;
        assert!((settings.evaluate_radius(&sensors) - 9.0 * 0.65).abs() < 1e-3);
        assert!((settings.evaluate_flow(&sensors) - 0.75).abs() < 1e-3);
        assert_eq!(settings.scatter, 1.0);
        // Stored again and read, it stays as it is
        let stored = serde_json::to_string(&brush).unwrap();
        let mut again: BrushDefinition = serde_json::from_str(&stored).unwrap();
        again.settings.migrate();
        assert_eq!(again, brush);
    }
}
