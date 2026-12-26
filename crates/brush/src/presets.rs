use crate::dynamics::{BrushDynamics, DynamicsCurve};
use crate::settings::{BrushEffect, BrushSettings};
use crate::smoother::SmoothingMode;

/// Built-in artistic brush presets inspired by Krita and professional digital illustration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BrushPreset {
    #[default]
    HardRound,
    SoftAirbrush,
    Pencil,
    Calligraphy,
    Watercolor,
    OilSmudge,
    Eraser,
}

impl BrushPreset {
    pub const ALL: [BrushPreset; 7] = [
        BrushPreset::HardRound,
        BrushPreset::SoftAirbrush,
        BrushPreset::Pencil,
        BrushPreset::Calligraphy,
        BrushPreset::Watercolor,
        BrushPreset::OilSmudge,
        BrushPreset::Eraser,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            Self::HardRound => "Ink Pen",
            Self::SoftAirbrush => "Soft Airbrush",
            Self::Pencil => "Chalk / Pencil",
            Self::Calligraphy => "Calligraphy Chisel",
            Self::Watercolor => "Watercolor Wet",
            Self::OilSmudge => "Oil Paint Smudge",
            Self::Eraser => "Eraser",
        }
    }

    /// Creates brush settings initialized for this preset.
    pub fn create_settings(&self, base_color: [f32; 4], size: f32) -> BrushSettings {
        match self {
            Self::HardRound => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.95,
                spacing_ratio: 0.08,
                tip_mode: 0.0,
                aspect_ratio: 1.0,
                tip_angle: 0.0,
                grain_scale: 1.0,
                grain_depth: 0.0,
                wet_edge: 0.0,
                is_isotropic: true,
                airbrush_rate: None,
                smudge_rate: 0.0,
                color_rate: 1.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.15,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.5,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 10.0,
                    smoothness: 0.75,
                },
                ..Default::default()
            },
            Self::SoftAirbrush => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 1.5,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.0,
                spacing_ratio: 0.04,
                tip_mode: 2.0, // Gaussian Soft
                aspect_ratio: 1.0,
                tip_angle: 0.0,
                grain_scale: 1.0,
                grain_depth: 0.0,
                wet_edge: 0.0,
                is_isotropic: true,
                airbrush_rate: Some(50.0), // 50 dabs/sec continuous spray
                smudge_rate: 0.0,
                color_rate: 1.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.4,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.05,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
            Self::Pencil => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 0.85,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.85,
                spacing_ratio: 0.08,
                tip_mode: 1.0, // Pencil Grain
                aspect_ratio: 1.0,
                tip_angle: 0.0,
                grain_scale: 1.5,
                grain_depth: 0.75,
                wet_edge: 0.0,
                is_isotropic: true,
                airbrush_rate: None,
                smudge_rate: 0.0,
                color_rate: 1.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.35,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.2,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.15 },
                ..Default::default()
            },
            Self::Calligraphy => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 1.25,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.92,
                spacing_ratio: 0.06,
                tip_mode: 3.0, // Flat Chisel
                aspect_ratio: 2.8,
                tip_angle: 0.0,
                grain_scale: 1.0,
                grain_depth: 0.0,
                wet_edge: 0.0,
                is_isotropic: false, // Elliptic anisotropic spacing
                airbrush_rate: None,
                smudge_rate: 0.0,
                color_rate: 1.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.3,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 0.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 14.0,
                    smoothness: 0.85,
                },
                ..Default::default()
            },
            Self::Watercolor => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 1.3,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.65,
                spacing_ratio: 0.08,
                tip_mode: 0.0,
                aspect_ratio: 1.0,
                tip_angle: 0.0,
                grain_scale: 1.2,
                grain_depth: 0.4,
                wet_edge: 0.75, // Pronounced wet edge fringing
                is_isotropic: true,
                airbrush_rate: None,
                smudge_rate: 0.30,
                color_rate: 0.70,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.4,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: true,
                    min_opacity_ratio: 0.25,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.3 },
                ..Default::default()
            },
            Self::OilSmudge => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 1.1,
                color: base_color,
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.80,
                spacing_ratio: 0.07,
                tip_mode: 0.0,
                aspect_ratio: 1.2,
                tip_angle: 0.0,
                grain_scale: 1.0,
                grain_depth: 0.2,
                wet_edge: 0.0,
                is_isotropic: true,
                airbrush_rate: None,
                smudge_rate: 0.65, // Active paint blending
                color_rate: 0.35,  // Picks up canvas paint actively
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.3,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 0.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Stabilizer {
                    delay_radius: 8.0,
                    smoothness: 0.7,
                },
                ..Default::default()
            },
            Self::Eraser => BrushSettings {
                effect: BrushEffect::Paint,
                radius: size * 1.5,
                color: [1.0, 1.0, 1.0, 1.0],
                opacity: 1.0,
                flow: 1.0,
                hardness: 0.90,
                spacing_ratio: 0.09,
                tip_mode: 0.0,
                aspect_ratio: 1.0,
                tip_angle: 0.0,
                grain_scale: 1.0,
                grain_depth: 0.0,
                wet_edge: 0.0,
                is_isotropic: true,
                airbrush_rate: None,
                smudge_rate: 0.0,
                color_rate: 1.0,
                dynamics: BrushDynamics {
                    pressure_size: true,
                    min_size_ratio: 0.2,
                    size_curve: DynamicsCurve::linear(),
                    pressure_opacity: false,
                    min_opacity_ratio: 0.0,
                    opacity_curve: DynamicsCurve::linear(),
                },
                size_dynamic: None,
                opacity_dynamic: None,
                flow_dynamic: None,
                angle_dynamic: None,
                scatter_dynamic: None,
                spacing_dynamic: None,
                smoothing: SmoothingMode::Weighted { factor: 0.25 },
                ..Default::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_presets_creation() {
        for preset in BrushPreset::ALL {
            let settings = preset.create_settings([0.0, 0.0, 0.0, 1.0], 20.0);
            assert!(settings.radius > 0.0);
            assert!(settings.spacing_pixels() > 0.0);
            assert_eq!(settings.spacing_ratio, settings.spacing_ratio.clamp(0.01, 1.0));
        }
    }
}
