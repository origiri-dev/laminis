use glam::Vec2;
use serde::{Deserialize, Serialize};
use crate::dynamic::DynamicSetting;
use crate::dynamics::OldDynamics;
use crate::sensor::SensorSnapshot;
use crate::smoother::SmoothingMode;
use crate::spacing::SpacingInfo;

/// What a brush does to the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushEffect {
    /// Puts paint down, mixed with what is there as `smudge_rate` and `color_rate` say.
    #[default]
    Paint,
    /// Drags what is there along, like a finger.
    Smear,
    /// Softens what is there.
    Blur,
}

/// What turns the tip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipDirection {
    /// The direction of the stroke.
    #[default]
    Stroke,
    /// Nothing: lines are as wide as the tip is across them, as with a broad nib.
    Fixed,
    /// The direction the pen leans in. Upright, or without a tilt sensor, nothing.
    Tilt,
}

/// Comprehensive settings defining a brush's behavior and stamp parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrushSettings {
    pub effect: BrushEffect,
    /// Nominal radius of the brush in canvas pixels.
    pub radius: f32,
    /// Base RGBA color (straight, 0.0 to 1.0).
    pub color: [f32; 4],
    /// How much of a whole stroke reaches the layer, in [0.0, 1.0]: dabs over each other never
    /// exceed it.
    pub opacity: f32,
    /// How much each dab puts down, in [0.0, 1.0]: dabs over each other add up.
    pub flow: f32,
    /// Edge hardness from 0.0 (fully soft/feathered) to 1.0 (hard-edged).
    pub hardness: f32,
    /// Spacing between dabs as a fraction of diameter (e.g. 0.15 = 15% of diameter).
    pub spacing_ratio: f32,
    /// Tip shape mode: 0.0 = Round SDF, 1.0 = Pencil Grain, 2.0 = Soft Gaussian, 3.0 = Calligraphy Flat.
    pub tip_mode: f32,
    /// Aspect ratio (1.0 = circular, >1.0 = flat chisel).
    pub aspect_ratio: f32,
    pub tip_direction: TipDirection,
    /// How the tip is turned against `tip_direction`, in radians. Following the stroke, its long
    /// side is along it at 0 and across it at a quarter turn, as a flat brush is held.
    pub tip_angle: f32,
    /// Procedural grain scale.
    pub grain_scale: f32,
    /// Depth / contrast of paper grain tooth in [0.0, 1.0].
    pub grain_depth: f32,
    /// How much the paint of a stroke gathers at its rim as watercolor does, in [0.0, 1.0].
    pub wet_edge: f32,
    /// Whether spacing is uniform circular (true) or follows ellipse aspect/rotation (false).
    pub is_isotropic: bool,
    /// Continuous airbrush deposition rate in dabs per second (None if distance-only).
    pub airbrush_rate: Option<f32>,
    /// Color smudge blending rate in [0.0, 1.0] (0.0 = pure deposition, 1.0 = pure smudge).
    pub smudge_rate: f32,
    /// Ratio of loaded brush palette color vs canvas picked color in [0.0, 1.0].
    pub color_rate: f32,
    /// How far dabs are strewn from the stroke, in diameters.
    pub scatter: f32,
    /// What changes the size along a stroke; `None` is always all of it.
    pub size_dynamic: Option<DynamicSetting>,
    /// What changes the flow along a stroke.
    pub flow_dynamic: Option<DynamicSetting>,
    /// What turns the tip besides its direction: a quarter turn back at 0, on at 1.
    pub angle_dynamic: Option<DynamicSetting>,
    /// What changes how far dabs are strewn.
    pub scatter_dynamic: Option<DynamicSetting>,
    /// What changes the spacing.
    pub spacing_dynamic: Option<DynamicSetting>,
    /// From older files, until [`Self::migrate`].
    #[serde(rename = "dynamics", skip_serializing)]
    #[doc(hidden)]
    pub old_dynamics: Option<OldDynamics>,
    /// Stroke smoothing and stabilizer configuration.
    pub smoothing: SmoothingMode,
    /// Runtime-resolved GPU brush tip array layer index (`None` = procedural SDF).
    #[serde(skip)]
    pub tip_tex_index: Option<u32>,
    /// Runtime-resolved GPU paper grain array layer index (`None` = procedural grain).
    #[serde(skip)]
    pub grain_tex_index: Option<u32>,
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self {
            effect: BrushEffect::Paint,
            radius: 16.0,
            color: [0.12, 0.12, 0.15, 1.0], // default dark charcoal
            opacity: 1.0,
            flow: 1.0,
            hardness: 0.8,
            spacing_ratio: 0.12,
            tip_mode: 0.0,
            aspect_ratio: 1.0,
            tip_direction: TipDirection::Stroke,
            tip_angle: 0.0,
            grain_scale: 1.0,
            grain_depth: 0.5,
            wet_edge: 0.0,
            is_isotropic: true,
            airbrush_rate: None,
            smudge_rate: 0.0,
            color_rate: 1.0,
            scatter: 0.0,
            size_dynamic: Some(DynamicSetting::pressure(0.1)),
            flow_dynamic: None,
            angle_dynamic: None,
            scatter_dynamic: None,
            spacing_dynamic: None,
            old_dynamics: None,
            smoothing: SmoothingMode::Weighted { factor: 0.35 },
            tip_tex_index: None,
            grain_tex_index: None,
        }
    }
}

impl BrushSettings {
    /// Brings what an older file said to where it belongs now. It paints the same.
    pub(crate) fn migrate(&mut self) {
        let dynamics = [
            &mut self.size_dynamic,
            &mut self.flow_dynamic,
            &mut self.angle_dynamic,
            &mut self.scatter_dynamic,
            &mut self.spacing_dynamic,
        ];
        for dynamic in dynamics {
            *dynamic = dynamic.take().map(DynamicSetting::migrated);
        }
        if let Some(old) = self.old_dynamics.take() {
            self.size_dynamic = self.size_dynamic.take().or_else(|| old.size());
            self.flow_dynamic = self.flow_dynamic.take().or_else(|| old.flow());
            // It was strewn as far as this alone said
            if self.scatter_dynamic.take().is_some() {
                self.scatter = 1.0;
            }
        }
    }

    /// Whether the brush puts its own color down, rather than only what is there.
    pub fn uses_own_color(&self) -> bool {
        self.effect == BrushEffect::Paint && self.color_rate > 0.0
    }

    /// Computes base step spacing in pixels for isotropic dab generation.
    pub fn spacing_pixels(&self) -> f32 {
        (self.radius * 2.0 * self.spacing_ratio).max(0.5)
    }

    /// Evaluates dynamic spacing info based on current sensors and rotation.
    pub fn spacing_info(&self, sensors: &SensorSnapshot, rotation: f32) -> SpacingInfo {
        let base_spacing = self.spacing_pixels();
        let spacing_factor = if let Some(ref dyn_sp) = self.spacing_dynamic {
            dyn_sp.evaluate_ratio(sensors)
        } else {
            1.0
        };
        let effective_spacing = (base_spacing * spacing_factor).max(0.5);

        let mut info = if self.is_isotropic || (self.aspect_ratio - 1.0).abs() < 1e-3 {
            SpacingInfo::isotropic(effective_spacing)
        } else {
            let sx = effective_spacing;
            let sy = (effective_spacing / self.aspect_ratio.max(0.1)).max(0.5);
            SpacingInfo::anisotropic(sx, sy, rotation)
        };

        if let Some(rate) = self.airbrush_rate {
            info = info.with_airbrush_rate(rate);
        }
        info
    }

    /// Evaluates effective radius given sensor state.
    pub fn evaluate_radius(&self, sensors: &SensorSnapshot) -> f32 {
        let size = self.size_dynamic.as_ref();
        size.map_or(self.radius, |size| size.evaluate(self.radius, sensors)).max(0.5)
    }

    /// Evaluates effective flow factor in [0.0, 1.0] given sensor state.
    pub fn evaluate_flow(&self, sensors: &SensorSnapshot) -> f32 {
        if let Some(ref dyn_flow) = self.flow_dynamic {
            dyn_flow.evaluate(self.flow, sensors).clamp(0.0, 1.0)
        } else {
            self.flow.clamp(0.0, 1.0)
        }
    }

    /// The angle of the tip for a stroke that goes in `direction`, before `angle_dynamic`.
    pub fn tip_rotation(&self, direction: f32, sensors: &SensorSnapshot) -> f32 {
        let turned = match self.tip_direction {
            TipDirection::Stroke => direction,
            TipDirection::Fixed => 0.0,
            TipDirection::Tilt if sensors.tilt_elevation > 0.98 => 0.0,
            TipDirection::Tilt => (sensors.tilt_direction * 2.0 - 1.0) * std::f32::consts::PI,
        };
        turned + self.tip_angle
    }

    /// Whether the tip turns with the stroke so that it shows: a round one does not.
    pub fn turns_with_stroke(&self) -> bool {
        self.tip_direction == TipDirection::Stroke
            && self.angle_dynamic.is_none()
            && (self.aspect_ratio > 1.01 || self.tip_tex_index.is_some())
    }

    /// What `angle_dynamic` turns the tip by, on top of [`Self::tip_rotation`].
    pub fn evaluate_turn(&self, sensors: &SensorSnapshot) -> f32 {
        self.angle_dynamic.as_ref().map_or(0.0, |dynamic| {
            (dynamic.evaluate_ratio(sensors) - 0.5) * std::f32::consts::PI
        })
    }

    /// Evaluates scatter displacement vector given sensor state and drawing direction.
    pub fn evaluate_scatter(&self, sensors: &SensorSnapshot) -> Vec2 {
        let far = self.scatter * self.radius * 2.0;
        let max_scatter = self.scatter_dynamic.as_ref().map_or(far, |d| d.evaluate(far, sensors));
        if max_scatter > 0.0 {
            // Pseudo-random angle and distance
            let rand_angle = sensors.random * std::f32::consts::TAU;
            let rand_dist = (sensors.random * 1.6180339887).fract() * max_scatter;
            Vec2::new(rand_angle.cos() * rand_dist, rand_angle.sin() * rand_dist)
        } else {
            Vec2::ZERO
        }
    }
}
