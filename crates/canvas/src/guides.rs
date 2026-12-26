//! Symmetry & Perspective Rulers, Pixel Grid, and Raster Shape (Line/Rect/Ellipse) engine.

use std::f32::consts::{PI, TAU};

use glam::Vec2;
use laminis_brush::{BrushSettings, DabInstance, SensorSnapshot};

/// Configurable canvas pixel grid overlay & snapping settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridSettings {
    pub visible: bool,
    pub spacing_px: f32,
    pub subdivisions: u32,
    pub snap: bool,
}

impl Default for GridSettings {
    fn default() -> Self {
        Self {
            visible: false,
            spacing_px: 64.0,
            subdivisions: 4,
            snap: false,
        }
    }
}

impl GridSettings {
    /// Returns the minor grid step in canvas pixels.
    pub fn minor_step(&self) -> f32 {
        (self.spacing_px.clamp(8.0, 512.0)) / (self.subdivisions.clamp(1, 8) as f32)
    }

    /// Snaps a canvas coordinate to the nearest minor grid intersection when `snap` is active.
    pub fn snap_point(&self, pt: Vec2) -> Vec2 {
        if !self.snap || !self.visible {
            return pt;
        }
        let step = self.minor_step();
        Vec2::new((pt.x / step).round() * step, (pt.y / step).round() * step)
    }
}

/// Symmetry drawing axis mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SymmetryMode {
    #[default]
    Vertical,
    Horizontal,
    Quadrant,
    Radial,
}

impl SymmetryMode {
    pub const ALL: [Self; 4] = [Self::Vertical, Self::Horizontal, Self::Quadrant, Self::Radial];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
            Self::Quadrant => "quadrant",
            Self::Radial => "radial",
        }
    }

    pub fn from_str_id(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == s)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Vertical => "Vertical",
            Self::Horizontal => "Horizontal",
            Self::Quadrant => "4-Way",
            Self::Radial => "Radial",
        }
    }
}

/// The ruler after this one when stepping through a ruler's modes: from off to
/// the first mode, through them all, and off again. Off, it keeps the mode.
fn step<M: Copy + PartialEq>(enabled: &mut bool, mode: &mut M, all: &[M]) {
    let next = if *enabled {
        let at = all.iter().position(|m| m == mode).map_or(0, |at| at + 1);
        all.get(at)
    } else {
        all.first()
    };
    *enabled = next.is_some();
    if let Some(next) = next {
        *mode = *next;
    }
}

/// Live Symmetry Ruler state (replicates brush dabs and shapes across mirror/radial axes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetryRuler {
    pub enabled: bool,
    /// Kept while it is off.
    pub mode: SymmetryMode,
    /// Normalized axis origin `(0..1, 0..1)` relative to canvas dimensions.
    pub center: Vec2,
    /// Number of rotational spokes in `SymmetryMode::Radial` (`2..=16`).
    pub radial_count: u32,
}

impl Default for SymmetryRuler {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: SymmetryMode::default(),
            center: Vec2::new(0.5, 0.5),
            radial_count: 6,
        }
    }
}

impl SymmetryRuler {
    pub fn is_active(&self) -> bool {
        self.enabled
    }

    /// Steps from off through every mode and back to off.
    pub fn cycle(&mut self) {
        step(&mut self.enabled, &mut self.mode, &SymmetryMode::ALL);
    }

    pub fn label(&self) -> &'static str {
        if self.enabled { self.mode.label() } else { "Off" }
    }

    pub fn gpu_id(&self) -> u32 {
        if !self.enabled {
            return 0;
        }
        match self.mode {
            SymmetryMode::Vertical => 1,
            SymmetryMode::Horizontal => 2,
            SymmetryMode::Quadrant => 3,
            SymmetryMode::Radial => 4,
        }
    }

    pub fn center_px(&self, canvas_w: f32, canvas_h: f32) -> Vec2 {
        Vec2::new(self.center.x * canvas_w, self.center.y * canvas_h)
    }

    /// Replicates a batch of `DabInstance`s across all active symmetry axes/spokes.
    pub fn expand_dabs(
        &self,
        dabs: &[DabInstance],
        canvas_w: f32,
        canvas_h: f32,
    ) -> Vec<DabInstance> {
        if !self.enabled || dabs.is_empty() {
            return dabs.to_vec();
        }
        let c = self.center_px(canvas_w, canvas_h);
        match self.mode {
            SymmetryMode::Vertical => {
                let mut out = Vec::with_capacity(dabs.len() * 2);
                for &d in dabs {
                    out.push(d);
                    let mut m = d;
                    m.position[0] = 2.0 * c.x - d.position[0];
                    m.rotation = -d.rotation;
                    out.push(m);
                }
                out
            }
            SymmetryMode::Horizontal => {
                let mut out = Vec::with_capacity(dabs.len() * 2);
                for &d in dabs {
                    out.push(d);
                    let mut m = d;
                    m.position[1] = 2.0 * c.y - d.position[1];
                    m.rotation = -d.rotation;
                    out.push(m);
                }
                out
            }
            SymmetryMode::Quadrant => {
                let mut out = Vec::with_capacity(dabs.len() * 4);
                for &d in dabs {
                    out.push(d);

                    let mut mx = d;
                    mx.position[0] = 2.0 * c.x - d.position[0];
                    mx.rotation = -d.rotation;
                    out.push(mx);

                    let mut my = d;
                    my.position[1] = 2.0 * c.y - d.position[1];
                    my.rotation = -d.rotation;
                    out.push(my);

                    let mut mxy = d;
                    mxy.position[0] = 2.0 * c.x - d.position[0];
                    mxy.position[1] = 2.0 * c.y - d.position[1];
                    mxy.rotation = d.rotation + PI;
                    out.push(mxy);
                }
                out
            }
            SymmetryMode::Radial => {
                let n = self.radial_count.clamp(2, 16);
                let mut out = Vec::with_capacity(dabs.len() * n as usize);
                for &d in dabs {
                    let rel = Vec2::new(d.position[0] - c.x, d.position[1] - c.y);
                    for k in 0..n {
                        if k == 0 {
                            out.push(d);
                            continue;
                        }
                        let angle = TAU * (k as f32) / (n as f32);
                        let (sin_a, cos_a) = angle.sin_cos();
                        let rot = Vec2::new(
                            rel.x * cos_a - rel.y * sin_a,
                            rel.x * sin_a + rel.y * cos_a,
                        );
                        let mut m = d;
                        m.position = [c.x + rot.x, c.y + rot.y];
                        m.rotation = d.rotation + angle;
                        out.push(m);
                    }
                }
                out
            }
        }
    }

    /// Maps a point `p` back to all symmetric source coordinates (inverse transforms)
    /// so filled shapes can evaluate exact SDF coverage across every symmetry copy.
    pub fn inverse_points(&self, pt: Vec2, canvas_w: f32, canvas_h: f32) -> Vec<Vec2> {
        if !self.enabled {
            return vec![pt];
        }
        let c = self.center_px(canvas_w, canvas_h);
        match self.mode {
            SymmetryMode::Vertical => vec![pt, Vec2::new(2.0 * c.x - pt.x, pt.y)],
            SymmetryMode::Horizontal => vec![pt, Vec2::new(pt.x, 2.0 * c.y - pt.y)],
            SymmetryMode::Quadrant => vec![
                pt,
                Vec2::new(2.0 * c.x - pt.x, pt.y),
                Vec2::new(pt.x, 2.0 * c.y - pt.y),
                Vec2::new(2.0 * c.x - pt.x, 2.0 * c.y - pt.y),
            ],
            SymmetryMode::Radial => {
                let n = self.radial_count.clamp(2, 16);
                let rel = pt - c;
                let mut out = Vec::with_capacity(n as usize);
                for k in 0..n {
                    let angle = -TAU * (k as f32) / (n as f32);
                    let (sin_a, cos_a) = angle.sin_cos();
                    out.push(Vec2::new(
                        c.x + rel.x * cos_a - rel.y * sin_a,
                        c.y + rel.x * sin_a + rel.y * cos_a,
                    ));
                }
                out
            }
        }
    }
}

/// Perspective ruler vanishing-point configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PerspectiveMode {
    #[default]
    OnePoint,
    TwoPoint,
}

impl PerspectiveMode {
    pub const ALL: [Self; 2] = [Self::OnePoint, Self::TwoPoint];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OnePoint => "one_point",
            Self::TwoPoint => "two_point",
        }
    }

    pub fn from_str_id(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == s)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::OnePoint => "1-Point",
            Self::TwoPoint => "2-Point",
        }
    }
}

/// Perspective ruler with horizon, vanishing points, and magnetic stroke snapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerspectiveRuler {
    pub enabled: bool,
    /// Kept while it is off.
    pub mode: PerspectiveMode,
    /// Normalized horizon Y coordinate (`0..1`), default `0.45`.
    pub horizon_y: f32,
    /// Normalized VP1 X coordinate (`-1.5..2.5`).
    pub vp1_x: f32,
    /// Normalized VP2 X coordinate (`-1.5..2.5`, used in TwoPoint mode).
    pub vp2_x: f32,
    /// When true, freehand pen/brush strokes magnetically lock onto the closest perspective axis.
    pub snap_enabled: bool,
    /// Number of visual guide rays emitted per vanishing point.
    pub ray_count: u32,
}

impl Default for PerspectiveRuler {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: PerspectiveMode::default(),
            horizon_y: 0.45,
            vp1_x: 0.5,
            vp2_x: 0.85,
            snap_enabled: true,
            ray_count: 16,
        }
    }
}

impl PerspectiveRuler {
    pub fn is_active(&self) -> bool {
        self.enabled
    }

    /// Steps from off through every mode and back to off.
    pub fn cycle(&mut self) {
        let mut mode = self.mode;
        step(&mut self.enabled, &mut mode, &PerspectiveMode::ALL);
        self.set_mode(mode);
    }

    /// Changes the mode. Points the user left where they are by default take
    /// the default places of the new mode: one in the middle, two apart.
    pub fn set_mode(&mut self, mode: PerspectiveMode) {
        let near = |a: f32, b: f32| (a - b).abs() < 0.05;
        match mode {
            PerspectiveMode::TwoPoint if near(self.vp1_x, 0.5) => {
                self.vp1_x = 0.15;
                self.vp2_x = 0.85;
            }
            PerspectiveMode::OnePoint if near(self.vp1_x, 0.15) && near(self.vp2_x, 0.85) => {
                self.vp1_x = 0.5;
            }
            _ => {}
        }
        self.mode = mode;
    }

    pub fn label(&self) -> &'static str {
        if self.enabled { self.mode.label() } else { "Off" }
    }

    pub fn gpu_id(&self) -> u32 {
        if !self.enabled {
            return 0;
        }
        match self.mode {
            PerspectiveMode::OnePoint => 1,
            PerspectiveMode::TwoPoint => 2,
        }
    }

    pub fn is_snapping(&self) -> bool {
        self.is_active() && self.snap_enabled
    }

    pub fn horizon_px(&self, canvas_h: f32) -> f32 {
        self.horizon_y * canvas_h
    }

    pub fn vp1_px(&self, canvas_w: f32, canvas_h: f32) -> Vec2 {
        Vec2::new(self.vp1_x * canvas_w, self.horizon_y * canvas_h)
    }

    pub fn vp2_px(&self, canvas_w: f32, canvas_h: f32) -> Vec2 {
        Vec2::new(self.vp2_x * canvas_w, self.horizon_y * canvas_h)
    }
}

/// Per-stroke magnetic lock state for Perspective Ruler snapping.
#[derive(Clone, Copy, Debug)]
pub struct PerspectiveStrokeLock {
    origin: Vec2,
    locked_dir: Option<Vec2>,
}

impl PerspectiveStrokeLock {
    pub fn begin(origin: Vec2) -> Self {
        Self {
            origin,
            locked_dir: None,
        }
    }

    /// Snaps `pt` onto the best-matching perspective ray (vertical, horizontal in 1-pt, or VP1/VP2 ray).
    pub fn snap_point(
        &mut self,
        pt: Vec2,
        ruler: &PerspectiveRuler,
        canvas_w: f32,
        canvas_h: f32,
    ) -> Vec2 {
        if !ruler.is_snapping() {
            return pt;
        }
        if let Some(dir) = self.locked_dir {
            let proj = (pt - self.origin).dot(dir);
            return self.origin + dir * proj;
        }

        let delta = pt - self.origin;
        if delta.length_squared() < 36.0 {
            // Wait until the artist moves 6 canvas pixels before committing the lock direction.
            return self.origin;
        }
        let move_dir = delta.normalize();

        let mut candidates = Vec::with_capacity(4);
        candidates.push(Vec2::new(0.0, 1.0)); // Vertical
        if ruler.mode == PerspectiveMode::OnePoint {
            candidates.push(Vec2::new(1.0, 0.0)); // Horizontal
        }
        let vp1 = ruler.vp1_px(canvas_w, canvas_h);
        if (vp1 - self.origin).length_squared() > 1.0 {
            candidates.push((vp1 - self.origin).normalize());
        }
        if ruler.mode == PerspectiveMode::TwoPoint {
            let vp2 = ruler.vp2_px(canvas_w, canvas_h);
            if (vp2 - self.origin).length_squared() > 1.0 {
                candidates.push((vp2 - self.origin).normalize());
            }
        }

        let best = candidates
            .into_iter()
            .max_by(|a, b| {
                a.dot(move_dir)
                    .abs()
                    .partial_cmp(&b.dot(move_dir).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(move_dir);

        self.locked_dir = Some(best);
        let proj = delta.dot(best);
        self.origin + best * proj
    }
}

/// Raster shape tool geometry kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeKind {
    Line,
    Rect,
    Ellipse,
}

impl ShapeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Rect => "rect",
            Self::Ellipse => "ellipse",
        }
    }

    pub fn from_str_id(s: &str) -> Option<Self> {
        match s {
            "line" | "shape_line" => Some(Self::Line),
            "rect" | "shape_rect" => Some(Self::Rect),
            "ellipse" | "shape_ellipse" => Some(Self::Ellipse),
            _ => None,
        }
    }

    pub fn gpu_id(&self) -> u32 {
        match self {
            Self::Line => 0,
            Self::Rect => 1,
            Self::Ellipse => 2,
        }
    }
}

/// Live canvas-space drag preview state for Line / Rectangle / Ellipse tools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapePreview {
    pub active: bool,
    pub kind: ShapeKind,
    pub start: Vec2,
    pub end: Vec2,
    pub filled: bool,
    pub stroke_width_px: f32,
}

impl Default for ShapePreview {
    fn default() -> Self {
        Self {
            active: false,
            kind: ShapeKind::Line,
            start: Vec2::ZERO,
            end: Vec2::ZERO,
            filled: false,
            stroke_width_px: 8.0,
        }
    }
}

/// Bundled guides + live shape preview state passed into GPU presentation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CanvasGuides {
    pub grid: GridSettings,
    pub symmetry: SymmetryRuler,
    pub perspective: PerspectiveRuler,
    pub shape_preview: ShapePreview,
}

impl CanvasGuides {
    pub fn any_visible(&self) -> bool {
        self.grid.visible
            || self.symmetry.is_active()
            || self.perspective.is_active()
            || self.shape_preview.active
    }
}

/// Applies Shift-key constraints to shape endpoints:
/// - `Line`: snaps angle to nearest 15° increment
/// - `Rect` / `Ellipse`: locks aspect ratio 1:1 (square / circle)
pub fn constrain_shape_end(kind: ShapeKind, start: Vec2, end: Vec2, shift_held: bool) -> Vec2 {
    if !shift_held {
        return end;
    }
    let d = end - start;
    match kind {
        ShapeKind::Line => {
            let len = d.length();
            if len < 1e-4 {
                return end;
            }
            let step = PI / 12.0; // 15 degrees
            let snapped_angle = (d.y.atan2(d.x) / step).round() * step;
            let (s, c) = snapped_angle.sin_cos();
            start + Vec2::new(c * len, s * len)
        }
        ShapeKind::Rect | ShapeKind::Ellipse => {
            let side = d.x.abs().max(d.y.abs());
            let sx = if d.x < 0.0 { -1.0 } else { 1.0 };
            let sy = if d.y < 0.0 { -1.0 } else { 1.0 };
            start + Vec2::new(sx * side, sy * side)
        }
    }
}

fn make_dab(pos: Vec2, direction: f32, settings: &BrushSettings) -> DabInstance {
    let [r, g, b, a] = settings.color;
    DabInstance {
        position: [pos.x, pos.y],
        radius: settings.radius.max(0.5),
        hardness: settings.hardness,
        color: [r, g, b, a * settings.flow],
        rotation: settings.tip_rotation(direction, &SensorSnapshot::default()),
        tip_mode: settings.tip_mode,
        aspect_ratio: settings.aspect_ratio,
        grain_scale: settings.grain_scale,
        grain_depth: settings.grain_depth,
        tip_tex_index: settings.tip_tex_index.map(|i| i as f32).unwrap_or(-1.0),
        grain_tex_index: settings.grain_tex_index.map(|i| i as f32).unwrap_or(-1.0),
    }
}

fn push_segment_dabs(a: Vec2, b: Vec2, step: f32, settings: &BrushSettings, out: &mut Vec<DabInstance>) {
    let delta = b - a;
    let dist = delta.length();
    if dist < 1e-3 {
        out.push(make_dab(a, 0.0, settings));
        return;
    }
    let count = ((dist / step).ceil() as usize).max(1);
    for i in 0..=count {
        let t = i as f32 / count as f32;
        out.push(make_dab(a + delta * t, delta.y.atan2(delta.x), settings));
    }
}

/// Generates evenly-spaced brush `DabInstance`s along the outline of a Line, Rectangle, or Ellipse,
/// preserving active brush diameter, hardness, tip texture, paper grain, and color.
pub fn generate_shape_outline_dabs(
    kind: ShapeKind,
    start: Vec2,
    end: Vec2,
    settings: &BrushSettings,
) -> Vec<DabInstance> {
    let step = (settings.radius * 2.0 * settings.spacing_ratio.clamp(0.04, 0.5)).max(1.0);
    let mut out = Vec::new();
    match kind {
        ShapeKind::Line => {
            push_segment_dabs(start, end, step, settings, &mut out);
        }
        ShapeKind::Rect => {
            let x0 = start.x.min(end.x);
            let y0 = start.y.min(end.y);
            let x1 = start.x.max(end.x);
            let y1 = start.y.max(end.y);
            let tl = Vec2::new(x0, y0);
            let tr = Vec2::new(x1, y0);
            let br = Vec2::new(x1, y1);
            let bl = Vec2::new(x0, y1);
            push_segment_dabs(tl, tr, step, settings, &mut out);
            push_segment_dabs(tr, br, step, settings, &mut out);
            push_segment_dabs(br, bl, step, settings, &mut out);
            push_segment_dabs(bl, tl, step, settings, &mut out);
        }
        ShapeKind::Ellipse => {
            let cx = (start.x + end.x) * 0.5;
            let cy = (start.y + end.y) * 0.5;
            let rx = ((end.x - start.x).abs() * 0.5).max(0.5);
            let ry = ((end.y - start.y).abs() * 0.5).max(0.5);
            // Ramanujan ellipse perimeter approximation for uniform dab spacing
            let h = ((rx - ry) / (rx + ry)).powi(2);
            let perim = PI * (rx + ry) * (1.0 + (3.0 * h) / (10.0 + (4.0 - 3.0 * h).sqrt()));
            let samples = ((perim / step).ceil() as usize).clamp(24, 4096);
            for i in 0..samples {
                let theta = TAU * (i as f32) / (samples as f32);
                let (s, c) = theta.sin_cos();
                let direction = (ry * c).atan2(-rx * s);
                out.push(make_dab(Vec2::new(cx + rx * c, cy + ry * s), direction, settings));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetry_vertical_quadrant_and_radial_expand_correctly() {
        let dab = DabInstance {
            position: [100.0, 200.0],
            radius: 10.0,
            hardness: 0.8,
            color: [1.0, 0.0, 0.0, 1.0],
            rotation: 0.25,
            tip_mode: 0.0,
            aspect_ratio: 1.0,
            grain_scale: 1.0,
            grain_depth: 0.0,
            tip_tex_index: -1.0,
            grain_tex_index: -1.0,
        };

        let mut sym = SymmetryRuler::default();
        assert_eq!(sym.expand_dabs(&[dab], 1000.0, 1000.0).len(), 1);
        sym.enabled = true;
        let v = sym.expand_dabs(&[dab], 1000.0, 1000.0);
        assert_eq!(v.len(), 2);
        assert!((v[1].position[0] - 900.0).abs() < 1e-3);
        assert!((v[1].position[1] - 200.0).abs() < 1e-3);

        sym.mode = SymmetryMode::Quadrant;
        let q = sym.expand_dabs(&[dab], 1000.0, 1000.0);
        assert_eq!(q.len(), 4);

        sym.mode = SymmetryMode::Radial;
        sym.radial_count = 6;
        let r = sym.expand_dabs(&[dab], 1000.0, 1000.0);
        assert_eq!(r.len(), 6);
        // Opposite spoke (k=3, 180 deg) mirrors across center (500, 500) -> (900, 800)
        assert!((r[3].position[0] - 900.0).abs() < 1e-2);
        assert!((r[3].position[1] - 800.0).abs() < 1e-2);
    }

    #[test]
    fn cycling_goes_from_off_through_the_modes_and_off_keeps_the_mode() {
        let mut sym = SymmetryRuler::default();
        let mut seen = Vec::new();
        for _ in 0..6 {
            sym.cycle();
            seen.push(sym.label());
        }
        assert_eq!(seen, ["Vertical", "Horizontal", "4-Way", "Radial", "Off", "Vertical"]);
        sym.mode = SymmetryMode::Quadrant;
        sym.enabled = false;
        assert_eq!((sym.mode, sym.gpu_id()), (SymmetryMode::Quadrant, 0));

        let mut ruler = PerspectiveRuler::default();
        ruler.cycle();
        ruler.cycle();
        assert_eq!((ruler.label(), ruler.vp1_x), ("2-Point", 0.15));
        ruler.cycle();
        assert_eq!(ruler.label(), "Off");
        ruler.cycle();
        assert_eq!((ruler.label(), ruler.vp1_x), ("1-Point", 0.5));
    }

    #[test]
    fn perspective_stroke_lock_snaps_toward_vanishing_point() {
        let mut ruler = PerspectiveRuler::default();
        ruler.enabled = true;
        ruler.horizon_y = 0.5;
        ruler.vp1_x = 0.5; // VP at (500, 500) on 1000x1000 canvas

        let mut lock = PerspectiveStrokeLock::begin(Vec2::new(100.0, 100.0));
        // Move diagonally toward VP (500, 500) with slight hand wobble
        let snapped = lock.snap_point(Vec2::new(140.0, 136.0), &ruler, 1000.0, 1000.0);
        // Exact ray from (100,100) to (500,500) has x == y
        assert!((snapped.x - snapped.y).abs() < 1e-2);
    }

    #[test]
    fn shape_constrain_and_outline_dabs() {
        let constrained_rect =
            constrain_shape_end(ShapeKind::Rect, Vec2::new(10.0, 10.0), Vec2::new(110.0, 50.0), true);
        assert!((constrained_rect.x - 110.0).abs() < 1e-3);
        assert!((constrained_rect.y - 110.0).abs() < 1e-3);

        let settings = BrushSettings::default();
        let line_dabs = generate_shape_outline_dabs(
            ShapeKind::Line,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            &settings,
        );
        assert!(line_dabs.len() >= 10);

        let ell_dabs = generate_shape_outline_dabs(
            ShapeKind::Ellipse,
            Vec2::new(0.0, 0.0),
            Vec2::new(200.0, 100.0),
            &settings,
        );
        assert!(ell_dabs.len() >= 24);
    }
}
