use glam::{Affine2, Mat4, Vec2, Vec3};

/// 2D Canvas viewport transform handling pan, zoom, rotation, and horizontal/vertical mirror flip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasTransform {
    /// Canvas logical size in pixels (e.g. 2048 x 2048).
    pub canvas_size: Vec2,
    /// Screen viewport size in pixels (e.g. 960 x 640).
    pub viewport_size: Vec2,
    /// Pan offset in screen pixels relative to center.
    pub pan: Vec2,
    /// Zoom scale factor (1.0 = 100%).
    pub zoom: f32,
    /// Rotation in radians.
    pub rotation: f32,
    /// Horizontal mirror display (non-destructive).
    pub flip_x: bool,
    /// Vertical mirror display (non-destructive).
    pub flip_y: bool,
}

impl CanvasTransform {
    pub fn new(canvas_size: Vec2, viewport_size: Vec2) -> Self {
        Self {
            canvas_size,
            viewport_size,
            pan: Vec2::ZERO,
            zoom: 1.0,
            rotation: 0.0,
            flip_x: false,
            flip_y: false,
        }
    }

    #[inline]
    fn signed_scale(&self) -> (f32, f32) {
        let sx = if self.flip_x { -self.zoom } else { self.zoom };
        let sy = if self.flip_y { -self.zoom } else { self.zoom };
        (sx, sy)
    }

    /// Fits the entire canvas comfortably inside the current viewport size.
    pub fn fit_to_viewport(&mut self) {
        if self.canvas_size.x <= 0.0 || self.canvas_size.y <= 0.0 {
            return;
        }
        let scale_x = (self.viewport_size.x * 0.9) / self.canvas_size.x;
        let scale_y = (self.viewport_size.y * 0.9) / self.canvas_size.y;
        self.zoom = scale_x.min(scale_y).clamp(0.01, 10.0);
        self.pan = Vec2::ZERO;
        self.rotation = 0.0;
    }

    /// Zooms to `zoom`, with what is at `screen` staying there.
    pub fn zoom_at(&mut self, screen: Vec2, zoom: f32) {
        let held = self.screen_to_canvas(screen);
        self.zoom = zoom;
        self.pan += screen - self.canvas_to_screen(held);
    }

    /// Resets zoom to 100% centered in the viewport.
    pub fn reset_zoom_100(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    /// Rotates the canvas view by `delta_rad`.
    pub fn rotate_by(&mut self, delta_rad: f32) {
        self.rotation = (self.rotation + delta_rad).rem_euclid(std::f32::consts::TAU);
    }

    /// Resets canvas rotation to 0 radians.
    pub fn reset_rotation(&mut self) {
        self.rotation = 0.0;
    }

    /// Toggles non-destructive horizontal canvas flip.
    pub fn toggle_flip_x(&mut self) {
        self.flip_x = !self.flip_x;
    }

    /// Converts a screen pixel position `[0..width, 0..height]` into canvas pixel coordinates `[0..W, 0..H]`.
    pub fn screen_to_canvas(&self, screen_pos: Vec2) -> Vec2 {
        let view_center = self.viewport_size * 0.5 + self.pan;
        let rel_screen = screen_pos - view_center;

        let cos_r = (-self.rotation).cos();
        let sin_r = (-self.rotation).sin();
        let unrotated = Vec2::new(
            rel_screen.x * cos_r - rel_screen.y * sin_r,
            rel_screen.x * sin_r + rel_screen.y * cos_r,
        );

        let (sx, sy) = self.signed_scale();
        let canvas_center = self.canvas_size * 0.5;
        Vec2::new(unrotated.x / sx, unrotated.y / sy) + canvas_center
    }

    /// Takes canvas pixels to screen pixels, as [`Self::canvas_to_screen`] does.
    pub fn to_screen(&self) -> Affine2 {
        let origin = self.canvas_to_screen(Vec2::ZERO);
        let axis = |unit| self.canvas_to_screen(unit) - origin;
        Affine2::from_cols(axis(Vec2::X), axis(Vec2::Y), origin)
    }

    /// Converts a canvas pixel coordinate `[0..W, 0..H]` into screen pixel position `[0..width, 0..height]`.
    pub fn canvas_to_screen(&self, canvas_pos: Vec2) -> Vec2 {
        let canvas_center = self.canvas_size * 0.5;
        let rel = canvas_pos - canvas_center;
        let (sx, sy) = self.signed_scale();
        let scaled = Vec2::new(rel.x * sx, rel.y * sy);

        let cos_r = self.rotation.cos();
        let sin_r = self.rotation.sin();
        let rotated = Vec2::new(
            scaled.x * cos_r - scaled.y * sin_r,
            scaled.x * sin_r + scaled.y * cos_r,
        );

        let view_center = self.viewport_size * 0.5 + self.pan;
        rotated + view_center
    }

    /// Returns the axis-aligned bounding box `(min, max)` in canvas pixel coordinates
    /// currently visible in the viewport (accounting for zoom, pan, rotation, and flips).
    pub fn visible_canvas_bounds(&self) -> (Vec2, Vec2) {
        let vw = self.viewport_size.x.max(1.0);
        let vh = self.viewport_size.y.max(1.0);
        let corners = [
            self.screen_to_canvas(Vec2::new(0.0, 0.0)),
            self.screen_to_canvas(Vec2::new(vw, 0.0)),
            self.screen_to_canvas(Vec2::new(0.0, vh)),
            self.screen_to_canvas(Vec2::new(vw, vh)),
        ];
        let mut min_pt = corners[0];
        let mut max_pt = corners[0];
        for c in &corners[1..] {
            min_pt = min_pt.min(*c);
            max_pt = max_pt.max(*c);
        }
        (min_pt, max_pt)
    }

    /// Matrix mapping canvas pixel coordinates `[0..W, 0..H, 0.0, 1.0]` into NDC clip space `[-1..1, -1..1]`.
    pub fn view_projection_matrix(&self) -> Mat4 {
        let (vw, vh) = (self.viewport_size.x.max(1.0), self.viewport_size.y.max(1.0));
        #[allow(deprecated)]
        let ortho = Mat4::orthographic_rh(0.0, vw, vh, 0.0, -1.0, 1.0);

        let view_center = self.viewport_size * 0.5 + self.pan;
        let canvas_center = self.canvas_size * 0.5;
        let (sx, sy) = self.signed_scale();

        let transform = Mat4::from_translation(Vec3::new(view_center.x, view_center.y, 0.0))
            * Mat4::from_rotation_z(self.rotation)
            * Mat4::from_scale(Vec3::new(sx, sy, 1.0))
            * Mat4::from_translation(Vec3::new(-canvas_center.x, -canvas_center.y, 0.0));

        ortho * transform
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_screen_to_canvas_roundtrip() {
        let transform = CanvasTransform {
            canvas_size: Vec2::new(2048.0, 2048.0),
            viewport_size: Vec2::new(960.0, 640.0),
            pan: Vec2::new(50.0, -30.0),
            zoom: 1.5,
            rotation: 0.25,
            flip_x: false,
            flip_y: false,
        };

        let orig_canvas = Vec2::new(500.0, 750.0);
        let screen = transform.canvas_to_screen(orig_canvas);
        let back_canvas = transform.screen_to_canvas(screen);

        assert!((orig_canvas.x - back_canvas.x).abs() < 1e-3);
        assert!((orig_canvas.y - back_canvas.y).abs() < 1e-3);
    }

    #[test]
    fn what_is_zoomed_at_stays_where_it_is() {
        let mut transform = CanvasTransform {
            canvas_size: Vec2::new(2048.0, 1024.0),
            viewport_size: Vec2::new(960.0, 640.0),
            pan: Vec2::new(50.0, -30.0),
            zoom: 1.5,
            rotation: 0.4,
            flip_x: true,
            flip_y: false,
        };
        let at = Vec2::new(200.0, 500.0);
        let held = transform.screen_to_canvas(at);
        for zoom in [3.0, 0.2, 12.0] {
            transform.zoom_at(at, zoom);
            assert_eq!(transform.zoom, zoom);
            assert!(transform.canvas_to_screen(held).distance(at) < 0.01);
        }
    }

    #[test]
    fn test_flipped_rotated_roundtrip() {
        let transform = CanvasTransform {
            canvas_size: Vec2::new(2048.0, 2048.0),
            viewport_size: Vec2::new(1280.0, 800.0),
            pan: Vec2::new(-40.0, 25.0),
            zoom: 0.85,
            rotation: 0.7,
            flip_x: true,
            flip_y: false,
        };

        let orig = Vec2::new(1234.5, 678.25);
        let screen = transform.canvas_to_screen(orig);
        let back = transform.screen_to_canvas(screen);
        assert!((orig.x - back.x).abs() < 1e-3);
        assert!((orig.y - back.y).abs() < 1e-3);

        let (min_pt, max_pt) = transform.visible_canvas_bounds();
        assert!(max_pt.x > min_pt.x);
        assert!(max_pt.y > min_pt.y);
    }
}
