use glam::Vec2;

const MIN_SPACING: f32 = 0.25;

/// Distance-based and timing-based dab spacing properties for a stroke point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpacingInfo {
    pub is_distance_enabled: bool,
    pub is_isotropic: bool,
    /// Spacing dimensions (a, b) in pixels. For isotropic spacing, a == b.
    pub spacing: Vec2,
    /// Tip rotation angle in radians for anisotropic spacing.
    pub rotation: f32,
    /// Time-based airbrush interval in seconds (if airbrush mode active).
    pub timed_interval_sec: Option<f32>,
}

impl SpacingInfo {
    /// Creates uniform isotropic spacing with circle radius * spacing_ratio.
    pub fn isotropic(spacing_px: f32) -> Self {
        let s = spacing_px.max(MIN_SPACING);
        Self {
            is_distance_enabled: true,
            is_isotropic: true,
            spacing: Vec2::splat(s),
            rotation: 0.0,
            timed_interval_sec: None,
        }
    }

    /// Creates anisotropic spacing taking brush aspect ratio and angle into account.
    pub fn anisotropic(spacing_x: f32, spacing_y: f32, rotation: f32) -> Self {
        let sx = spacing_x.max(MIN_SPACING);
        let sy = spacing_y.max(MIN_SPACING);
        let is_isotropic = (sx - sy).abs() < 1e-4;
        Self {
            is_distance_enabled: true,
            is_isotropic,
            spacing: Vec2::new(sx, sy),
            rotation,
            timed_interval_sec: None,
        }
    }

    /// Sets the airbrush time-based drop rate in dabs per second.
    pub fn with_airbrush_rate(mut self, dabs_per_sec: f32) -> Self {
        if dabs_per_sec > 1e-3 {
            self.timed_interval_sec = Some(1.0 / dabs_per_sec);
        }
        self
    }
}

/// Accumulator tracking distance and time between consecutive dabs along a stroke.
#[derive(Clone, Debug, Default)]
pub struct SpacingAccumulator {
    accum_dist: Vec2,
    accum_time: f32,
}

impl SpacingAccumulator {
    pub fn reset(&mut self) {
        self.accum_dist = Vec2::ZERO;
        self.accum_time = 0.0;
    }

    /// Computes the next interpolation factor `t` in `[0.0, 1.0]` along the segment
    /// from `start` to `end` over elapsed time `dt_sec`.
    /// Returns `Some(t)` if a dab should be rendered, or `None` if accumulating.
    pub fn next_point_factor(
        &mut self,
        start: Vec2,
        end: Vec2,
        dt_sec: f32,
        info: &SpacingInfo,
    ) -> Option<f32> {
        let dist_factor = if info.is_distance_enabled {
            if info.is_isotropic {
                self.next_point_isotropic(start, end, info.spacing.x)
            } else {
                self.next_point_anisotropic(start, end, info.spacing, info.rotation)
            }
        } else {
            None
        };

        let time_factor = if let Some(interval) = info.timed_interval_sec {
            self.next_point_timed(dt_sec, interval)
        } else {
            None
        };

        match (dist_factor, time_factor) {
            (Some(d), Some(t)) => Some(d.min(t)),
            (Some(d), None) => Some(d),
            (None, Some(t)) => Some(t),
            (None, None) => None,
        }
    }

    fn next_point_isotropic(&mut self, start: Vec2, end: Vec2, spacing: f32) -> Option<f32> {
        let delta = end - start;
        let drag_len = delta.length();
        if drag_len < 1e-5 {
            return None;
        }

        let next_point_dist = spacing - self.accum_dist.x;
        if next_point_dist <= 0.0 {
            self.accum_dist = Vec2::ZERO;
            Some(0.0)
        } else if next_point_dist <= drag_len {
            let t = (next_point_dist / drag_len).clamp(0.0, 1.0);
            self.accum_dist = Vec2::ZERO;
            Some(t)
        } else {
            self.accum_dist.x += drag_len;
            None
        }
    }

    fn next_point_anisotropic(
        &mut self,
        start: Vec2,
        end: Vec2,
        spacing: Vec2,
        rotation: f32,
    ) -> Option<f32> {
        let diff = end - start;
        if diff.length_squared() < 1e-8 {
            return None;
        }

        let a_rev = 1.0 / spacing.x.max(MIN_SPACING);
        let b_rev = 1.0 / spacing.y.max(MIN_SPACING);

        let x = self.accum_dist.x;
        let y = self.accum_dist.y;

        let gamma = (x * a_rev) * (x * a_rev) + (y * b_rev) * (y * b_rev) - 1.0;
        if gamma >= 0.0 {
            self.accum_dist = Vec2::ZERO;
            return Some(0.0);
        }

        // Rotate movement delta into the brush ellipse local coordinate system
        let (sin_r, cos_r) = rotation.sin_cos();
        let rot_diff = Vec2::new(
            diff.x * cos_r + diff.y * sin_r,
            -diff.x * sin_r + diff.y * cos_r,
        );

        let dx = rot_diff.x.abs();
        let dy = rot_diff.y.abs();

        // Solve ellipse intersection: alpha * t^2 + 2*beta * t + gamma = 0
        let alpha = (dx * a_rev) * (dx * a_rev) + (dy * b_rev) * (dy * b_rev);
        let beta = x * dx * a_rev * a_rev + y * dy * b_rev * b_rev;
        let discr = beta * beta - alpha * gamma;

        if discr >= 0.0 && alpha > 1e-6 {
            let k = (-beta + discr.sqrt()) / alpha;
            if (0.0..=1.0).contains(&k) {
                self.accum_dist = Vec2::ZERO;
                return Some(k);
            }
        }

        self.accum_dist += Vec2::new(dx, dy);
        None
    }

    fn next_point_timed(&mut self, dt_sec: f32, interval_sec: f32) -> Option<f32> {
        if dt_sec <= 0.0 || interval_sec <= 0.0 {
            return None;
        }
        let next_interval = interval_sec - self.accum_time;
        if next_interval <= 0.0 {
            self.accum_time = 0.0;
            Some(0.0)
        } else if next_interval <= dt_sec {
            let t = (next_interval / dt_sec).clamp(0.0, 1.0);
            self.accum_time = 0.0;
            Some(t)
        } else {
            self.accum_time += dt_sec;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_isotropic_spacing() {
        let mut accum = SpacingAccumulator::default();
        let info = SpacingInfo::isotropic(10.0);

        // Step of 6px: should not drop a dab yet
        let t1 = accum.next_point_factor(Vec2::ZERO, Vec2::new(6.0, 0.0), 0.016, &info);
        assert_eq!(t1, None);

        // Next step of 6px (total 12px > 10px): should drop dab at t = (10 - 6) / 6 = 4/6 = 0.666
        let t2 = accum.next_point_factor(Vec2::new(6.0, 0.0), Vec2::new(12.0, 0.0), 0.016, &info);
        assert!(t2.is_some());
        let factor = t2.unwrap();
        assert!((factor - 4.0 / 6.0).abs() < 1e-3);
    }

    #[test]
    fn test_anisotropic_spacing_aspect() {
        let mut accum = SpacingAccumulator::default();
        // Flat chisel: 20px wide (x), 5px tall (y)
        let info = SpacingInfo::anisotropic(20.0, 5.0, 0.0);

        // Movement in Y should trigger much faster (5px spacing) than movement in X (20px spacing)
        let t_y = accum.next_point_factor(Vec2::ZERO, Vec2::new(0.0, 6.0), 0.016, &info);
        assert!(t_y.is_some());
    }
}
