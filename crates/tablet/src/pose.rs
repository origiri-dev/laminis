use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// High-resolution pose of a stylus at a specific point in time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StylusPose {
    /// Window-space logical coordinate (x, y) with subpixel precision.
    pub position: Vec2,
    /// Normalized pressure in `[0.0, 1.0]`.
    pub pressure: f32,
    /// Tilt vector `(tilt_x, tilt_y)` in radians or normalized range `[-1.0, 1.0]`.
    pub tilt: Option<Vec2>,
    /// Stylus roll/twist angle in radians around the pen's long axis.
    pub roll: Option<f32>,
    /// Perpendicular hover distance from tablet surface in `[0.0, 1.0]`.
    pub distance: Option<f32>,
    /// High-precision timestamp.
    pub timestamp: Duration,
}

impl StylusPose {
    /// Creates a new `StylusPose` with minimal required fields.
    pub fn new(position: Vec2, pressure: f32, timestamp: Duration) -> Self {
        Self {
            position,
            pressure: pressure.clamp(0.0, 1.0),
            tilt: None,
            roll: None,
            distance: None,
            timestamp,
        }
    }

    /// Sets the tilt vector.
    pub fn with_tilt(mut self, tilt: Vec2) -> Self {
        self.tilt = Some(tilt);
        self
    }

    /// Sets the roll / barrel rotation angle.
    pub fn with_roll(mut self, roll: f32) -> Self {
        self.roll = Some(roll);
        self
    }

    /// Sets the hover distance.
    pub fn with_distance(mut self, distance: f32) -> Self {
        self.distance = Some(distance.clamp(0.0, 1.0));
        self
    }

    /// Linearly interpolates between two stylus poses.
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let pos = self.position.lerp(other.position, t);
        let pressure = self.pressure + (other.pressure - self.pressure) * t;

        let tilt = match (self.tilt, other.tilt) {
            (Some(a), Some(b)) => Some(a.lerp(b, t)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let roll = match (self.roll, other.roll) {
            (Some(a), Some(b)) => Some(a + (b - a) * t),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let distance = match (self.distance, other.distance) {
            (Some(a), Some(b)) => Some(a + (b - a) * t),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let dt = if other.timestamp >= self.timestamp {
            other.timestamp - self.timestamp
        } else {
            Duration::ZERO
        };
        let timestamp = self.timestamp + dt.mul_f32(t);

        Self {
            position: pos,
            pressure: pressure.clamp(0.0, 1.0),
            tilt,
            roll,
            distance,
            timestamp,
        }
    }

    /// Offsets the pose position (e.g. subtracting canvas pane origin) and scales.
    pub fn offset_and_scale(&self, origin: Vec2, scale: f32) -> Self {
        let mut copy = *self;
        copy.position = (copy.position - origin) * scale;
        copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pose_lerp() {
        let p0 = StylusPose::new(Vec2::new(0.0, 0.0), 0.2, Duration::from_millis(0))
            .with_tilt(Vec2::new(-0.5, 0.0))
            .with_distance(0.1);

        let p1 = StylusPose::new(Vec2::new(10.0, 20.0), 0.8, Duration::from_millis(100))
            .with_tilt(Vec2::new(0.5, 1.0))
            .with_distance(0.5);

        let mid = p0.lerp(&p1, 0.5);
        assert_eq!(mid.position, Vec2::new(5.0, 10.0));
        assert!((mid.pressure - 0.5).abs() < 1e-4);
        assert_eq!(mid.timestamp, Duration::from_millis(50));
        assert_eq!(mid.tilt.unwrap(), Vec2::new(0.0, 0.5));
        assert!((mid.distance.unwrap() - 0.3).abs() < 1e-4);
    }

    #[test]
    fn test_pose_offset_and_scale() {
        let p = StylusPose::new(Vec2::new(100.0, 200.0), 0.5, Duration::from_millis(10));
        let transformed = p.offset_and_scale(Vec2::new(50.0, 100.0), 2.0);
        assert_eq!(transformed.position, Vec2::new(100.0, 200.0));
    }
}

