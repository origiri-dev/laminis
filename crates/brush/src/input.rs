use std::time::Duration;
use glam::Vec2;

/// A raw input point from mouse or stylus hardware.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeInput {
    /// Screen or canvas coordinate.
    pub pos: Vec2,
    /// Normalized stylus pressure in [0.0, 1.0]. Defaults to 1.0 for non-pressure devices.
    pub pressure: f32,
    /// Tilt vector (x, y) in [-1.0, 1.0].
    pub tilt: Vec2,
    /// Monotonic timestamp of the event.
    pub timestamp: Duration,
}

impl StrokeInput {
    pub fn new(pos: Vec2, pressure: f32, timestamp: Duration) -> Self {
        Self {
            pos,
            pressure: pressure.clamp(0.0, 1.0),
            tilt: Vec2::ZERO,
            timestamp,
        }
    }

    pub fn with_tilt(mut self, tilt: Vec2) -> Self {
        self.tilt = tilt.clamp(Vec2::splat(-1.0), Vec2::splat(1.0));
        self
    }
}
