use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// The physical or procedural sensor modulating dynamic brush options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SensorKind {
    /// Stylus contact force [0.0, 1.0].
    Pressure,
    /// Stroke travel speed [0.0, 1.0], normalized to reference max speed.
    Speed,
    /// Tangent angle of stroke trajectory [0.0, 2*PI), normalized to [0.0, 1.0].
    DrawingAngle,
    /// Tilt angle from tablet surface [0.0, PI/2], normalized to [0.0, 1.0].
    TiltElevation,
    /// Azimuth angle of stylus tilt [0.0, 2*PI), normalized to [0.0, 1.0].
    TiltDirection,
    /// Cumulative stroke distance [0.0, 1.0], wrapping or fading at set length.
    Distance,
    /// Elapsed stroke time in seconds.
    Time,
    /// Pseudo-random jitter [0.0, 1.0] generated per dab.
    Random,
}

/// Instantaneous snapshot of all sensor values at a specific stroke dab point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorSnapshot {
    pub pressure: f32,
    pub speed: f32,
    pub drawing_angle: f32,
    pub tilt_elevation: f32,
    pub tilt_direction: f32,
    pub distance: f32,
    pub time: f32,
    pub random: f32,
}

impl Default for SensorSnapshot {
    fn default() -> Self {
        Self {
            pressure: 1.0,
            speed: 0.0,
            drawing_angle: 0.0,
            tilt_elevation: 1.0,
            tilt_direction: 0.0,
            distance: 0.0,
            time: 0.0,
            random: 0.5,
        }
    }
}

impl SensorSnapshot {
    /// How upright a pen is that leans by `tilt` (radians to the right and towards the user):
    /// 1 stands, 0 lies.
    pub fn uprightness(tilt: Vec2) -> f32 {
        1.0 - (tilt.length() / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0)
    }

    /// Returns the normalized [0.0, 1.0] value of the requested sensor.
    pub fn get(&self, kind: SensorKind) -> f32 {
        match kind {
            SensorKind::Pressure => self.pressure.clamp(0.0, 1.0),
            SensorKind::Speed => self.speed.clamp(0.0, 1.0),
            SensorKind::DrawingAngle => self.drawing_angle.clamp(0.0, 1.0),
            SensorKind::TiltElevation => self.tilt_elevation.clamp(0.0, 1.0),
            SensorKind::TiltDirection => self.tilt_direction.clamp(0.0, 1.0),
            SensorKind::Distance => self.distance.clamp(0.0, 1.0),
            SensorKind::Time => self.time.max(0.0),
            SensorKind::Random => self.random.clamp(0.0, 1.0),
        }
    }
}

/// Stateful tracker that computes speed, direction, distance, and random noise along a stroke.
#[derive(Clone, Debug)]
pub struct SensorTracker {
    last_pos: Option<Vec2>,
    last_time: Option<Duration>,
    smoothed_speed: f32,
    cumulative_distance: f32,
    distance_period: f32,
    rng_state: u64,
}

impl Default for SensorTracker {
    fn default() -> Self {
        Self::new(500.0)
    }
}

impl SensorTracker {
    pub fn new(distance_period: f32) -> Self {
        Self {
            last_pos: None,
            last_time: None,
            smoothed_speed: 0.0,
            cumulative_distance: 0.0,
            distance_period: distance_period.max(10.0),
            rng_state: 0x853c49e6748fea9b,
        }
    }

    /// Resets the tracker for a new stroke starting at `pos` and `time`.
    pub fn reset(&mut self, pos: Vec2, time: Duration) {
        self.last_pos = Some(pos);
        self.last_time = Some(time);
        self.smoothed_speed = 0.0;
        self.cumulative_distance = 0.0;
    }

    /// Generates the next pseudo-random uniform float in [0.0, 1.0] (xorshift64star).
    pub fn next_random(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let val = x.wrapping_mul(0x2545f4914f6cdd1d);
        (val >> 40) as f32 / 16777216.0
    }

    /// Updates state from a new stroke sample and returns the evaluated `SensorSnapshot`.
    pub fn sample(
        &mut self,
        pos: Vec2,
        time: Duration,
        pressure: f32,
        tilt: Vec2,
    ) -> SensorSnapshot {
        let mut delta_dist = 0.0;
        let mut drawing_angle = 0.0;

        if let Some(prev_pos) = self.last_pos {
            let delta = pos - prev_pos;
            delta_dist = delta.length();
            if delta_dist > 1e-4 {
                // Drawing angle in [0, 2*PI)
                let angle = delta.y.atan2(delta.x);
                let normalized_angle = (angle + std::f32::consts::PI) / (2.0 * std::f32::consts::PI);
                drawing_angle = normalized_angle.clamp(0.0, 1.0);
            }
        }

        self.cumulative_distance += delta_dist;
        let distance_norm = (self.cumulative_distance % self.distance_period) / self.distance_period;

        // Calculate speed (pixels per second)
        if let Some(prev_time) = self.last_time {
            let dt = (time.as_secs_f32() - prev_time.as_secs_f32()).max(1e-4);
            let instant_speed = (delta_dist / dt) / 2500.0; // 2500 px/s reference max speed
            self.smoothed_speed = self.smoothed_speed * 0.7 + instant_speed.min(1.0) * 0.3;
        }

        self.last_pos = Some(pos);
        self.last_time = Some(time);

        // Tilt decomposition: tilt.x and tilt.y in radians [-PI/2, PI/2]
        let tilt_elevation = SensorSnapshot::uprightness(tilt);
        let tilt_azimuth = tilt.y.atan2(tilt.x);
        let tilt_direction = (tilt_azimuth + std::f32::consts::PI) / (2.0 * std::f32::consts::PI);

        SensorSnapshot {
            pressure: pressure.clamp(0.0, 1.0),
            speed: self.smoothed_speed.clamp(0.0, 1.0),
            drawing_angle,
            tilt_elevation,
            tilt_direction,
            distance: distance_norm.clamp(0.0, 1.0),
            time: time.as_secs_f32(),
            random: self.next_random(),
        }
    }
}
