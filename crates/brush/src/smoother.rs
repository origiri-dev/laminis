use glam::Vec2;
use serde::{Deserialize, Serialize};
use crate::input::StrokeInput;

/// Smoothing algorithm used for pen/mouse input.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SmoothingMode {
    /// Direct pass-through without smoothing.
    None,
    /// Exponential weighted moving average.
    Weighted { factor: f32 },
    /// Krita-style stabilizer with delay circle and physical spring follow.
    Stabilizer { delay_radius: f32, smoothness: f32 },
}

impl Default for SmoothingMode {
    fn default() -> Self {
        SmoothingMode::Weighted { factor: 0.3 }
    }
}

/// State machine for smoothing a stream of raw stroke inputs.
#[derive(Clone, Debug)]
pub struct StrokeSmoother {
    mode: SmoothingMode,
    current_pos: Option<Vec2>,
    current_pressure: f32,
    current_tilt: Vec2,
}

impl StrokeSmoother {
    pub fn new(mode: SmoothingMode) -> Self {
        Self {
            mode,
            current_pos: None,
            current_pressure: 1.0,
            current_tilt: Vec2::ZERO,
        }
    }

    /// Resets the smoother for a new stroke.
    pub fn reset(&mut self) {
        self.current_pos = None;
        self.current_pressure = 1.0;
        self.current_tilt = Vec2::ZERO;
    }

    /// Feeds a new raw input and returns the smoothed output point.
    pub fn push(&mut self, input: StrokeInput) -> StrokeInput {
        let Some(prev_pos) = self.current_pos else {
            // First point initializes the state
            self.current_pos = Some(input.pos);
            self.current_pressure = input.pressure;
            self.current_tilt = input.tilt;
            return input;
        };

        match self.mode {
            SmoothingMode::None => {
                self.current_pos = Some(input.pos);
                self.current_pressure = input.pressure;
                self.current_tilt = input.tilt;
                input
            }
            SmoothingMode::Weighted { factor } => {
                let f = factor.clamp(0.01, 1.0);
                let smoothed_pos = prev_pos.lerp(input.pos, f);
                let smoothed_pressure = self.current_pressure * (1.0 - f) + input.pressure * f;
                let smoothed_tilt = self.current_tilt.lerp(input.tilt, f);

                self.current_pos = Some(smoothed_pos);
                self.current_pressure = smoothed_pressure;
                self.current_tilt = smoothed_tilt;

                StrokeInput {
                    pos: smoothed_pos,
                    pressure: smoothed_pressure,
                    tilt: smoothed_tilt,
                    timestamp: input.timestamp,
                }
            }
            SmoothingMode::Stabilizer { delay_radius, smoothness } => {
                let delta = input.pos - prev_pos;
                let dist = delta.length();

                let smoothed_pos = if dist > delay_radius {
                    // Move the anchor to the edge of the delay circle
                    let dir = delta / dist;
                    let target = input.pos - dir * delay_radius;
                    let alpha = (1.0 - smoothness.clamp(0.0, 0.99)).max(0.01);
                    prev_pos.lerp(target, alpha)
                } else {
                    // Inside dead zone, stay put
                    prev_pos
                };

                let p_alpha = 0.3;
                let smoothed_pressure = self.current_pressure * (1.0 - p_alpha) + input.pressure * p_alpha;
                let smoothed_tilt = self.current_tilt.lerp(input.tilt, p_alpha);

                self.current_pos = Some(smoothed_pos);
                self.current_pressure = smoothed_pressure;
                self.current_tilt = smoothed_tilt;

                StrokeInput {
                    pos: smoothed_pos,
                    pressure: smoothed_pressure,
                    tilt: smoothed_tilt,
                    timestamp: input.timestamp,
                }
            }
        }
    }

    /// Flushes any remaining lag towards the target position on pen release.
    pub fn finish(&mut self, final_input: StrokeInput) -> Vec<StrokeInput> {
        let mut results = Vec::new();
        if let Some(current) = self.current_pos {
            let target = final_input.pos;
            let dist = (target - current).length();
            if dist > 1.0 {
                // Interpolate 3-5 steps to smoothly catch up to the release point
                let steps = (dist / 4.0).clamp(2.0, 8.0) as usize;
                for i in 1..=steps {
                    let t = i as f32 / steps as f32;
                    let p = current.lerp(target, t);
                    results.push(StrokeInput {
                        pos: p,
                        pressure: self.current_pressure * (1.0 - t) + final_input.pressure * t,
                        tilt: self.current_tilt.lerp(final_input.tilt, t),
                        timestamp: final_input.timestamp,
                    });
                }
            }
        }
        self.reset();
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_smoother_none() {
        let mut smoother = StrokeSmoother::new(SmoothingMode::None);
        let in1 = StrokeInput::new(Vec2::new(10.0, 20.0), 0.5, Duration::from_millis(10));
        let in2 = StrokeInput::new(Vec2::new(30.0, 40.0), 0.8, Duration::from_millis(20));

        assert_eq!(smoother.push(in1), in1);
        assert_eq!(smoother.push(in2), in2);
    }

    #[test]
    fn test_smoother_stabilizer_delay_circle() {
        let mut smoother = StrokeSmoother::new(SmoothingMode::Stabilizer {
            delay_radius: 10.0,
            smoothness: 0.0, // instant follow once outside circle
        });

        let in1 = StrokeInput::new(Vec2::new(0.0, 0.0), 1.0, Duration::ZERO);
        assert_eq!(smoother.push(in1).pos, Vec2::new(0.0, 0.0));

        // Motion within delay radius (5px < 10px) shouldn't move the smoothed position
        let in2 = StrokeInput::new(Vec2::new(5.0, 0.0), 1.0, Duration::from_millis(10));
        let out2 = smoother.push(in2);
        assert_eq!(out2.pos, Vec2::new(0.0, 0.0));

        // Motion exceeding delay radius (20px > 10px) moves anchor to 10px from cursor (i.e. x=10.0)
        let in3 = StrokeInput::new(Vec2::new(20.0, 0.0), 1.0, Duration::from_millis(20));
        let out3 = smoother.push(in3);
        assert!((out3.pos.x - 10.0).abs() < 1e-4);
    }
}
