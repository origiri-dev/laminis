use glam::Vec2;
use crate::input::StrokeInput;

/// A sampled stroke point with interpolated position, pressure, and tangent angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledDabPoint {
    pub pos: Vec2,
    pub pressure: f32,
    pub tilt: Vec2,
    pub angle: f32,
}

/// Evaluates a 2D Catmull-Rom cubic spline at parameter `t` in `[0.0, 1.0]`.
pub fn catmull_rom_2d(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let t2 = t * t;
    let t3 = t2 * t;

    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Distance-based spline interpolator that spaces dabs uniformly along the curve.
#[derive(Clone, Debug)]
pub struct SplineInterpolator {
    history: Vec<StrokeInput>,
    /// Accumulated distance left over from previous segment.
    distance_residual: f32,
}

impl Default for SplineInterpolator {
    fn default() -> Self {
        Self::new()
    }
}

/// A finely interpolated sub-step along the stroke spline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplineSubStep {
    pub start: StrokeInput,
    pub end: StrokeInput,
}

impl SplineInterpolator {
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(4),
            distance_residual: 0.0,
        }
    }

    /// Resets state for a new stroke.
    pub fn reset(&mut self) {
        self.history.clear();
        self.distance_residual = 0.0;
    }

    /// Pushes a new input point and generates fine sub-steps along the spline segment.
    pub fn push_substeps(&mut self, input: StrokeInput) -> Vec<SplineSubStep> {
        self.history.push(input);
        if self.history.len() < 2 {
            return Vec::new();
        }

        let (p0, p1, p2, p3) = match self.history.len() {
            2 => {
                let h0 = self.history[0];
                let h1 = self.history[1];
                (h0, h0, h1, h1)
            }
            3 => {
                let h0 = self.history[0];
                let h1 = self.history[1];
                let h2 = self.history[2];
                (h0, h1, h2, h2)
            }
            _ => {
                let len = self.history.len();
                (
                    self.history[len - 4],
                    self.history[len - 3],
                    self.history[len - 2],
                    self.history[len - 1],
                )
            }
        };

        let chord_length = (p2.pos - p1.pos).length();
        let dt = if p2.timestamp >= p1.timestamp {
            p2.timestamp - p1.timestamp
        } else {
            std::time::Duration::ZERO
        };

        if chord_length < 1e-4 {
            // Stationary hold or negligible movement: emit 1 step with time delta for airbrush
            return vec![SplineSubStep {
                start: p1,
                end: p2,
            }];
        }

        let num_substeps = ((chord_length / 2.0).ceil() as usize).clamp(8, 64);
        let mut steps = Vec::with_capacity(num_substeps);

        for s in 1..=num_substeps {
            let t0 = (s - 1) as f32 / num_substeps as f32;
            let t1 = s as f32 / num_substeps as f32;

            let pos0 = catmull_rom_2d(p0.pos, p1.pos, p2.pos, p3.pos, t0);
            let pos1 = catmull_rom_2d(p0.pos, p1.pos, p2.pos, p3.pos, t1);

            let press0 = p1.pressure + (p2.pressure - p1.pressure) * t0;
            let press1 = p1.pressure + (p2.pressure - p1.pressure) * t1;

            let tilt0 = p1.tilt.lerp(p2.tilt, t0);
            let tilt1 = p1.tilt.lerp(p2.tilt, t1);

            let time0 = p1.timestamp + dt.mul_f32(t0);
            let time1 = p1.timestamp + dt.mul_f32(t1);

            steps.push(SplineSubStep {
                start: StrokeInput {
                    pos: pos0,
                    pressure: press0,
                    tilt: tilt0,
                    timestamp: time0,
                },
                end: StrokeInput {
                    pos: pos1,
                    pressure: press1,
                    tilt: tilt1,
                    timestamp: time1,
                },
            });
        }

        steps
    }

    /// Adds an input point and generates evenly-spaced dab points along the spline.
    pub fn push(&mut self, input: StrokeInput, spacing: f32) -> Vec<SampledDabPoint> {
        let spacing = spacing.max(1.0);
        let mut dabs = Vec::new();

        self.history.push(input);

        if self.history.len() == 1 {
            // First dab at the start of the stroke
            dabs.push(SampledDabPoint {
                pos: input.pos,
                pressure: input.pressure,
                tilt: input.tilt,
                angle: 0.0,
            });
            self.distance_residual = 0.0;
            return dabs;
        }

        // We need 4 points for a full Catmull-Rom segment [p1, p2].
        // For early points, duplicate ends.
        let (p0, p1, p2, p3) = match self.history.len() {
            2 => {
                let h0 = self.history[0];
                let h1 = self.history[1];
                (h0, h0, h1, h1)
            }
            3 => {
                let h0 = self.history[0];
                let h1 = self.history[1];
                let h2 = self.history[2];
                (h0, h1, h2, h2)
            }
            _ => {
                let len = self.history.len();
                (
                    self.history[len - 4],
                    self.history[len - 3],
                    self.history[len - 2],
                    self.history[len - 1],
                )
            }
        };

        // Approximate arc length and sample points along segment (p1 -> p2)
        let chord_length = (p2.pos - p1.pos).length();
        if chord_length < 1e-4 {
            return dabs;
        }

        // Subdivide segment into small sub-steps to accurately measure distance
        let num_substeps = ((chord_length / 2.0).ceil() as usize).clamp(8, 64);
        let mut prev_pos = p1.pos;
        for s in 1..=num_substeps {
            let t = s as f32 / num_substeps as f32;
            let current_pos = catmull_rom_2d(p0.pos, p1.pos, p2.pos, p3.pos, t);
            let sub_step_dist = (current_pos - prev_pos).length();

            while self.distance_residual + sub_step_dist >= spacing {
                let overshoot = spacing - self.distance_residual;
                let sub_t = if sub_step_dist > 1e-6 {
                    (overshoot / sub_step_dist).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dab_pos = prev_pos.lerp(current_pos, sub_t);
                let seg_t = (t - (1.0 / num_substeps as f32)) + (sub_t / num_substeps as f32);
                let clamped_seg_t = seg_t.clamp(0.0, 1.0);
                let dab_pressure = p1.pressure * (1.0 - clamped_seg_t) + p2.pressure * clamped_seg_t;
                let dab_tilt = p1.tilt.lerp(p2.tilt, clamped_seg_t);

                let delta = current_pos - prev_pos;
                let angle = delta.y.atan2(delta.x);

                dabs.push(SampledDabPoint {
                    pos: dab_pos,
                    pressure: dab_pressure,
                    tilt: dab_tilt,
                    angle,
                });

                self.distance_residual = 0.0;
                prev_pos = dab_pos;
                // recompute sub_step_dist from dab_pos to current_pos
                let remaining = (current_pos - dab_pos).length();
                if remaining < 1e-4 {
                    break;
                }
            }

            self.distance_residual += (current_pos - prev_pos).length();
            prev_pos = current_pos;
        }

        dabs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_spacing_uniformity() {
        let mut interp = SplineInterpolator::new();
        let spacing = 10.0;

        let in1 = StrokeInput::new(Vec2::new(0.0, 0.0), 1.0, Duration::ZERO);
        let in2 = StrokeInput::new(Vec2::new(50.0, 0.0), 1.0, Duration::from_millis(16));

        let dabs1 = interp.push(in1, spacing);
        assert_eq!(dabs1.len(), 1); // initial dab at 0.0

        let dabs2 = interp.push(in2, spacing);
        // From 0 to 50 with spacing 10 should yield 5 additional dabs (10, 20, 30, 40, 50)
        assert_eq!(dabs2.len(), 5);
        for (i, dab) in dabs2.iter().enumerate() {
            let expected_x = (i + 1) as f32 * 10.0;
            assert!((dab.pos.x - expected_x).abs() < 1.0);
            assert!(dab.pos.y.abs() < 1.0);
        }
    }
}
