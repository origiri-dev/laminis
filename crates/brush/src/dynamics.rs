
use serde::{Deserialize, Serialize};

/// A point along a dynamic curve from input [0.0, 1.0] to output [0.0, 1.0].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub input: f32,
    pub output: f32,
}

/// A monotonic spline curve for response evaluation (e.g. pressure curves).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicsCurve {
    points: Vec<CurvePoint>,
}

impl Default for DynamicsCurve {
    fn default() -> Self {
        Self::linear()
    }
}

impl DynamicsCurve {
    /// Linear identity response: output = input.
    pub fn linear() -> Self {
        Self {
            points: vec![
                CurvePoint { input: 0.0, output: 0.0 },
                CurvePoint { input: 1.0, output: 1.0 },
            ],
        }
    }

    /// Custom control points. Must have at least 2 points and start with 0.0 and end with 1.0.
    pub fn from_points(mut points: Vec<CurvePoint>) -> Self {
        if points.len() < 2 {
            return Self::linear();
        }
        points.sort_by(|a, b| a.input.partial_cmp(&b.input).unwrap());
        Self { points }
    }

    /// Evaluates the curve at normalized parameter `t` in `[0.0, 1.0]`.
    pub fn evaluate(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        if self.points.is_empty() {
            return t;
        }
        if t <= self.points[0].input {
            return self.points[0].output;
        }
        if t >= self.points.last().unwrap().input {
            return self.points.last().unwrap().output;
        }

        // Find segment
        for i in 0..self.points.len() - 1 {
            let p0 = self.points[i];
            let p1 = self.points[i + 1];
            if t >= p0.input && t <= p1.input {
                let span = p1.input - p0.input;
                if span.abs() < 1e-6 {
                    return p0.output;
                }
                let ratio = (t - p0.input) / span;
                // Smooth Hermite interpolation between control points
                let s = ratio * ratio * (3.0 - 2.0 * ratio);
                return p0.output + (p1.output - p0.output) * s;
            }
        }
        t
    }
}

/// Dynamic properties configured for a brush.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrushDynamics {
    /// Whether pen pressure scales the dab size.
    pub pressure_size: bool,
    /// Minimum size scale at pressure = 0.0.
    pub min_size_ratio: f32,
    /// Custom curve for pressure-to-size.
    pub size_curve: DynamicsCurve,

    /// Whether pen pressure scales opacity.
    pub pressure_opacity: bool,
    /// Minimum opacity at pressure = 0.0.
    pub min_opacity_ratio: f32,
    /// Custom curve for pressure-to-opacity.
    pub opacity_curve: DynamicsCurve,
}

impl Default for BrushDynamics {
    fn default() -> Self {
        Self {
            pressure_size: true,
            min_size_ratio: 0.1,
            size_curve: DynamicsCurve::linear(),

            pressure_opacity: false,
            min_opacity_ratio: 0.0,
            opacity_curve: DynamicsCurve::linear(),
        }
    }
}

impl BrushDynamics {
    /// Evaluates effective radius given base radius and pressure in [0.0, 1.0].
    pub fn compute_radius(&self, base_radius: f32, pressure: f32) -> f32 {
        if !self.pressure_size {
            return base_radius;
        }
        let factor = self.size_curve.evaluate(pressure);
        let scale = self.min_size_ratio + (1.0 - self.min_size_ratio) * factor;
        base_radius * scale
    }

    /// Evaluates effective opacity given base opacity and pressure in [0.0, 1.0].
    pub fn compute_opacity(&self, base_opacity: f32, pressure: f32) -> f32 {
        if !self.pressure_opacity {
            return base_opacity;
        }
        let factor = self.opacity_curve.evaluate(pressure);
        let scale = self.min_opacity_ratio + (1.0 - self.min_opacity_ratio) * factor;
        base_opacity * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_curve() {
        let curve = DynamicsCurve::linear();
        assert!((curve.evaluate(0.0) - 0.0).abs() < 1e-5);
        assert!((curve.evaluate(0.5) - 0.5).abs() < 1e-5);
        assert!((curve.evaluate(1.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_dynamics_radius() {
        let dynamics = BrushDynamics {
            pressure_size: true,
            min_size_ratio: 0.2,
            size_curve: DynamicsCurve::linear(),
            ..Default::default()
        };
        let r0 = dynamics.compute_radius(10.0, 0.0);
        let r1 = dynamics.compute_radius(10.0, 1.0);
        assert!((r0 - 2.0).abs() < 1e-4);
        assert!((r1 - 10.0).abs() < 1e-4);
    }
}
