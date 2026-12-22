use glam::Vec2;
use serde::{Deserialize, Serialize};

/// Curve model defining how raw physical pressure maps to calibrated pressure.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CurveShape {
    /// Direct 1:1 linear mapping: `f(x) = x`.
    Linear,
    /// Soft response (concave, reaches higher pressure with less physical force).
    Soft,
    /// Firm response (convex, requires more force for thick strokes, fine light control).
    Firm,
    /// Power curve: `f(x) = x^gamma`.
    Gamma(f32),
    /// Cubic Bezier curve defined by control points P1 and P2 with P0=(0,0) and P3=(1,1).
    CubicBezier { p1: Vec2, p2: Vec2 },
}

impl Default for CurveShape {
    fn default() -> Self {
        Self::Linear
    }
}

/// Pressure calibration configuration including deadzones and curve response.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PressureCurve {
    /// Curve shape algorithm.
    pub shape: CurveShape,
    /// Minimum physical pressure below which output is 0.0 (prevents accidental registration).
    pub min_threshold: f32,
    /// Maximum physical pressure above which output saturates to 1.0.
    pub max_threshold: f32,
}

impl Default for PressureCurve {
    fn default() -> Self {
        Self {
            shape: CurveShape::Linear,
            min_threshold: 0.01,
            max_threshold: 0.98,
        }
    }
}

impl PressureCurve {
    /// Creates a linear curve with default deadzones.
    pub fn linear() -> Self {
        Self::default()
    }

    /// Creates a soft curve preset (easy to achieve thick lines).
    pub fn soft() -> Self {
        Self {
            shape: CurveShape::Soft,
            ..Default::default()
        }
    }

    /// Creates a firm curve preset (precise control for thin lines).
    pub fn firm() -> Self {
        Self {
            shape: CurveShape::Firm,
            ..Default::default()
        }
    }

    /// Creates a custom cubic Bezier curve.
    pub fn bezier(p1: Vec2, p2: Vec2) -> Self {
        Self {
            shape: CurveShape::CubicBezier { p1, p2 },
            ..Default::default()
        }
    }

    /// Sets the deadzones (minimum trigger threshold and saturation point).
    pub fn with_thresholds(mut self, min: f32, max: f32) -> Self {
        let min = min.clamp(0.0, 0.9);
        let max = max.clamp(min + 0.01, 1.0);
        self.min_threshold = min;
        self.max_threshold = max;
        self
    }

    /// Applies calibration and curve reshaping to a raw hardware pressure value in `[0.0, 1.0]`.
    pub fn apply(&self, raw: f32) -> f32 {
        if raw <= self.min_threshold {
            return 0.0;
        }
        if raw >= self.max_threshold {
            return 1.0;
        }

        // Remap [min_threshold, max_threshold] -> [0.0, 1.0]
        let range = self.max_threshold - self.min_threshold;
        let x = ((raw - self.min_threshold) / range).clamp(0.0, 1.0);

        match self.shape {
            CurveShape::Linear => x,
            CurveShape::Soft => {
                // gamma = 0.55
                x.powf(0.55)
            }
            CurveShape::Firm => {
                // gamma = 1.8
                x.powf(1.8)
            }
            CurveShape::Gamma(gamma) => {
                if gamma <= 0.0 {
                    1.0
                } else {
                    x.powf(gamma)
                }
            }
            CurveShape::CubicBezier { p1, p2 } => evaluate_bezier_y(x, p1, p2),
        }
    }
}

/// Evaluates y for a given x on a cubic Bezier curve P0=(0,0), P1, P2, P3=(1,1).
fn evaluate_bezier_y(x: f32, p1: Vec2, p2: Vec2) -> f32 {
    let t = solve_bezier_t_for_x(x, p1.x, p2.x);
    // Cubic bezier y(t) = 3(1-t)^2 * t * p1.y + 3(1-t) * t^2 * p2.y + t^3
    let one_minus_t = 1.0 - t;
    3.0 * one_minus_t * one_minus_t * t * p1.y
        + 3.0 * one_minus_t * t * t * p2.y
        + t * t * t
}

/// Solves for t where B_x(t) == target_x using Newton-Raphson with bisection fallback.
fn solve_bezier_t_for_x(target_x: f32, p1_x: f32, p2_x: f32) -> f32 {
    if target_x <= 0.0 {
        return 0.0;
    }
    if target_x >= 1.0 {
        return 1.0;
    }

    // Initial guess
    let mut t = target_x;

    // Newton-Raphson iterations
    for _ in 0..8 {
        let one_minus_t = 1.0 - t;
        let current_x = 3.0 * one_minus_t * one_minus_t * t * p1_x
            + 3.0 * one_minus_t * t * t * p2_x
            + t * t * t;

        let err = current_x - target_x;
        if err.abs() < 1e-5 {
            return t.clamp(0.0, 1.0);
        }

        // Derivative: dx/dt = 3*(1-t)^2 * p1_x + 6*(1-t)*t*(p2_x - p1_x) + 3*t^2*(1 - p2_x)
        let dxdt = 3.0 * one_minus_t * one_minus_t * p1_x
            + 6.0 * one_minus_t * t * (p2_x - p1_x)
            + 3.0 * t * t * (1.0 - p2_x);

        if dxdt.abs() < 1e-6 {
            break;
        }

        t -= err / dxdt;
        t = t.clamp(0.0, 1.0);
    }

    // Binary search fallback if Newton-Raphson didn't fully converge
    let mut low = 0.0;
    let mut high = 1.0;
    t = target_x;

    for _ in 0..12 {
        let one_minus_t = 1.0 - t;
        let current_x = 3.0 * one_minus_t * one_minus_t * t * p1_x
            + 3.0 * one_minus_t * t * t * p2_x
            + t * t * t;

        if (current_x - target_x).abs() < 1e-4 {
            return t;
        }

        if current_x < target_x {
            low = t;
        } else {
            high = t;
        }
        t = (low + high) * 0.5;
    }

    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_curve() {
        let curve = PressureCurve::linear().with_thresholds(0.0, 1.0);
        assert_eq!(curve.apply(0.0), 0.0);
        assert!((curve.apply(0.5) - 0.5).abs() < 1e-4);
        assert_eq!(curve.apply(1.0), 1.0);
    }

    #[test]
    fn test_deadzones() {
        let curve = PressureCurve::linear().with_thresholds(0.1, 0.9);
        assert_eq!(curve.apply(0.05), 0.0);
        assert_eq!(curve.apply(0.10), 0.0);
        assert_eq!(curve.apply(0.95), 1.0);
        // Middle of [0.1, 0.9] is 0.5 -> should be 0.5
        assert!((curve.apply(0.5) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_soft_curve() {
        let curve = PressureCurve::soft().with_thresholds(0.0, 1.0);
        // At 0.5, soft curve output should be greater than 0.5
        assert!(curve.apply(0.5) > 0.5);
    }

    #[test]
    fn test_firm_curve() {
        let curve = PressureCurve::firm().with_thresholds(0.0, 1.0);
        // At 0.5, firm curve output should be less than 0.5
        assert!(curve.apply(0.5) < 0.5);
    }

    #[test]
    fn test_bezier_curve() {
        let p1 = Vec2::new(0.25, 0.1);
        let p2 = Vec2::new(0.25, 1.0);
        let curve = PressureCurve::bezier(p1, p2).with_thresholds(0.0, 1.0);
        assert_eq!(curve.apply(0.0), 0.0);
        assert_eq!(curve.apply(1.0), 1.0);
        let mid = curve.apply(0.5);
        assert!(mid >= 0.0 && mid <= 1.0);
    }
}
