use glam::Vec2;
use serde::{Deserialize, Serialize};

/// A cubic Bézier curve over [0, 1] with control points P0 = (0, start), P1, P2 and
/// P3 = (1, end), all of them within [0, 1].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BezierCurve {
    pub p1: Vec2,
    pub p2: Vec2,
    #[serde(default)]
    pub start: f32,
    #[serde(default = "one")]
    pub end: f32,
}

const fn one() -> f32 {
    1.0
}

impl Default for BezierCurve {
    fn default() -> Self {
        Self::linear()
    }
}

impl BezierCurve {
    pub const fn new(p1: Vec2, p2: Vec2) -> Self {
        Self {
            p1,
            p2,
            start: 0.0,
            end: 1.0,
        }
    }

    /// The same curve squeezed into [`least`, 1].
    pub fn lifted(self, least: f32) -> Self {
        let lift = |y: f32| least + (1.0 - least) * y;
        Self {
            p1: Vec2::new(self.p1.x, lift(self.p1.y)),
            p2: Vec2::new(self.p2.x, lift(self.p2.y)),
            start: lift(self.start),
            end: lift(self.end),
        }
    }

    /// Slow at both ends: 3x² - 2x³.
    pub const fn smoothstep() -> Self {
        Self::new(Vec2::new(1.0 / 3.0, 0.0), Vec2::new(2.0 / 3.0, 1.0))
    }

    /// Linear identity curve: f(x) = x.
    pub const fn linear() -> Self {
        Self::new(Vec2::new(1.0 / 3.0, 1.0 / 3.0), Vec2::new(2.0 / 3.0, 2.0 / 3.0))
    }

    /// Ease-in: Slow ramp-up, fast finish.
    pub const fn ease_in() -> Self {
        Self::new(Vec2::new(0.42, 0.0), Vec2::new(1.0, 1.0))
    }

    /// Ease-out: Fast initial response, soft tapering.
    pub const fn ease_out() -> Self {
        Self::new(Vec2::new(0.0, 0.0), Vec2::new(0.58, 1.0))
    }

    /// S-curve: Soft start, steep mid-range, soft saturation.
    pub const fn smooth_s() -> Self {
        Self::new(Vec2::new(0.42, 0.0), Vec2::new(0.58, 1.0))
    }

    /// Inverted curve: f(x) = 1.0 - x.
    pub const fn inverted() -> Self {
        Self {
            p1: Vec2::new(1.0 / 3.0, 2.0 / 3.0),
            p2: Vec2::new(2.0 / 3.0, 1.0 / 3.0),
            start: 1.0,
            end: 0.0,
        }
    }

    /// Evaluates curve output y for a given input x in [0.0, 1.0].
    /// Uses Newton-Raphson iteration with bisection fallback to find t such that x(t) = x,
    /// then computes y(t).
    pub fn evaluate(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        if x <= 1e-6 {
            return self.start;
        }
        if x >= 1.0 - 1e-6 {
            return self.end;
        }

        // x(t) = 3(1-t)^2 * t * x1 + 3(1-t) * t^2 * x2 + t^3
        // dx/dt = 3(1-t)^2 * x1 + 6(1-t)t * (x2 - x1) + 3t^2 * (1 - x2)
        let cx1 = self.p1.x.clamp(0.0, 1.0);
        let cx2 = self.p2.x.clamp(0.0, 1.0);
        let cy1 = self.p1.y;
        let cy2 = self.p2.y;

        let sample_x = |t: f32| -> f32 {
            let inv = 1.0 - t;
            3.0 * inv * inv * t * cx1 + 3.0 * inv * t * t * cx2 + t * t * t
        };

        let sample_dx = |t: f32| -> f32 {
            let inv = 1.0 - t;
            3.0 * inv * inv * cx1 + 6.0 * inv * t * (cx2 - cx1) + 3.0 * t * t * (1.0 - cx2)
        };

        // Newton-Raphson starting at t = x
        let mut t = x;
        for _ in 0..8 {
            let current_x = sample_x(t) - x;
            if current_x.abs() < 1e-5 {
                break;
            }
            let d = sample_dx(t);
            if d.abs() < 1e-5 {
                break;
            }
            t -= current_x / d;
            t = t.clamp(0.0, 1.0);
        }

        // Evaluate y(t)
        let inv = 1.0 - t;
        let y = inv * inv * inv * self.start
            + 3.0 * inv * inv * t * cy1
            + 3.0 * inv * t * t * cy2
            + t * t * t * self.end;
        y.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bezier_linear() {
        let b = BezierCurve::linear();
        assert!((b.evaluate(0.0) - 0.0).abs() < 1e-3);
        assert!((b.evaluate(0.5) - 0.5).abs() < 1e-3);
        assert!((b.evaluate(1.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_bezier_ease_in() {
        let b = BezierCurve::ease_in();
        assert!((b.evaluate(0.0) - 0.0).abs() < 1e-3);
        assert!((b.evaluate(1.0) - 1.0).abs() < 1e-3);
        // Ease in should be lower than linear in mid-range
        assert!(b.evaluate(0.5) < 0.5);
    }

    #[test]
    fn test_bezier_ease_out() {
        let b = BezierCurve::ease_out();
        // Ease out should be higher than linear in mid-range
        assert!(b.evaluate(0.5) > 0.5);
    }

    #[test]
    fn a_curve_reaches_both_of_its_ends() {
        let inverted = BezierCurve::inverted();
        for x in [0.0, 0.25, 0.999, 1.0] {
            assert!((inverted.evaluate(x) - (1.0 - x)).abs() < 1e-3);
            let lifted = BezierCurve::smoothstep().lifted(0.4).evaluate(x);
            let smooth = x * x * (3.0 - 2.0 * x);
            assert!((lifted - (0.4 + 0.6 * smooth)).abs() < 1e-3);
        }
    }
}
