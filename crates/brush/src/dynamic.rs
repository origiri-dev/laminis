use serde::{Deserialize, Serialize};
use crate::curve::BezierCurve;
use crate::sensor::{SensorKind, SensorSnapshot};

/// A single sensor channel that modulates a property through a Bézier curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicChannel {
    pub sensor: SensorKind,
    pub curve: BezierCurve,
    pub weight: f32,
}

impl DynamicChannel {
    pub const fn new(sensor: SensorKind, curve: BezierCurve) -> Self {
        Self {
            sensor,
            curve,
            weight: 1.0,
        }
    }

    pub fn evaluate(&self, sensors: &SensorSnapshot) -> f32 {
        let raw = sensors.get(self.sensor);
        self.curve.evaluate(raw) * self.weight
    }
}

/// A dynamic setting that modulates a scalar property (size, opacity, flow)
/// between a minimum ratio and its base value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicSetting {
    pub channels: Vec<DynamicChannel>,
    pub min_ratio: f32,
}

impl Default for DynamicSetting {
    fn default() -> Self {
        Self::single(SensorKind::Pressure, BezierCurve::linear(), 0.0)
    }
}

impl DynamicSetting {
    pub fn single(sensor: SensorKind, curve: BezierCurve, min_ratio: f32) -> Self {
        Self {
            channels: vec![DynamicChannel::new(sensor, curve)],
            min_ratio: min_ratio.clamp(0.0, 1.0),
        }
    }

    pub fn from_channels(channels: Vec<DynamicChannel>, min_ratio: f32) -> Self {
        Self {
            channels,
            min_ratio: min_ratio.clamp(0.0, 1.0),
        }
    }

    /// Evaluates dynamic modulation factor in [min_ratio, 1.0].
    pub fn evaluate_ratio(&self, sensors: &SensorSnapshot) -> f32 {
        if self.channels.is_empty() {
            return 1.0;
        }
        let mut total_weight = 0.0;
        let mut sum = 0.0;
        for ch in &self.channels {
            sum += ch.evaluate(sensors);
            total_weight += ch.weight;
        }
        let normalized = if total_weight > 1e-5 {
            (sum / total_weight).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.min_ratio + (1.0 - self.min_ratio) * normalized
    }

    /// Evaluates scaled value for `base_value`.
    pub fn evaluate(&self, base_value: f32, sensors: &SensorSnapshot) -> f32 {
        base_value * self.evaluate_ratio(sensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_pressure_size() {
        let dyn_size = DynamicSetting::single(SensorKind::Pressure, BezierCurve::linear(), 0.2);
        let mut sensors = SensorSnapshot::default();
        
        sensors.pressure = 0.0;
        assert!((dyn_size.evaluate(100.0, &sensors) - 20.0).abs() < 1e-3);

        sensors.pressure = 1.0;
        assert!((dyn_size.evaluate(100.0, &sensors) - 100.0).abs() < 1e-3);

        sensors.pressure = 0.5;
        assert!((dyn_size.evaluate(100.0, &sensors) - 60.0).abs() < 1e-3);
    }
}
