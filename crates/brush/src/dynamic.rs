use serde::{Deserialize, Serialize};

use crate::curve::BezierCurve;
use crate::sensor::{SensorKind, SensorSnapshot};

/// One thing about the pen that changes a property, and how much of the property is left at
/// each of its values.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicChannel {
    pub sensor: SensorKind,
    pub curve: BezierCurve,
}

impl DynamicChannel {
    pub const fn new(sensor: SensorKind, curve: BezierCurve) -> Self {
        Self { sensor, curve }
    }

    pub fn evaluate(&self, sensors: &SensorSnapshot) -> f32 {
        self.curve.evaluate(sensors.get(self.sensor))
    }
}

/// What changes a property of the dabs (size, flow, ...) along a stroke. Each channel takes its
/// part away from what the others left: where one of them is nothing, so is the property.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicSetting {
    pub channels: Vec<DynamicChannel>,
    /// In older files, the least that was left; now part of the curves ([`Self::migrated`]).
    #[serde(default, skip_serializing)]
    min_ratio: f32,
}

impl DynamicSetting {
    /// `least` is what is left of the property where the curve is 0.
    pub fn single(sensor: SensorKind, curve: BezierCurve, least: f32) -> Self {
        Self::from_channels(vec![DynamicChannel::new(sensor, curve.lifted(least))])
    }

    pub fn from_channels(channels: Vec<DynamicChannel>) -> Self {
        Self {
            channels,
            min_ratio: 0.0,
        }
    }

    /// More with more pressure, from `least` on.
    pub fn pressure(least: f32) -> Self {
        Self::single(SensorKind::Pressure, BezierCurve::smoothstep(), least)
    }

    /// Anything, evenly, for every dab.
    pub fn random() -> Self {
        Self::single(SensorKind::Random, BezierCurve::linear(), 0.0)
    }

    /// The same as an older file meant it.
    pub(crate) fn migrated(mut self) -> Self {
        for channel in &mut self.channels {
            channel.curve = channel.curve.lifted(self.min_ratio);
        }
        self.min_ratio = 0.0;
        self
    }

    /// How much of the property is left, in [0.0, 1.0].
    pub fn evaluate_ratio(&self, sensors: &SensorSnapshot) -> f32 {
        self.channels.iter().map(|channel| channel.evaluate(sensors)).product()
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
    fn channels_take_their_parts_one_after_the_other() {
        let mut setting = DynamicSetting::single(SensorKind::Pressure, BezierCurve::linear(), 0.2);
        let mut sensors = SensorSnapshot::default();
        for (pressure, left) in [(0.0, 20.0), (0.5, 60.0), (1.0, 100.0)] {
            sensors.pressure = pressure;
            assert!((setting.evaluate(100.0, &sensors) - left).abs() < 1e-2);
        }
        setting.channels.push(DynamicChannel::new(SensorKind::Speed, BezierCurve::inverted()));
        sensors.speed = 0.5;
        assert!((setting.evaluate(100.0, &sensors) - 50.0).abs() < 1e-2);
        sensors.speed = 1.0;
        assert_eq!(setting.evaluate(100.0, &sensors), 0.0);
    }
}
