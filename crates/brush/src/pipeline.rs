use glam::Vec2;
use std::time::Duration;
use crate::dab::DabInstance;
use crate::input::StrokeInput;
use crate::sensor::{SensorSnapshot, SensorTracker};
use crate::settings::BrushSettings;
use crate::smoother::StrokeSmoother;
use crate::spacing::SpacingAccumulator;
use crate::spline::SplineInterpolator;

/// The high-level Krita-inspired stroke pipeline that converts raw input events into GPU dab instances.
#[derive(Clone, Debug)]
pub struct StrokePipeline {
    settings: BrushSettings,
    smoother: StrokeSmoother,
    interpolator: SplineInterpolator,
    spacing_accum: SpacingAccumulator,
    sensor_tracker: SensorTracker,
    active: bool,
    last_dab_pos: Option<Vec2>,
    last_dab_time: Option<Duration>,
}

impl Default for StrokePipeline {
    fn default() -> Self {
        Self::new(BrushSettings::default())
    }
}

impl StrokePipeline {
    pub fn new(settings: BrushSettings) -> Self {
        let smoother = StrokeSmoother::new(settings.smoothing);
        let interpolator = SplineInterpolator::new();
        let spacing_accum = SpacingAccumulator::default();
        let sensor_tracker = SensorTracker::default();
        Self {
            settings,
            smoother,
            interpolator,
            spacing_accum,
            sensor_tracker,
            active: false,
            last_dab_pos: None,
            last_dab_time: None,
        }
    }

    /// Updates brush settings.
    pub fn set_settings(&mut self, settings: BrushSettings) {
        self.smoother = StrokeSmoother::new(settings.smoothing);
        self.settings = settings;
    }

    pub fn settings(&self) -> &BrushSettings {
        &self.settings
    }

    pub fn settings_mut(&mut self) -> &mut BrushSettings {
        &mut self.settings
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Begins a new stroke with the initial down event.
    pub fn start(&mut self, input: StrokeInput) -> Vec<DabInstance> {
        self.active = true;
        self.smoother.reset();
        self.interpolator.reset();
        self.spacing_accum.reset();
        self.sensor_tracker.reset(input.pos, input.timestamp);
        self.last_dab_pos = Some(input.pos);
        self.last_dab_time = Some(input.timestamp);

        let smoothed = self.smoother.push(input);
        let _ = self.interpolator.push_substeps(smoothed);

        // Immediate initial dab on stylus contact
        let sensors = self.sensor_tracker.sample(
            smoothed.pos,
            smoothed.timestamp,
            smoothed.pressure,
            smoothed.tilt,
        );
        vec![self.create_dab(smoothed.pos, 0.0, &sensors)]
    }

    /// Feeds a drag/move event into the stroke pipeline.
    pub fn push(&mut self, input: StrokeInput) -> Vec<DabInstance> {
        if !self.active {
            return Vec::new();
        }

        let smoothed = self.smoother.push(input);
        let substeps = self.interpolator.push_substeps(smoothed);
        self.process_substeps(&substeps)
    }

    /// Triggers continuous airbrush spray when hovering/holding at current position.
    pub fn step_airbrush(
        &mut self,
        current_pos: Vec2,
        current_time: Duration,
        pressure: f32,
        tilt: Vec2,
    ) -> Vec<DabInstance> {
        if !self.active || self.settings.airbrush_rate.is_none() {
            return Vec::new();
        }

        let input = StrokeInput::new(current_pos, pressure, current_time).with_tilt(tilt);
        let smoothed = self.smoother.push(input);
        let substeps = self.interpolator.push_substeps(smoothed);
        self.process_substeps(&substeps)
    }

    /// Ends the stroke with the final up event, catching up any stabilizer lag.
    pub fn finish(&mut self, final_input: StrokeInput) -> Vec<DabInstance> {
        if !self.active {
            return Vec::new();
        }
        self.active = false;

        let mut dabs = Vec::new();
        let flush_points = self.smoother.finish(final_input);
        for pt in flush_points {
            let substeps = self.interpolator.push_substeps(pt);
            dabs.extend(self.process_substeps(&substeps));
        }

        dabs
    }

    /// Cancels the current stroke without catching up.
    pub fn cancel(&mut self) {
        self.active = false;
        self.smoother.reset();
        self.interpolator.reset();
        self.spacing_accum.reset();
        self.last_dab_pos = None;
        self.last_dab_time = None;
    }

    fn process_substeps(&mut self, substeps: &[crate::spline::SplineSubStep]) -> Vec<DabInstance> {
        let mut dabs = Vec::new();

        for step in substeps {
            let dt = if step.end.timestamp >= step.start.timestamp {
                (step.end.timestamp - step.start.timestamp).as_secs_f32()
            } else {
                0.0
            };

            let delta = step.end.pos - step.start.pos;
            let angle = if delta.length_squared() > 1e-6 {
                delta.y.atan2(delta.x)
            } else {
                0.0
            };

            let mut cur_pos = step.start.pos;
            let mut cur_dt = dt;
            let mut step_iterations = 0;

            loop {
                step_iterations += 1;
                if step_iterations > 256 {
                    break;
                }

                // Sample sensor state at cur_pos
                let sensors = self.sensor_tracker.sample(
                    cur_pos,
                    step.end.timestamp,
                    step.end.pressure,
                    step.end.tilt,
                );
                let spacing_info = self.settings.spacing_info(&sensors, angle);

                if let Some(factor) = self.spacing_accum.next_point_factor(
                    cur_pos,
                    step.end.pos,
                    cur_dt,
                    &spacing_info,
                ) {
                    let dab_pos = cur_pos.lerp(step.end.pos, factor);
                    let dab_pressure = step.start.pressure + (step.end.pressure - step.start.pressure) * factor;
                    let dab_tilt = step.start.tilt.lerp(step.end.tilt, factor);
                    let dab_time = if step.end.timestamp >= step.start.timestamp {
                        step.start.timestamp + (step.end.timestamp - step.start.timestamp).mul_f32(factor)
                    } else {
                        step.start.timestamp
                    };

                    let dab_sensors = self.sensor_tracker.sample(dab_pos, dab_time, dab_pressure, dab_tilt);
                    let dab = self.create_dab(dab_pos, angle, &dab_sensors);
                    dabs.push(dab);

                    self.last_dab_pos = Some(dab_pos);
                    self.last_dab_time = Some(dab_time);

                    if (step.end.pos - dab_pos).length_squared() > 0.25 {
                        cur_pos = dab_pos;
                        cur_dt *= 1.0 - factor;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        dabs
    }

    fn create_dab(&mut self, pos: Vec2, angle: f32, sensors: &SensorSnapshot) -> DabInstance {
        let radius = self.settings.evaluate_radius(sensors);
        let opacity = self.settings.evaluate_opacity(sensors);
        let flow = self.settings.evaluate_flow(sensors);
        let final_angle = self.settings.evaluate_angle(angle, sensors);
        let scatter = self.settings.evaluate_scatter(sensors);

        let mut color = self.settings.color;
        color[3] = (opacity * flow).clamp(0.0, 1.0);

        let final_pos = pos + scatter;

        DabInstance::new(
            [final_pos.x, final_pos.y],
            radius,
            self.settings.hardness,
            color,
            final_angle,
            self.settings.tip_mode,
            self.settings.aspect_ratio,
            self.settings.grain_scale,
            self.settings.grain_depth,
            self.settings.wet_edge,
        )
        .with_textures(self.settings.tip_tex_index, self.settings.grain_tex_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use glam::Vec2;

    #[test]
    fn test_pipeline_lifecycle() {
        let mut pipeline = StrokePipeline::new(BrushSettings {
            radius: 10.0,
            spacing_ratio: 0.2, // 4px spacing
            ..Default::default()
        });

        let p0 = StrokeInput::new(Vec2::new(0.0, 0.0), 1.0, Duration::ZERO);
        let dabs0 = pipeline.start(p0);
        assert!(!dabs0.is_empty(), "Should drop initial dab on touch");
        assert!(pipeline.is_active());

        let p1 = StrokeInput::new(Vec2::new(20.0, 0.0), 1.0, Duration::from_millis(16));
        let dabs1 = pipeline.push(p1);
        assert!(!dabs1.is_empty(), "Moving 20px with 4px spacing should drop dabs");

        let p2 = StrokeInput::new(Vec2::new(40.0, 0.0), 1.0, Duration::from_millis(32));
        let dabs2 = pipeline.finish(p2);
        assert!(!pipeline.is_active());
        assert!(!dabs2.is_empty());
    }

    #[test]
    fn test_pipeline_airbrush() {
        let mut pipeline = StrokePipeline::new(BrushSettings {
            radius: 10.0,
            spacing_ratio: 0.2,
            airbrush_rate: Some(50.0), // 50 dabs/sec -> 1 dab every 20ms
            ..Default::default()
        });

        let p0 = StrokeInput::new(Vec2::new(100.0, 100.0), 1.0, Duration::ZERO);
        let _ = pipeline.start(p0);

        // Stationary hover for 100ms -> should yield approx 5 dabs
        let mut airbrush_dabs = Vec::new();
        for i in 1..=5 {
            let t = Duration::from_millis(i * 20);
            let dabs = pipeline.step_airbrush(Vec2::new(100.0, 100.0), t, 1.0, Vec2::ZERO);
            airbrush_dabs.extend(dabs);
        }
        assert!(!airbrush_dabs.is_empty(), "Airbrush should drop dabs while stationary");
    }
}
