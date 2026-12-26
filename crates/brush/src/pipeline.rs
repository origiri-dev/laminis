use std::f32::consts::{FRAC_PI_2, PI};
use std::time::Duration;

use glam::Vec2;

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
    /// A tip that turns with the stroke waits for its direction before it touches down.
    waiting: Option<(Vec2, SensorSnapshot)>,
    /// The last dab, and the angle its tip had from the stroke's direction.
    last_turned: Option<(DabInstance, f32)>,
    /// What the last dab was made of.
    last_sensors: Option<SensorSnapshot>,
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
            waiting: None,
            last_turned: None,
            last_sensors: None,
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

    /// What the pen did at the last dab, as the settings that follow it saw it.
    pub fn last_sensors(&self) -> Option<&SensorSnapshot> {
        self.last_sensors.as_ref()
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
        self.last_turned = None;
        self.waiting = None;
        if self.settings.turns_with_stroke() {
            self.waiting = Some((smoothed.pos, sensors));
            return Vec::new();
        }
        let angle = self.settings.tip_rotation(0.0, &sensors);
        vec![self.create_dab(smoothed.pos, angle, &sensors)]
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
        // It was only a touch
        if let Some((pos, sensors)) = self.waiting.take() {
            let angle = self.settings.tip_rotation(0.0, &sensors);
            dabs.push(self.create_dab(pos, angle, &sensors));
        }

        dabs
    }

    /// Cancels the current stroke without catching up.
    pub fn cancel(&mut self) {
        self.active = false;
        self.waiting = None;
        self.last_turned = None;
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
            let moves = delta.length_squared() > 1e-6;
            let direction = if moves { delta.y.atan2(delta.x) } else { 0.0 };
            if moves && let Some((pos, sensors)) = self.waiting.take() {
                self.put_dab(pos, direction, &sensors, &mut dabs);
            }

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
                let angle = self.settings.tip_rotation(direction, &sensors);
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
                    self.put_dab(dab_pos, direction, &dab_sensors, &mut dabs);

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

    /// Puts down the next dab of a stroke that goes in `direction`. Where the tip turned since
    /// the last one, dabs in between take it there, so that its ends leave no gaps.
    fn put_dab(
        &mut self,
        pos: Vec2,
        direction: f32,
        sensors: &SensorSnapshot,
        dabs: &mut Vec<DabInstance>,
    ) {
        let mut angle = self.settings.tip_rotation(direction, sensors);
        if !self.settings.turns_with_stroke() {
            dabs.push(self.create_dab(pos, angle, sensors));
            return;
        }
        let Some((last, last_angle)) = self.last_turned else {
            let dab = self.create_dab(pos, angle, sensors);
            self.last_turned = Some((dab, angle));
            dabs.push(dab);
            return;
        };
        // Half a turn is the same tip: going back, it is not turned over. So it is never
        // turned by more than a quarter at once.
        let turn = (angle - last_angle + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
        angle = last_angle + turn;
        let mut dab = self.create_dab(pos, angle, sensors);
        let reach = dab.radius * dab.aspect_ratio.max(1.0);
        let step = (dab.radius * 2.0 * self.settings.spacing_ratio).max(0.5);
        let between = ((turn.abs() * reach / step).ceil() as usize).clamp(1, 96);
        // Together they put down as much as one dab would
        let share = |alpha: f32| 1.0 - (1.0 - alpha).powf(1.0 / between as f32);
        for n in 1..between {
            let t = n as f32 / between as f32;
            let mix = |a: f32, b: f32| a + (b - a) * t;
            let mut turned = dab;
            turned.position = Vec2::from(last.position).lerp(pos, t).into();
            turned.radius = mix(last.radius, dab.radius);
            turned.rotation = last_angle + turn * t;
            turned.color[3] = share(dab.color[3]);
            dabs.push(turned);
        }
        self.last_turned = Some((dab, angle));
        dab.color[3] = share(dab.color[3]);
        dabs.push(dab);
    }

    fn create_dab(&mut self, pos: Vec2, angle: f32, sensors: &SensorSnapshot) -> DabInstance {
        self.last_sensors = Some(*sensors);
        let radius = self.settings.evaluate_radius(sensors);
        let flow = self.settings.evaluate_flow(sensors);
        let final_angle = angle + self.settings.evaluate_turn(sensors);
        let scatter = self.settings.evaluate_scatter(sensors);

        let mut color = self.settings.color;
        color[3] = (color[3] * flow).clamp(0.0, 1.0);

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

    /// The dabs of a brush going through `points`.
    fn stroke(settings: BrushSettings, points: &[(f32, f32)]) -> Vec<DabInstance> {
        let mut pipeline = StrokePipeline::new(BrushSettings {
            smoothing: crate::SmoothingMode::None,
            ..settings
        });
        let at = |n: usize| {
            let (x, y) = points[n];
            StrokeInput::new(Vec2::new(x, y), 1.0, Duration::from_millis(16 * n as u64))
        };
        let mut dabs = pipeline.start(at(0));
        for n in 1..points.len() - 1 {
            dabs.extend(pipeline.push(at(n)));
        }
        dabs.extend(pipeline.finish(at(points.len() - 1)));
        dabs
    }

    fn flat() -> BrushSettings {
        BrushSettings {
            radius: 10.0,
            aspect_ratio: 3.0,
            tip_angle: FRAC_PI_2,
            ..Default::default()
        }
    }

    #[test]
    fn a_flat_tip_starts_in_the_direction_of_the_stroke() {
        let down: Vec<(f32, f32)> = (0..12).map(|n| (0.0, 10.0 * n as f32)).collect();
        let dabs = stroke(flat(), &down);
        assert_eq!(dabs[0].position, [0.0, 0.0]);
        for dab in &dabs {
            assert!((dab.rotation - PI).abs() < 0.01, "{}", dab.rotation);
        }
        // A touch still leaves a mark
        assert_eq!(stroke(flat(), &[(5.0, 5.0), (5.0, 5.0)]).len(), 1);
    }

    #[test]
    fn the_ends_of_a_tip_leave_no_gaps_at_a_corner() {
        let mut corner: Vec<(f32, f32)> = (0..8).map(|n| (12.0 * n as f32, 0.0)).collect();
        corner.extend((1..8).map(|n| (84.0, 12.0 * n as f32)));
        let dabs = stroke(flat(), &corner);
        let end = |dab: &DabInstance| {
            let reach = Vec2::from_angle(dab.rotation) * dab.radius * dab.aspect_ratio;
            Vec2::from(dab.position) + reach
        };
        for pair in dabs.windows(2) {
            let moved = end(&pair[0]).distance(end(&pair[1]));
            assert!(moved < 10.0, "{moved}");
        }
        // Going back, the tip is not turned over
        let back = [(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (30.0, 0.0), (0.0, 0.0)];
        let dabs = stroke(flat(), &back);
        assert!(dabs.iter().all(|dab| (dab.rotation - FRAC_PI_2).abs() < 0.01));
    }

    #[test]
    fn a_nib_keeps_its_angle() {
        let nib = BrushSettings {
            tip_direction: crate::TipDirection::Fixed,
            tip_angle: 0.5,
            ..flat()
        };
        let circle: Vec<(f32, f32)> = (0..30)
            .map(|n| (50.0 * (n as f32 * 0.2).cos(), 50.0 * (n as f32 * 0.2).sin()))
            .collect();
        assert!(stroke(nib, &circle).iter().all(|dab| dab.rotation == 0.5));
    }
}
