use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::curve::PressureCurve;
use crate::event::TabletEvent;
use crate::pose::StylusPose;
use crate::tool::{StylusButton, StylusState, StylusToolKind};

#[derive(thiserror::Error, Debug)]
pub enum TabletError {
    #[error("failed to initialize native tablet backend: {0}")]
    BuildFailed(String),
    #[error("tablet event pump error: {0}")]
    PumpFailed(String),
}

enum BackendState {
    Native(octotablet::Manager),
    Fallback,
}

/// Cross-platform manager for tablet digitizers and styluses.
pub struct TabletManager {
    backend: BackendState,
    pressure_curve: PressureCurve,
    active_tool: Option<StylusState>,
    tool_id_map: HashMap<octotablet::tool::ID, u64>,
    next_tool_id: u64,
    start_time: Instant,
    injected_events: Vec<TabletEvent>,
}

impl TabletManager {
    /// Attempts to connect to the operating system's native tablet subsystem
    /// (Wayland tablet-v2 or Windows Ink) using raw window handles.
    pub fn new_from_window<W>(window: &Arc<W>) -> Result<Self, TabletError>
    where
        W: HasWindowHandle + HasDisplayHandle + 'static,
    {
        match octotablet::Builder::new().build_shared(window) {
            Ok(manager) => Ok(Self {
                backend: BackendState::Native(manager),
                pressure_curve: PressureCurve::default(),
                active_tool: None,
                tool_id_map: HashMap::new(),
                next_tool_id: 1,
                start_time: Instant::now(),
                injected_events: Vec::new(),
            }),
            Err(e) => Err(TabletError::BuildFailed(e.to_string())),
        }
    }

    /// Creates a fallback / mock tablet manager for platforms without a native
    /// digitizer service, headless environments, or unit tests.
    pub fn new_fallback() -> Self {
        Self {
            backend: BackendState::Fallback,
            pressure_curve: PressureCurve::default(),
            active_tool: None,
            tool_id_map: HashMap::new(),
            next_tool_id: 1,
            start_time: Instant::now(),
            injected_events: Vec::new(),
        }
    }

    /// Returns true if a native OS tablet driver/server is active.
    pub fn has_native_backend(&self) -> bool {
        matches!(self.backend, BackendState::Native(_))
    }

    /// Sets the pressure calibration curve.
    pub fn set_pressure_curve(&mut self, curve: PressureCurve) {
        self.pressure_curve = curve;
    }

    /// Returns a reference to the active pressure curve.
    pub fn pressure_curve(&self) -> &PressureCurve {
        &self.pressure_curve
    }

    /// Injects a synthetic event into the event stream (useful for fallback or testing).
    pub fn inject_event(&mut self, event: TabletEvent) {
        self.injected_events.push(event);
    }

    /// Returns the currently active tool state if a tool is in proximity.
    pub fn active_tool(&self) -> Option<&StylusState> {
        self.active_tool.as_ref()
    }

    /// Returns true if a stylus is currently pressed against the tablet surface.
    pub fn is_drawing(&self) -> bool {
        self.active_tool.as_ref().map_or(false, |t| t.is_down)
    }

    /// Returns the active tool kind (Pen, Eraser, etc.) if one is present.
    pub fn active_tool_kind(&self) -> Option<StylusToolKind> {
        self.active_tool.as_ref().map(|t| t.kind)
    }

    /// Returns the last reported stylus pose if available.
    pub fn last_pose(&self) -> Option<StylusPose> {
        self.active_tool.as_ref().and_then(|t| t.last_pose)
    }

    /// Pumps the native tablet event loop, translates events, applies pressure curves,
    /// and returns all pending events since the last pump call.
    pub fn pump_events(&mut self) -> Result<Vec<TabletEvent>, TabletError> {
        let mut events = std::mem::take(&mut self.injected_events);

        // Update active state based on injected events first
        for ev in &events {
            self.apply_event_to_state(ev);
        }

        enum PendingEvent {
            In,
            Down,
            Pose {
                position: Vec2,
                raw_pressure: f32,
                tilt: Option<Vec2>,
                roll: Option<f32>,
                distance: Option<f32>,
            },
            Up,
            Out,
            Button {
                button_id: octotablet::tool::ButtonID,
                pressed: bool,
            },
        }

        let pending: Vec<(octotablet::tool::ID, StylusToolKind, PendingEvent)> = {
            let BackendState::Native(ref mut native_manager) = self.backend else {
                return Ok(events);
            };

            let raw_events = native_manager
                .pump()
                .map_err(|e| TabletError::PumpFailed(e.to_string()))?;

            let mut list = Vec::new();
            for event in raw_events {
                if let octotablet::events::Event::Tool { tool, event } = event {
                    let tool_id = tool.id();
                    let kind = convert_tool_type(tool.tool_type);

                    let p_ev = match event {
                        octotablet::events::ToolEvent::In { .. } => PendingEvent::In,
                        octotablet::events::ToolEvent::Down => PendingEvent::Down,
                        octotablet::events::ToolEvent::Pose(pose) => PendingEvent::Pose {
                            position: Vec2::new(pose.position[0], pose.position[1]),
                            raw_pressure: pose.pressure.get().unwrap_or(0.0),
                            tilt: pose.tilt.map(|t| Vec2::new(t[0], t[1])),
                            roll: pose.roll.get(),
                            distance: pose.distance.get(),
                        },
                        octotablet::events::ToolEvent::Up => PendingEvent::Up,
                        octotablet::events::ToolEvent::Out => PendingEvent::Out,
                        octotablet::events::ToolEvent::Button { button_id, pressed } => {
                            PendingEvent::Button { button_id, pressed }
                        }
                        _ => continue,
                    };

                    list.push((tool_id, kind, p_ev));
                }
            }
            list
        };

        let now = self.start_time.elapsed();
        for (raw_id, kind, p_ev) in pending {
            let tool_id = self.get_or_assign_tool_id(&raw_id);
            match p_ev {
                PendingEvent::In => {
                    let pose = StylusPose::new(Vec2::ZERO, 0.0, now);
                    let ev = TabletEvent::ProximityIn { tool_id, kind, pose };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
                PendingEvent::Down => {
                    let last_pose = self
                        .active_tool
                        .as_ref()
                        .and_then(|t| t.last_pose)
                        .unwrap_or_else(|| StylusPose::new(Vec2::ZERO, 1.0, now));
                    let ev = TabletEvent::Down {
                        tool_id,
                        kind,
                        pose: last_pose,
                    };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
                PendingEvent::Pose {
                    position,
                    raw_pressure,
                    tilt,
                    roll,
                    distance,
                } => {
                    let pressure = self.pressure_curve.apply(raw_pressure);
                    let stylus_pose = StylusPose {
                        position,
                        pressure,
                        tilt,
                        roll,
                        distance,
                        timestamp: now,
                    };
                    let is_down = self.is_drawing();
                    let ev = TabletEvent::Motion {
                        tool_id,
                        kind,
                        pose: stylus_pose,
                        is_down,
                    };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
                PendingEvent::Up => {
                    let last_pose = self
                        .active_tool
                        .as_ref()
                        .and_then(|t| t.last_pose)
                        .unwrap_or_else(|| StylusPose::new(Vec2::ZERO, 0.0, now));
                    let ev = TabletEvent::Up {
                        tool_id,
                        kind,
                        pose: last_pose,
                    };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
                PendingEvent::Out => {
                    let ev = TabletEvent::ProximityOut { tool_id, kind };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
                PendingEvent::Button { button_id, pressed } => {
                    let button = convert_button_id(button_id);
                    let ev = TabletEvent::Button {
                        tool_id,
                        kind,
                        button,
                        pressed,
                    };
                    self.apply_event_to_state(&ev);
                    events.push(ev);
                }
            }
        }

        Ok(events)
    }

    fn get_or_assign_tool_id(&mut self, id: &octotablet::tool::ID) -> u64 {
        if let Some(&num) = self.tool_id_map.get(id) {
            num
        } else {
            let num = self.next_tool_id;
            self.next_tool_id += 1;
            self.tool_id_map.insert(id.clone(), num);
            num
        }
    }

    fn apply_event_to_state(&mut self, event: &TabletEvent) {
        match *event {
            TabletEvent::ProximityIn { tool_id, kind, pose } => {
                let mut state = StylusState::new(tool_id, kind);
                state.in_proximity = true;
                state.last_pose = Some(pose);
                self.active_tool = Some(state);
            }
            TabletEvent::ProximityOut { tool_id, .. } => {
                if let Some(ref mut st) = self.active_tool {
                    if st.tool_id == tool_id {
                        st.in_proximity = false;
                        st.is_down = false;
                    }
                }
            }
            TabletEvent::Down { tool_id, kind, pose } => {
                let st = self.active_tool.get_or_insert_with(|| {
                    let mut s = StylusState::new(tool_id, kind);
                    s.in_proximity = true;
                    s
                });
                st.is_down = true;
                st.last_pose = Some(pose);
            }
            TabletEvent::Motion { tool_id, kind, pose, is_down } => {
                let st = self.active_tool.get_or_insert_with(|| {
                    let mut s = StylusState::new(tool_id, kind);
                    s.in_proximity = true;
                    s
                });
                st.is_down = is_down;
                st.last_pose = Some(pose);
            }
            TabletEvent::Up { pose, .. } => {
                if let Some(ref mut st) = self.active_tool {
                    st.is_down = false;
                    st.last_pose = Some(pose);
                }
            }
            TabletEvent::Button { button, pressed, .. } => {
                if let Some(ref mut st) = self.active_tool {
                    match button {
                        StylusButton::Barrel1 => st.barrel1_pressed = pressed,
                        StylusButton::Barrel2 => st.barrel2_pressed = pressed,
                        _ => {}
                    }
                }
            }
        }
    }
}

fn convert_tool_type(tool_type: Option<octotablet::tool::Type>) -> StylusToolKind {
    match tool_type {
        Some(octotablet::tool::Type::Pen) => StylusToolKind::Pen,
        Some(octotablet::tool::Type::Eraser) => StylusToolKind::Eraser,
        Some(octotablet::tool::Type::Airbrush) => StylusToolKind::Airbrush,
        Some(octotablet::tool::Type::Brush) => StylusToolKind::Brush,
        Some(octotablet::tool::Type::Pencil) => StylusToolKind::Pencil,
        _ => StylusToolKind::Unknown,
    }
}

fn convert_button_id(button_id: octotablet::tool::ButtonID) -> StylusButton {
    // octotablet ButtonID formats like ButtonID(0), etc.
    let debug_str = format!("{button_id:?}");
    if debug_str.contains('0') {
        StylusButton::Barrel1
    } else if debug_str.contains('1') {
        StylusButton::Barrel2
    } else if debug_str.contains('2') {
        StylusButton::Barrel3
    } else {
        StylusButton::Other(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_fallback_manager_lifecycle() {
        let mut manager = TabletManager::new_fallback();
        assert!(!manager.has_native_backend());
        assert!(!manager.is_drawing());

        let t0 = Duration::from_millis(0);
        let pose1 = StylusPose::new(Vec2::new(10.0, 20.0), 0.5, t0);

        manager.inject_event(TabletEvent::Down {
            tool_id: 1,
            kind: StylusToolKind::Pen,
            pose: pose1,
        });

        let events = manager.pump_events().unwrap();
        assert_eq!(events.len(), 1);
        assert!(manager.is_drawing());
        assert_eq!(manager.active_tool_kind(), Some(StylusToolKind::Pen));
        assert_eq!(manager.last_pose().unwrap().position, Vec2::new(10.0, 20.0));

        let t1 = Duration::from_millis(16);
        let pose2 = StylusPose::new(Vec2::new(15.0, 25.0), 0.0, t1);
        manager.inject_event(TabletEvent::Up {
            tool_id: 1,
            kind: StylusToolKind::Pen,
            pose: pose2,
        });

        let events2 = manager.pump_events().unwrap();
        assert_eq!(events2.len(), 1);
        assert!(!manager.is_drawing());
    }
}
