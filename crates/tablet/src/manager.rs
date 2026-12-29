use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use octotablet::tool::ButtonCode;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::curve::PressureCurve;
use crate::event::{PadEvent, TabletEvent};
use crate::pad::Pads;
use crate::pose::StylusPose;
use crate::tool::{StylusButton, StylusState, StylusToolKind, ToolIdentity};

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
    identities: HashMap<u64, ToolIdentity>,
    pads: Pads,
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
                identities: HashMap::new(),
                pads: Pads::default(),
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
            identities: HashMap::new(),
            pads: Pads::default(),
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

    /// What tells a tool from others, by the number events have for it.
    pub fn tool_identity(&self, tool_id: u64) -> Option<&ToolIdentity> {
        self.identities.get(&tool_id)
    }

    /// Pumps the native tablet event loop, translates events, applies pressure curves,
    /// and returns all pending events since the last pump call.
    pub fn pump_events(&mut self) -> Result<Vec<TabletEvent>, TabletError> {
        let mut events = Vec::new();
        for ev in std::mem::take(&mut self.injected_events) {
            self.take_event(ev, &mut events);
        }

        enum PendingEvent {
            In {
                surface: Option<usize>,
            },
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
                button: StylusButton,
                pressed: bool,
            },
        }
        enum Pending {
            Tool(octotablet::tool::ID, StylusToolKind, ToolIdentity, PendingEvent),
            Pad(u64, PadEvent),
        }

        let pending: Vec<Pending> = {
            let BackendState::Native(ref mut native_manager) = self.backend else {
                return Ok(events);
            };

            let raw_events = native_manager
                .pump()
                .map_err(|e| TabletError::PumpFailed(e.to_string()))?;

            let mut list = Vec::new();
            let mut on_pads = Vec::new();
            for event in raw_events {
                if let octotablet::events::Event::Pad { pad, event } = event {
                    self.pads.read(pad, &event, &mut on_pads);
                    list.extend(on_pads.drain(..).map(|(id, event)| Pending::Pad(id, event)));
                }
                if let octotablet::events::Event::Tool { tool, event } = event {
                    let tool_id = tool.id();
                    let kind = convert_tool_type(tool.tool_type);

                    let p_ev = match event {
                        octotablet::events::ToolEvent::In { surface, .. } => PendingEvent::In { surface },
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
                            let Some(button) = convert_button(button_id.code()) else {
                                continue;
                            };
                            PendingEvent::Button { button, pressed }
                        }
                        _ => continue,
                    };

                    let identity = ToolIdentity {
                        hardware_id: tool.hardware_id.map(|id| id.get()),
                        name: tool.name.clone(),
                    };
                    list.push(Pending::Tool(tool_id, kind, identity, p_ev));
                }
            }
            list
        };

        let now = self.start_time.elapsed();
        for item in pending {
            let (raw_id, kind, identity, p_ev) = match item {
                Pending::Tool(raw_id, kind, identity, p_ev) => (raw_id, kind, identity, p_ev),
                Pending::Pad(pad_id, event) => {
                    self.take_event(TabletEvent::Pad { pad_id, event }, &mut events);
                    continue;
                }
            };
            let tool_id = self.get_or_assign_tool_id(&raw_id);
            self.identities.insert(tool_id, identity);
            match p_ev {
                PendingEvent::In { surface } => {
                    let pose = StylusPose::new(Vec2::ZERO, 0.0, now);
                    let ev = TabletEvent::ProximityIn { tool_id, kind, pose, surface };
                    self.take_event(ev, &mut events);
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
                    self.take_event(ev, &mut events);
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
                    self.take_event(ev, &mut events);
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
                    self.take_event(ev, &mut events);
                }
                PendingEvent::Out => {
                    let ev = TabletEvent::ProximityOut { tool_id, kind };
                    self.take_event(ev, &mut events);
                }
                PendingEvent::Button { button, pressed } => {
                    let ev = TabletEvent::Button {
                        tool_id,
                        kind,
                        button,
                        pressed,
                    };
                    self.take_event(ev, &mut events);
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

    /// Follows an event and passes it on. A button that is held when the pen
    /// goes, which includes going to another window, is let go before that.
    fn take_event(&mut self, event: TabletEvent, out: &mut Vec<TabletEvent>) {
        if let TabletEvent::ProximityOut { tool_id, kind } = event
            && let Some(st) = self.active_tool.as_mut().filter(|st| st.tool_id == tool_id)
        {
            out.extend(st.pressed_buttons.drain(..).map(|button| TabletEvent::Button {
                tool_id,
                kind,
                button,
                pressed: false,
            }));
        }
        self.apply_event_to_state(&event);
        out.push(event);
    }

    fn apply_event_to_state(&mut self, event: &TabletEvent) {
        match *event {
            TabletEvent::ProximityIn { tool_id, kind, pose, .. } => {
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
                    st.pressed_buttons.retain(|held| *held != button);
                    if pressed {
                        st.pressed_buttons.push(button);
                    }
                }
            }
            TabletEvent::Pad { .. } => {}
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

/// Which button of the pen a system means, or `None` for the tip, which is told
/// by the events for touching.
fn convert_button(code: ButtonCode) -> Option<StylusButton> {
    // `linux/input-event-codes.h`
    const BTN_TOUCH: u32 = 0x14a;
    const BTN_STYLUS: u32 = 0x14b;
    const BTN_STYLUS2: u32 = 0x14c;
    const BTN_STYLUS3: u32 = 0x149;
    // Windows Ink has a single barrel button.
    const GUID_TIPBUTTON: u128 = 0x039143d3_78cb_449c_a8e7_67d18864c332;
    const GUID_BARRELBUTTON: u128 = 0xf0720328_663b_418f_85a6_9531ae3ecdfa;

    Some(match code {
        ButtonCode::Evdev(BTN_TOUCH) | ButtonCode::Ink(GUID_TIPBUTTON) => return None,
        ButtonCode::Evdev(BTN_STYLUS) | ButtonCode::Ink(GUID_BARRELBUTTON) => StylusButton::Barrel1,
        ButtonCode::Evdev(BTN_STYLUS2) => StylusButton::Barrel2,
        ButtonCode::Evdev(BTN_STYLUS3) => StylusButton::Barrel3,
        ButtonCode::Evdev(code) => StylusButton::Other(code),
        // Its first part tells the GUIDs of buttons apart.
        ButtonCode::Ink(guid) => StylusButton::Other((guid >> 96) as u32),
    })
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

    #[test]
    fn a_held_button_is_let_go_when_the_pen_leaves() {
        let (tool_id, kind) = (1, StylusToolKind::Pen);
        let button = |button, pressed| TabletEvent::Button { tool_id, kind, button, pressed };
        let pose = StylusPose::new(Vec2::ZERO, 0.0, Duration::ZERO);
        let out = TabletEvent::ProximityOut { tool_id, kind };
        let mut manager = TabletManager::new_fallback();

        manager.inject_event(TabletEvent::ProximityIn { tool_id, kind, pose, surface: None });
        manager.inject_event(button(StylusButton::Barrel1, true));
        manager.inject_event(button(StylusButton::Barrel2, true));
        manager.inject_event(button(StylusButton::Barrel1, false));
        manager.pump_events().unwrap();
        let tool = manager.active_tool().unwrap();
        assert!(!tool.is_pressed(StylusButton::Barrel1));
        assert!(tool.is_pressed(StylusButton::Barrel2));

        manager.inject_event(out);
        assert_eq!(manager.pump_events().unwrap(), [button(StylusButton::Barrel2, false), out]);
        // Once only.
        manager.inject_event(out);
        assert_eq!(manager.pump_events().unwrap(), [out]);
    }

    #[test]
    fn the_buttons_of_both_systems_are_told_apart() {
        let evdev = |code| convert_button(ButtonCode::Evdev(code));
        assert_eq!(evdev(0x14b), Some(StylusButton::Barrel1));
        assert_eq!(evdev(0x14c), Some(StylusButton::Barrel2));
        assert_eq!(evdev(0x149), Some(StylusButton::Barrel3));
        assert_eq!(evdev(0x100), Some(StylusButton::Other(0x100)));
        let barrel = 0xf0720328_663b_418f_85a6_9531ae3ecdfa;
        assert_eq!(convert_button(ButtonCode::Ink(barrel)), Some(StylusButton::Barrel1));
        let tip = 0x039143d3_78cb_449c_a8e7_67d18864c332;
        assert_eq!(convert_button(ButtonCode::Ink(tip)), None);
    }
}
