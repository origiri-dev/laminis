use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::StylusPose;

/// The physical or logical tool reporting events (pen tip, eraser, airbrush, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum StylusToolKind {
    #[default]
    Pen,
    Eraser,
    Airbrush,
    Brush,
    Pencil,
    Unknown,
}

impl StylusToolKind {
    /// Returns true if this tool is intended for erasing.
    pub fn is_eraser(&self) -> bool {
        matches!(self, Self::Eraser)
    }
}

/// Buttons located on the stylus body or eraser end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StylusButton {
    /// First barrel button (closest to tip).
    Barrel1,
    /// Second barrel button (further from tip).
    Barrel2,
    /// Third barrel button if present on advanced styluses.
    Barrel3,
    /// Eraser tip contact or tail button.
    EraserTip,
    /// Another button, by the number the system has for it.
    Other(u32),
}

/// What tells one tool from another, also after the app was closed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolIdentity {
    /// A number in the tool itself. Both ends of a pen have the same one.
    /// Simple pens have none.
    pub hardware_id: Option<u64>,
    /// Its name, where the system knows one.
    pub name: Option<String>,
}

/// Dynamic state of an active stylus tracked over time.
#[derive(Clone, Debug, Default)]
pub struct StylusState {
    /// Device tool ID.
    pub tool_id: u64,
    /// Kind of tool (Pen, Eraser, etc.).
    pub kind: StylusToolKind,
    /// Whether the tool is within proximity range above the tablet.
    pub in_proximity: bool,
    /// Whether the tool is pressed in contact with the surface.
    pub is_down: bool,
    /// Most recent pose reported.
    pub last_pose: Option<StylusPose>,
    /// The buttons held now, in the order they were pressed.
    pub pressed_buttons: Vec<StylusButton>,
}

impl StylusState {
    pub fn new(tool_id: u64, kind: StylusToolKind) -> Self {
        Self {
            tool_id,
            kind,
            in_proximity: false,
            is_down: false,
            last_pose: None,
            pressed_buttons: Vec::new(),
        }
    }

    /// Whether a button is held.
    pub fn is_pressed(&self, button: StylusButton) -> bool {
        self.pressed_buttons.contains(&button)
    }

    /// Returns the last known stylus position if available.
    pub fn position(&self) -> Option<Vec2> {
        self.last_pose.map(|p| p.position)
    }

    /// Returns the current pressure (or 0.0 if not touching).
    pub fn pressure(&self) -> f32 {
        if self.is_down {
            self.last_pose.map(|p| p.pressure).unwrap_or(0.0)
        } else {
            0.0
        }
    }
}
