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
    /// First barrel button (closest to tip, often mapped to eyedropper or right-click).
    Barrel1,
    /// Second barrel button (further from tip, often mapped to canvas pan or middle-click).
    Barrel2,
    /// Third barrel button if present on advanced styluses.
    Barrel3,
    /// Eraser tip contact or tail button.
    EraserTip,
    /// Raw device button index.
    Other(u32),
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
    /// Whether barrel button 1 is currently held.
    pub barrel1_pressed: bool,
    /// Whether barrel button 2 is currently held.
    pub barrel2_pressed: bool,
}

impl StylusState {
    pub fn new(tool_id: u64, kind: StylusToolKind) -> Self {
        Self {
            tool_id,
            kind,
            in_proximity: false,
            is_down: false,
            last_pose: None,
            barrel1_pressed: false,
            barrel2_pressed: false,
        }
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
