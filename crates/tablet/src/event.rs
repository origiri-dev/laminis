use crate::{StylusButton, StylusPose, StylusToolKind};

/// Unified tablet event stream representing stylus and digitizer interactions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TabletEvent {
    /// Stylus entered proximity sensing range above the digitizer.
    ProximityIn {
        tool_id: u64,
        kind: StylusToolKind,
        pose: StylusPose,
        /// Wayland: the address of the `wl_surface` it is over. All positions are
        /// relative to that until it goes, which it does between windows.
        surface: Option<usize>,
    },
    /// Stylus left proximity sensing range.
    ProximityOut {
        tool_id: u64,
        kind: StylusToolKind,
    },
    /// Stylus nib made contact with the tablet surface (stroke start).
    Down {
        tool_id: u64,
        kind: StylusToolKind,
        pose: StylusPose,
    },
    /// Stylus moved across the tablet (while hovering or drawing).
    Motion {
        tool_id: u64,
        kind: StylusToolKind,
        pose: StylusPose,
        is_down: bool,
    },
    /// Stylus nib lifted from the tablet surface (stroke end).
    Up {
        tool_id: u64,
        kind: StylusToolKind,
        pose: StylusPose,
    },
    /// A button on the stylus barrel or tail was pressed or released.
    Button {
        tool_id: u64,
        kind: StylusToolKind,
        button: StylusButton,
        pressed: bool,
    },
    /// Something on the tablet beside its surface was used.
    Pad { pad_id: u64, event: PadEvent },
}

/// What is done with the buttons, rings and strips of a tablet.
///
/// Wayland tells of them; Windows Ink does not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadEvent {
    /// Buttons are counted from 0.
    Button { button: u32, pressed: bool },
    /// A ring was turned by `angle` radians, clockwise above 0.
    Ring { ring: u32, angle: f32 },
    /// A finger moved along a strip by a part of its length, down or to the right above 0.
    Strip { strip: u32, distance: f32 },
}

impl TabletEvent {
    /// Returns the tool ID associated with this event; a pad has none.
    pub fn tool_id(&self) -> Option<u64> {
        match *self {
            Self::ProximityIn { tool_id, .. }
            | Self::ProximityOut { tool_id, .. }
            | Self::Down { tool_id, .. }
            | Self::Motion { tool_id, .. }
            | Self::Up { tool_id, .. }
            | Self::Button { tool_id, .. } => Some(tool_id),
            Self::Pad { .. } => None,
        }
    }

    /// Returns the tool kind associated with this event; a pad has none.
    pub fn tool_kind(&self) -> Option<StylusToolKind> {
        match *self {
            Self::ProximityIn { kind, .. }
            | Self::ProximityOut { kind, .. }
            | Self::Down { kind, .. }
            | Self::Motion { kind, .. }
            | Self::Up { kind, .. }
            | Self::Button { kind, .. } => Some(kind),
            Self::Pad { .. } => None,
        }
    }

    /// Returns the pose associated with this event, if present.
    pub fn pose(&self) -> Option<StylusPose> {
        match *self {
            Self::ProximityIn { pose, .. }
            | Self::Down { pose, .. }
            | Self::Motion { pose, .. }
            | Self::Up { pose, .. } => Some(pose),
            Self::ProximityOut { .. } | Self::Button { .. } | Self::Pad { .. } => None,
        }
    }
}
