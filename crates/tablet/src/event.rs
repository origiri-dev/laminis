use crate::{StylusButton, StylusPose, StylusToolKind};

/// Unified tablet event stream representing stylus and digitizer interactions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TabletEvent {
    /// Stylus entered proximity sensing range above the digitizer.
    ProximityIn {
        tool_id: u64,
        kind: StylusToolKind,
        pose: StylusPose,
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
}

impl TabletEvent {
    /// Returns the tool ID associated with this event.
    pub fn tool_id(&self) -> u64 {
        match *self {
            Self::ProximityIn { tool_id, .. }
            | Self::ProximityOut { tool_id, .. }
            | Self::Down { tool_id, .. }
            | Self::Motion { tool_id, .. }
            | Self::Up { tool_id, .. }
            | Self::Button { tool_id, .. } => tool_id,
        }
    }

    /// Returns the tool kind associated with this event.
    pub fn tool_kind(&self) -> StylusToolKind {
        match *self {
            Self::ProximityIn { kind, .. }
            | Self::ProximityOut { kind, .. }
            | Self::Down { kind, .. }
            | Self::Motion { kind, .. }
            | Self::Up { kind, .. }
            | Self::Button { kind, .. } => kind,
        }
    }

    /// Returns the pose associated with this event, if present.
    pub fn pose(&self) -> Option<StylusPose> {
        match *self {
            Self::ProximityIn { pose, .. }
            | Self::Down { pose, .. }
            | Self::Motion { pose, .. }
            | Self::Up { pose, .. } => Some(pose),
            Self::ProximityOut { .. } | Self::Button { .. } => None,
        }
    }
}
