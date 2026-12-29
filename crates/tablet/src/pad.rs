//! The buttons, rings and strips of tablets.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use octotablet::events::{PadEvent as RawEvent, PadGroupEvent, TouchStripEvent};
use octotablet::pad::{self, Pad};

use crate::event::PadEvent;

/// Numbers the pads and follows what is held and touched on them.
#[derive(Default)]
pub(crate) struct Pads {
    ids: HashMap<pad::ID, u64>,
    held: Vec<(u64, u32)>,
    touches: Touches,
}

impl Pads {
    /// Appends what an event means, with the number of the pad.
    pub fn read(&mut self, pad: &Pad, event: &RawEvent, out: &mut Vec<(u64, PadEvent)>) {
        let next = self.ids.len() as u64 + 1;
        let id = *self.ids.entry(pad.id()).or_insert(next);
        match event {
            RawEvent::Button { button_idx, pressed, .. } => out.extend(self.button(id, *button_idx, *pressed)),
            RawEvent::Group { event, .. } => {
                // Rings and strips are counted through all groups of a pad.
                let groups = || pad.groups.iter();
                match event {
                    PadGroupEvent::Ring { ring, event } => {
                        let at = groups().flat_map(|g| &g.rings).position(|r| r.id() == ring.id());
                        let ring = at.unwrap_or_default() as u32;
                        let moved = self.touches.moved(id, Part::Ring(ring), event);
                        out.extend(moved.map(|by| (id, PadEvent::Ring { ring, angle: shorter_way(by) })));
                    }
                    PadGroupEvent::Strip { strip, event } => {
                        let at = groups().flat_map(|g| &g.strips).position(|s| s.id() == strip.id());
                        let strip = at.unwrap_or_default() as u32;
                        let moved = self.touches.moved(id, Part::Strip(strip), event);
                        out.extend(moved.map(|distance| (id, PadEvent::Strip { strip, distance })));
                    }
                    PadGroupEvent::Mode(_) => {}
                }
            }
            // Another window has the pad now, and gets what happens to it.
            RawEvent::Exit | RawEvent::Removed => out.extend(self.leave(id)),
            RawEvent::Added | RawEvent::Enter { .. } => {}
        }
    }

    fn button(&mut self, pad: u64, button: u32, pressed: bool) -> Option<(u64, PadEvent)> {
        let was = self.held.iter().position(|&held| held == (pad, button));
        match (was, pressed) {
            (None, true) => self.held.push((pad, button)),
            (Some(at), false) => {
                self.held.remove(at);
            }
            _ => return None,
        }
        Some((pad, PadEvent::Button { button, pressed }))
    }

    /// Lets go of everything on a pad.
    fn leave(&mut self, pad: u64) -> Vec<(u64, PadEvent)> {
        self.touches.0.retain(|(of, _), _| *of != pad);
        let held = self.held.extract_if(.., |(of, _)| *of == pad);
        held.map(|(pad, button)| (pad, PadEvent::Button { button, pressed: false })).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Part {
    Ring(u32),
    Strip(u32),
}

/// Where rings and strips are touched. They tell places; what is wanted is
/// how far a finger went.
#[derive(Default)]
struct Touches(HashMap<(u64, Part), f32>);

impl Touches {
    /// How far the finger went since the last place, if it was there before.
    fn moved(&mut self, pad: u64, part: Part, event: &TouchStripEvent) -> Option<f32> {
        match event {
            TouchStripEvent::Pose(at) => {
                let before = self.0.insert((pad, part), *at)?;
                (before != *at).then_some(at - before)
            }
            TouchStripEvent::Up => {
                self.0.remove(&(pad, part));
                None
            }
            TouchStripEvent::Source(_) | TouchStripEvent::Frame(_) => None,
        }
    }
}

/// The angle between two places on a ring, past its top where that is nearer.
fn shorter_way(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn a_ring_is_turned_past_its_top() {
        assert!(near(shorter_way(0.1 - (TAU - 0.1)), 0.2));
        assert!(near(shorter_way((TAU - 0.1) - 0.1), -0.2));
        assert!(near(shorter_way(0.3), 0.3));
    }

    #[test]
    fn a_new_touch_moves_nothing() {
        let mut touches = Touches::default();
        let ring = Part::Ring(0);
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Pose(1.0)), None);
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Pose(1.5)), Some(0.5));
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Pose(1.5)), None);
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Up), None);
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Pose(3.0)), None);
        // Another part, or another pad, is touched on its own.
        assert_eq!(touches.moved(1, Part::Strip(0), &TouchStripEvent::Pose(0.0)), None);
        assert_eq!(touches.moved(2, ring, &TouchStripEvent::Pose(0.0)), None);
        assert_eq!(touches.moved(1, ring, &TouchStripEvent::Pose(2.0)), Some(-1.0));
    }

    #[test]
    fn a_pad_that_leaves_lets_go_of_its_buttons() {
        let mut pads = Pads::default();
        let button = |button, pressed| PadEvent::Button { button, pressed };
        assert_eq!(pads.button(1, 0, true), Some((1, button(0, true))));
        assert_eq!(pads.button(1, 3, true), Some((1, button(3, true))));
        assert_eq!(pads.button(2, 0, true), Some((2, button(0, true))));
        assert_eq!(pads.leave(1), [(1, button(0, false)), (1, button(3, false))]);
        // Its release is not told again.
        assert_eq!(pads.button(1, 0, false), None);
        assert_eq!(pads.button(2, 0, false), Some((2, button(0, false))));
    }
}
