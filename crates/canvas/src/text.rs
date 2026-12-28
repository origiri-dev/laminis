//! Text layers: what is written, set into lines.

use glam::{Affine2, Vec2};
use laminis_text::{Direction, Layout, Text};

use crate::canvas::Canvas;
use crate::image::Placement;
use crate::layer::{LayerKind, effective_visibility, is_effectively_locked};

/// Text and where its glyphs are.
#[derive(Debug)]
pub struct SetText {
    text: Text,
    layout: Layout,
    /// It is written on, and shown a little differently for that: the paragraph whose marks are
    /// shown, and what is composed where.
    written_on: Option<(usize, Option<(usize, String)>)>,
}

/// Where text is written on: there, the marks for ruby are shown as they are, and what the input
/// method composes stands between the characters though it is not yet part of the text.
#[derive(Clone, Copy, Debug)]
pub struct Writing<'a> {
    pub byte: usize,
    pub composed: &'a str,
}

impl Writing<'_> {
    /// What the looks of the text depend on.
    fn looks(&self, text: &Text) -> (usize, Option<(usize, String)>) {
        let paragraph = text.content[..self.byte].matches('\n').count();
        let composed = (!self.composed.is_empty()).then(|| (self.byte, self.composed.to_string()));
        (paragraph, composed)
    }
}

impl PartialEq for SetText {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text && self.written_on == other.written_on
    }
}

impl SetText {
    pub fn new(text: Text) -> Self {
        Self { layout: Layout::new(&text), text, written_on: None }
    }

    fn while_written(text: Text, writing: Writing) -> Self {
        let written_on = Some(writing.looks(&text));
        let mut shown = text.clone();
        shown.content.insert_str(writing.byte, writing.composed);
        Self { layout: Layout::with_marks(&shown, Some(writing.byte)), text, written_on }
    }

    /// Where its characters are, with those that are being composed.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Takes the points of the layout to the canvas.
    pub fn onto_canvas(&self, placement: &Placement) -> Affine2 {
        placement.onto_canvas(self.size()) * Affine2::from_translation(-self.layout.min)
    }

    pub fn text(&self) -> &Text {
        &self.text
    }

    pub fn size(&self) -> Vec2 {
        self.layout.size()
    }

    /// Where on the canvas the origin of its lines is.
    pub fn origin(&self, placement: &Placement) -> Vec2 {
        self.onto_canvas(placement).translation.into()
    }

    /// Like `placement`, but with the origin of the lines somewhere: that stays while the text and
    /// with it its box changes.
    pub fn placed(&self, origin: Vec2, placement: Placement) -> Placement {
        let away = self.origin(&placement) - placement.center;
        Placement { center: origin - away, ..placement }
    }

    /// Text in the size that `placement` makes it, and where that is; `None` if it is not made
    /// larger or smaller, or not evenly.
    pub(crate) fn sized(&self, placement: &Placement) -> Option<(Self, Placement)> {
        let scale = placement.scale.abs();
        let is_even = (scale.x - scale.y).abs() <= scale.x * 1e-3;
        if !is_even || (scale.x - 1.0).abs() < 1e-4 || scale.x <= 0.0 {
            return None;
        }
        let text = Self::new(Text {
            size: self.text.size * scale.x,
            line_length: self.text.line_length.map(|length| length * scale.x),
            ..self.text.clone()
        });
        let own = Placement { scale: placement.scale.signum(), ..*placement };
        let placement = text.placed(self.origin(placement), own);
        Some((text, placement))
    }

    /// Where it is if the point `share` of its box, from (0, 0) to (1, 1), is at `point`.
    fn held_at(&self, share: Vec2, point: Vec2, placement: Placement) -> Placement {
        let away = placement.frame(self.size()).transform_point2(share) - placement.center;
        Placement { center: point - away, ..placement }
    }
}

impl Canvas {
    /// Adds a layer of text, whose first character is where `at` is.
    pub fn add_text_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        text: Text,
        at: Vec2,
    ) -> u32 {
        let half = text.size * 0.5;
        let origin = match text.direction {
            Direction::Across => at - Vec2::new(0.0, half),
            Direction::Down => at + Vec2::new(half, 0.0),
        };
        let text = SetText::new(text);
        let placement = text.placed(origin.round(), Placement::default());
        self.add_made_layer(device, queue, name, LayerKind::Text { text: text.into(), placement })
    }

    /// Writes something else on a text layer, or the same in another way. What `continues` the
    /// last change, as while it is typed, is one undo step with it.
    pub fn set_text(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        text: Text,
        continues: bool,
    ) -> bool {
        self.change_text(device, queue, index, text, continues, |old, text, placement| {
            text.placed(old.origin(&placement), placement)
        })
    }

    /// Shows a text layer as it is while it is written on, or as it is otherwise. Nothing of the
    /// document changes. Before a step that changes the text, it has to be shown as otherwise.
    pub fn show_writing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        writing: Option<Writing>,
    ) -> bool {
        let Some(LayerKind::Text { text: old, placement }) = self.layers.get(index).map(|l| &l.kind) else {
            return false;
        };
        let text = &old.text;
        // Without marks and composed characters it looks the same
        let differs = |w: &Writing| !w.composed.is_empty() || text.content.contains(['《', '｜']);
        let writing = writing.filter(|w| text.content.is_char_boundary(w.byte) && differs(w));
        // Nor does it on every place of a paragraph
        if writing.map(|w| w.looks(text)) == old.written_on {
            return false;
        }
        let shown = match writing {
            Some(writing) => SetText::while_written(text.clone(), writing),
            None => SetText::new(text.clone()),
        };
        let placement = shown.placed(old.origin(placement), *placement);
        let kind = LayerKind::Text { text: shown.into(), placement };
        let tiles = self.made_tiles(device, queue, &kind, self.size()).unwrap_or_default();
        let layer = &mut self.layers[index];
        layer.kind = kind;
        std::mem::replace(&mut layer.tiles, tiles).clear_into_pool(&mut self.tile_pool);
        self.mark_all_occupied_dirty();
        true
    }

    /// Lets the lines of a text layer be `length` pixels long. The point `share` of its box, from
    /// (0, 0) to (1, 1), stays at `point`.
    pub fn set_line_length(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        length: f32,
        (share, point): (Vec2, Vec2),
        continues: bool,
    ) -> bool {
        let Some(LayerKind::Text { text, .. }) = self.layers.get(index).map(|l| &l.kind) else {
            return false;
        };
        let text = Text { line_length: Some(length.max(1.0)), ..text.text.clone() };
        self.change_text(device, queue, index, text, continues, |_, text, placement| {
            text.held_at(share, point, placement)
        })
    }

    fn change_text(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
        text: Text,
        continues: bool,
        place: impl FnOnce(&SetText, &SetText, Placement) -> Placement,
    ) -> bool {
        let Some(LayerKind::Text { text: old, placement }) = self.layers.get(index).map(|l| &l.kind) else {
            return false;
        };
        if old.text == text || self.is_transforming() || is_effectively_locked(&self.layers, index) {
            return false;
        }
        let text = SetText::new(text);
        let placement = place(old, &text, *placement);
        self.remake(device, queue, index, LayerKind::Text { text: text.into(), placement }, continues);
        true
    }

    /// The uppermost text at a point of the canvas that can be seen and changed.
    pub fn text_layer_at(&self, at: Vec2) -> Option<usize> {
        self.layer_at(at, |kind| matches!(kind, LayerKind::Text { .. }))
    }

    /// The uppermost image or text there.
    pub fn object_at(&self, at: Vec2) -> Option<usize> {
        self.layer_at(at, |_| true)
    }

    fn layer_at(&self, at: Vec2, is_meant: impl Fn(&LayerKind) -> bool) -> Option<usize> {
        (0..self.layers.len()).rev().find(|&index| {
            is_meant(&self.layers[index].kind)
                && self.object_frame(index).is_some_and(|frame| {
                    let at = frame.inverse().transform_point2(at);
                    at.cmpge(Vec2::ZERO).all() && at.cmple(Vec2::ONE).all()
                })
        })
    }

    /// The box around the image or text of a layer, if that can be seen and changed: takes the
    /// unit square to where it is on the canvas.
    pub fn object_frame(&self, index: usize) -> Option<Affine2> {
        let kind = &self.layers.get(index)?.kind;
        let frame = kind.placement()?.frame(kind.own_size()?);
        let is_there = frame.matrix2.determinant() != 0.0
            && effective_visibility(&self.layers, index)
            && !is_effectively_locked(&self.layers, index);
        is_there.then_some(frame)
    }
}
