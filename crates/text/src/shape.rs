//! Characters become glyphs, a line at a time, in pieces no line break goes through.

use std::f32::consts::FRAC_PI_2;
use std::ops::Range;
use std::sync::Arc;

use glam::{Affine2, Vec2};
use harfrust::{ShapeOptions, UnicodeBuffer};
use skrifa::GlyphId;
use unicode_vo::{Orientation, char_orientation};

use crate::fonts::{Face, face_for};
use crate::markup::Marked;
use crate::{Direction, Text};

/// How far the upper side of a full character is above the baseline, as a share of its size.
pub(crate) const ABOVE: f32 = 0.88;
/// Where its middle is.
const MIDDLE: f32 = ABOVE - 0.5;
/// The size of ruby, as a share of that of the text.
const RUBY: f32 = 0.5;

pub(crate) struct Glyph {
    pub face: Arc<Face>,
    pub id: GlyphId,
    /// Takes the font's units, y up, to pixels, y down.
    pub place: Affine2,
}

/// Glyphs that stay together. Their origin is where they begin: on the baseline, or down the
/// page, in the middle of the line.
pub(crate) struct Piece {
    pub glyphs: Vec<Glyph>,
    pub advance: f32,
    /// The bytes of the line it is made of.
    pub range: Range<usize>,
    pub is_space: bool,
    /// Where characters of it begin: their byte in the line, and how far along.
    pub stops: Vec<(usize, f32)>,
}

impl Piece {
    /// Characters that became one glyph, or stand together, have equal shares of it.
    fn share_out(&mut self, line: &str) {
        let characters = line[self.range.clone()].char_indices().filter(|(_, c)| !joins(*c));
        let begins: Vec<usize> = characters.map(|(at, _)| self.range.start + at).collect();
        let step = self.advance / begins.len().max(1) as f32;
        self.stops = begins.into_iter().enumerate().map(|(n, at)| (at, n as f32 * step)).collect();
    }

    pub fn shift(&mut self, by: Vec2) {
        for glyph in &mut self.glyphs {
            glyph.place = Affine2::from_translation(by) * glyph.place;
        }
    }
}

/// How the characters of a run lie.
#[derive(Clone, Copy, PartialEq)]
enum Lie {
    /// In a line across the page.
    Across,
    /// Upright in a line down the page.
    Upright,
    /// Turned to the right.
    Turned,
    /// Together across a line down the page.
    Together,
}

pub(crate) struct Shaper<'a> {
    pub text: &'a Text,
    pub chain: &'a [Arc<Face>],
}

/// A point so far along a line.
pub(crate) fn along(direction: Direction, far: f32) -> Vec2 {
    match direction {
        Direction::Across => Vec2::new(far, 0.0),
        Direction::Down => Vec2::new(0.0, far),
    }
}

impl Shaper<'_> {
    /// The pieces of a line, one after the other, each at its own origin.
    pub fn line(&self, line: &Marked) -> Vec<Piece> {
        let size = self.text.size;
        let mut pieces = Vec::new();
        let mut at = 0;
        for (base, ruby) in &line.ruby {
            pieces.extend(self.run(&line.text, at..base.start, size));
            pieces.push(self.with_ruby(&line.text, base.clone(), ruby));
            at = base.end;
        }
        pieces.extend(self.run(&line.text, at..line.text.len(), size));
        for piece in &mut pieces {
            piece.advance += self.text.spacing * size;
        }
        pieces
    }

    fn with_ruby(&self, line: &str, base: Range<usize>, ruby: &str) -> Piece {
        let size = self.text.size;
        let direction = self.text.direction;
        let mut below = self.run(line, base.clone(), size);
        let mut beside = self.run(ruby, 0..ruby.len(), size * RUBY);
        let length = |pieces: &[Piece]| pieces.iter().map(|piece| piece.advance).sum::<f32>();
        let advance = length(&below).max(length(&beside));
        let off = match direction {
            Direction::Across => Vec2::new(0.0, -(ABOVE + (1.0 - ABOVE) * RUBY) * size),
            Direction::Down => Vec2::new((0.5 + RUBY * 0.5) * size, 0.0),
        };
        for piece in &mut beside {
            piece.shift(off);
        }
        let mut glyphs = Vec::new();
        let mut stops = Vec::new();
        let mut is_base = true;
        // Both take the whole length: what one lacks is around each of its characters
        for pieces in [&mut below, &mut beside] {
            let gap = (advance - length(pieces)) / pieces.len().max(1) as f32;
            let mut at = gap * 0.5;
            for mut piece in pieces.drain(..) {
                piece.shift(along(direction, at));
                if is_base {
                    stops.extend(piece.stops.iter().map(|(byte, far)| (*byte, at + far)));
                }
                at += piece.advance + gap;
                glyphs.extend(piece.glyphs);
            }
            is_base = false;
        }
        Piece { glyphs, advance, range: base, is_space: false, stops }
    }

    /// The pieces of a part of a line, in the order of the characters.
    fn run(&self, line: &str, range: Range<usize>, size: f32) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut open: Option<(Arc<Face>, Lie, Range<usize>)> = None;
        let mut close = |run: &mut Option<(Arc<Face>, Lie, Range<usize>)>| {
            if let Some((face, lie, range)) = run.take() {
                pieces.extend(shape(&face, line, range, lie, size));
            }
        };
        let mut together = Vec::new();
        if self.text.direction == Direction::Down {
            together = across_the_line(line, range.clone(), self.text.upright_digits);
        }
        for (n, c) in line[range.clone()].char_indices() {
            let at = range.start + n;
            let end = at + c.len_utf8();
            if let Some(group) = together.iter().find(|group| group.contains(&at)) {
                if group.start == at {
                    close(&mut open);
                    if let Some(face) = face_for(self.chain, c) {
                        open = Some((face, Lie::Together, group.clone()));
                        close(&mut open);
                    }
                }
                continue;
            }
            // What changes the character before stays with it
            if let Some((_, _, range)) = &mut open && joins(c) {
                range.end = end;
                continue;
            }
            let Some(face) = face_for(self.chain, c) else {
                continue;
            };
            let lie = match self.text.direction {
                Direction::Across => Lie::Across,
                Direction::Down => lie_down_the_page(&face, c),
            };
            match &mut open {
                Some((of, how, range)) if Arc::ptr_eq(of, &face) && *how == lie => range.end = end,
                _ => {
                    close(&mut open);
                    open = Some((face, lie, at..end));
                }
            }
        }
        close(&mut open);
        pieces
    }
}

/// Marks, selectors and joiners.
fn joins(c: char) -> bool {
    matches!(c,
        '\u{0300}'..='\u{036F}' | '\u{200C}'..='\u{200D}' | '\u{20D0}'..='\u{20FF}'
        | '\u{3099}'..='\u{309A}' | '\u{FE00}'..='\u{FE0F}' | '\u{1F3FB}'..='\u{1F3FF}'
        | '\u{E0100}'..='\u{E01EF}')
}

fn lie_down_the_page(face: &Face, c: char) -> Lie {
    match char_orientation(c) {
        Orientation::Upright | Orientation::TransformedOrUpright => Lie::Upright,
        Orientation::Rotated => Lie::Turned,
        // Upright if the font has a glyph for that
        Orientation::TransformedOrRotated => {
            let mut one = [0; 4];
            let shaped = glyphs_of(face, c.encode_utf8(&mut one), true);
            let own = shaped.glyph_infos().first().map(|info| GlyphId::new(info.glyph_id));
            if own == face.glyph(c) { Lie::Turned } else { Lie::Upright }
        }
    }
}

/// The numbers and marks that stand across a line down the page.
fn across_the_line(line: &str, range: Range<usize>, digits: u8) -> Vec<Range<usize>> {
    let bytes = line.as_bytes();
    let mut groups = Vec::new();
    let mut at = range.start;
    let is_mark = |b: u8| matches!(b, b'!' | b'?');
    while at < range.end {
        let kind: fn(u8) -> bool = match bytes[at] {
            b if b.is_ascii_digit() => |b| b.is_ascii_digit(),
            b'!' | b'?' => |b| matches!(b, b'!' | b'?'),
            _ => {
                at += 1;
                continue;
            }
        };
        let length = bytes[at..range.end].iter().take_while(|b| kind(**b)).count();
        let end = at + length;
        let most = if is_mark(bytes[at]) { 2 } else { usize::from(digits) };
        // Not a part of a word, a decimal or a date
        let before = at.checked_sub(1).map(|n| bytes[n]);
        let is_part = |b: Option<u8>| b.is_some_and(|b| b.is_ascii_graphic());
        if length <= most && !is_part(before) && !is_part(bytes.get(end).copied()) {
            groups.push(at..end);
        }
        at = end;
    }
    groups
}

fn glyphs_of(face: &Face, text: &str, down: bool) -> harfrust::GlyphBuffer {
    let mut buffer = UnicodeBuffer::new();
    buffer.push_str(text);
    buffer.guess_segment_properties();
    if down {
        buffer.set_direction(harfrust::Direction::TopToBottom);
    }
    if let Ok(language) = "ja".parse() {
        buffer.set_language(language);
    }
    let font = face.font();
    let shaper = face.shaper.shaper(&font).instance(Some(&face.instance)).build();
    shaper.shape(buffer, ShapeOptions::new())
}

fn shape(face: &Arc<Face>, line: &str, range: Range<usize>, lie: Lie, size: f32) -> Vec<Piece> {
    let text = &line[range.clone()];
    let shaped = glyphs_of(face, text, lie == Lie::Upright);
    let scale = size / face.units_per_em;
    let to_pixels = Affine2::from_scale(Vec2::new(scale, -scale))
        * Affine2::from_cols(Vec2::X, Vec2::new(face.lean, 1.0), Vec2::ZERO);
    let infos = shaped.glyph_infos();
    // From right to left the first character comes last: such a run is one piece
    let backwards = infos.windows(2).any(|pair| pair[1].cluster < pair[0].cluster);
    let mut pieces: Vec<Piece> = Vec::new();
    let mut cluster = None;
    for (info, position) in infos.iter().zip(shaped.glyph_positions()) {
        if pieces.is_empty() || cluster != Some(info.cluster) && !backwards {
            let start = if backwards { range.start } else { range.start + info.cluster as usize };
            if let Some(last) = pieces.last_mut() {
                last.range.end = start;
            }
            pieces.push(Piece { glyphs: Vec::new(), advance: 0.0, range: start..range.end, is_space: false, stops: Vec::new() });
            cluster = Some(info.cluster);
        }
        let Some(piece) = pieces.last_mut() else {
            continue;
        };
        let mut off = Vec2::new(position.x_offset as f32, -position.y_offset as f32) * scale;
        if lie == Lie::Upright && !face.is_vertical {
            off.y = 0.0;
        }
        let (at, advance) = match lie {
            Lie::Upright if face.is_vertical => {
                (Vec2::new(0.0, piece.advance), -position.y_advance as f32 * scale)
            }
            // As high as a full character, on the baseline that has
            Lie::Upright => (Vec2::new(0.0, ABOVE * size), size),
            _ => (Vec2::new(piece.advance, 0.0), position.x_advance as f32 * scale),
        };
        let mut place = Affine2::from_translation(at + off) * to_pixels;
        if lie == Lie::Turned {
            let turn = Affine2::from_angle_translation(FRAC_PI_2, Vec2::new(-MIDDLE * size, 0.0));
            place = turn * place;
        }
        piece.glyphs.push(Glyph { face: face.clone(), id: GlyphId::new(info.glyph_id), place });
        piece.advance = match lie {
            // Marks are on the character, not after it
            Lie::Upright if !face.is_vertical => advance,
            _ => piece.advance + advance,
        };
    }
    for piece in &mut pieces {
        piece.is_space = line[piece.range.clone()].chars().all(char::is_whitespace);
    }
    if lie == Lie::Together {
        pieces = vec![together(pieces, range, size)];
    }
    for piece in &mut pieces {
        piece.share_out(line);
    }
    pieces
}

/// One piece of a full character's size, across the middle of the line, of pieces beside each
/// other: made narrower if they are too wide.
fn together(pieces: Vec<Piece>, range: Range<usize>, size: f32) -> Piece {
    let wide: f32 = pieces.iter().map(|piece| piece.advance).sum();
    let narrow = (size / wide).min(1.0);
    let place = Affine2::from_scale_angle_translation(
        Vec2::new(narrow, 1.0),
        0.0,
        Vec2::new(-wide * narrow * 0.5, ABOVE * size),
    );
    let mut glyphs = Vec::new();
    let mut at = 0.0;
    for mut piece in pieces {
        piece.shift(Vec2::new(at, 0.0));
        at += piece.advance;
        glyphs.extend(piece.glyphs.into_iter().map(|glyph| Glyph { place: place * glyph.place, ..glyph }));
    }
    Piece { glyphs, advance: size, range, is_space: false, stops: Vec::new() }
}

#[cfg(test)]
mod tests {
    use super::across_the_line;

    #[test]
    fn short_numbers_and_marks_stand_across() {
        let groups = |line: &str| -> Vec<String> {
            let groups = across_the_line(line, 0..line.len(), 2);
            groups.into_iter().map(|range| line[range].to_string()).collect()
        };
        assert_eq!(groups("12月3日"), ["12", "3"]);
        assert_eq!(groups("2026年"), [""; 0]);
        assert_eq!(groups("え!?本当!!!"), ["!?"]);
        assert_eq!(groups("v2と3.5"), [""; 0]);
    }
}
