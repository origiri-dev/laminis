use std::collections::HashSet;
use std::ops::Range;

use glam::{Affine2, Vec2};
use laminis_color::PixelFormat;
use laminis_render::{FillRule, Paint, Path, Samples, Target, Tessellation};
use skrifa::MetadataProvider;
use skrifa::instance::Size;
use skrifa::outline::{DrawSettings, OutlinePen};
use unicode_linebreak::linebreaks;

use crate::fonts::chain;
use crate::markup::{Marked, parse};
use crate::shape::{ABOVE, Glyph, Piece, Shaper, along};
use crate::{Align, Direction, Text};

/// Where text is, in pixels, y down. Its origin stays where it is while more is written: the
/// upper left corner of the first line, or down the page the upper right one; where lines are
/// aligned to their middle or end, that of the first line.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Around the lines and all that is drawn, and as far as lines may be long.
    pub min: Vec2,
    pub max: Vec2,
    outline: Path,
    color: [f32; 4],
    size: f32,
    direction: Direction,
    lines: Vec<Line>,
}

/// Where the characters of a line are.
#[derive(Clone, Debug)]
struct Line {
    /// Where it begins, on its upper side; down the page, on its right one.
    start: Vec2,
    /// The bytes of the text its characters begin at, and how far along they are. The last is
    /// the end of the line.
    stops: Vec<(usize, f32)>,
}

/// A place between two characters. Where a line was broken, one byte has two: at the end of a
/// line, and at the start of the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place {
    pub byte: usize,
    pub is_line_end: bool,
}

/// Text as pixels stored in some format, premultiplied, row by row.
pub struct Picture {
    pub size: [u32; 2],
    pub bytes: Vec<u8>,
}

/// More pixels are not made for sharper edges.
const MOST_PIXELS: f32 = 4096.0 * 4096.0;

impl Layout {
    pub fn new(text: &Text) -> Self {
        Self::with_marks(text, None)
    }

    /// The same, but the paragraph that has the byte `marked` shows its marks for ruby as they are
    /// written, to be changed.
    pub fn with_marks(text: &Text, marked: Option<usize>) -> Self {
        let chain = chain(&text.family, text.weight, text.italic);
        let shaper = Shaper { text, chain: &chain };
        let mut lines = Vec::new();
        let mut from = 0;
        for paragraph in text.content.split('\n') {
            let to = from + paragraph.len();
            let is_marked = marked.is_some_and(|byte| (from..=to).contains(&byte));
            let line = match paragraph.trim_end_matches('\r') {
                line if is_marked => Marked::plain(line),
                line => parse(line),
            };
            let mut broken = broken(shaper.line(&line), &line.text, text).into_iter().peekable();
            while let Some(pieces) = broken.next() {
                let next = broken.peek().and_then(|next| next.first());
                let end = next.map_or(line.text.len(), |next| next.range.start);
                let mut stops = Vec::new();
                let mut at = 0.0;
                for piece in &pieces {
                    let of = |(byte, far): &(usize, f32)| (from + line.place(*byte), at + far);
                    stops.extend(piece.stops.iter().map(of));
                    at += piece.advance;
                }
                stops.push((from + line.place(end), at));
                lines.push((pieces, stops));
            }
            from = to + 1;
        }

        let size = text.size;
        let mut outline = Outline::default();
        let (mut min, mut max) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
        let mut set = Vec::with_capacity(lines.len());
        for (n, (line, stops)) in lines.into_iter().enumerate() {
            let mut line = line;
            // Spaces at the end count for nothing
            let kept = line.iter().rposition(|piece| !piece.is_space).map_or(0, |last| last + 1);
            let mut length: f32 = line[..kept].iter().map(|piece| piece.advance).sum();
            if kept > 0 {
                length -= text.spacing * size;
            }
            let from = match text.align {
                Align::Start => 0.0,
                Align::Middle => -length * 0.5,
                Align::End => -length,
            };
            let across = n as f32 * text.line_height * size;
            // The origin of the pieces, and the box of the line
            let (origin, corner, extent) = match text.direction {
                Direction::Across => (
                    Vec2::new(from, across + ABOVE * size),
                    Vec2::new(from, across),
                    Vec2::new(length, size),
                ),
                Direction::Down => (
                    Vec2::new(-across - size * 0.5, from),
                    Vec2::new(-across - size, from),
                    Vec2::new(size, length),
                ),
            };
            (min, max) = (min.min(corner), max.max(corner + extent));
            let start = match text.direction {
                Direction::Across => corner,
                Direction::Down => corner + Vec2::new(size, 0.0),
            };
            set.push(Line { start, stops });
            let mut at = 0.0;
            for piece in &mut line {
                piece.shift(origin + along(text.direction, at));
                at += piece.advance;
                for glyph in &piece.glyphs {
                    outline.add(glyph);
                }
            }
        }
        // Lines that may be so long have a box as long, however short they are
        if let Some(longest) = text.line_length {
            let from = match text.align {
                Align::Start => 0.0,
                Align::Middle => -longest * 0.5,
                Align::End => -longest,
            };
            match text.direction {
                Direction::Across => (min.x, max.x) = (min.x.min(from), max.x.max(from + longest)),
                Direction::Down => (min.y, max.y) = (min.y.min(from), max.y.max(from + longest)),
            }
        }
        for point in outline.path.points() {
            (min, max) = (min.min(*point), max.max(*point));
        }
        Self {
            min: min.floor() - 1.0,
            max: max.ceil() + 1.0,
            outline: outline.path,
            color: text.color,
            size,
            direction: text.direction,
            lines: set,
        }
    }

    /// Which line a place is in, and which of its stops it is.
    fn find(&self, place: Place) -> (usize, usize) {
        let has = |line: &Line| {
            let ends = line.stops.first().zip(line.stops.last());
            ends.is_some_and(|(first, last)| (first.0..=last.0).contains(&place.byte))
        };
        let n = match place.is_line_end {
            true => self.lines.iter().position(has),
            false => self.lines.iter().rposition(has),
        };
        let n = n.unwrap_or(self.lines.len() - 1);
        let stop = self.lines[n].stops.partition_point(|(byte, _)| *byte <= place.byte);
        (n, stop.saturating_sub(1))
    }

    /// The place of a stop of a line.
    fn place(&self, line: usize, stop: usize) -> Place {
        let byte = self.lines[line].stops[stop].0;
        let is_last = stop + 1 == self.lines[line].stops.len();
        let goes_on = self.lines.get(line + 1).is_some_and(|next| next.stops[0].0 == byte);
        Place { byte, is_line_end: is_last && goes_on }
    }

    fn nearest(&self, line: usize, far: f32) -> Place {
        let stops = self.lines[line].stops.iter().enumerate();
        let nearest = stops.min_by(|(_, a), (_, b)| (a.1 - far).abs().total_cmp(&(b.1 - far).abs()));
        self.place(line, nearest.map_or(0, |(stop, _)| stop))
    }

    fn across_line(&self) -> Vec2 {
        match self.direction {
            Direction::Across => Vec2::new(0.0, self.size),
            Direction::Down => Vec2::new(-self.size, 0.0),
        }
    }

    /// The ends of a caret at a place: across its line, the upper or right one first.
    pub fn caret(&self, place: Place) -> [Vec2; 2] {
        let (line, stop) = self.find(place);
        let line = &self.lines[line];
        let at = line.start + along(self.direction, line.stops[stop].1);
        [at, at + self.across_line()]
    }

    /// The place nearest to a point.
    pub fn place_at(&self, point: Vec2) -> Place {
        let away = |line: &Line| {
            let off = (point - line.start - self.across_line() * 0.5).abs();
            match self.direction {
                Direction::Across => off.y,
                Direction::Down => off.x,
            }
        };
        let lines = self.lines.iter().enumerate();
        let nearest = lines.min_by(|(_, a), (_, b)| away(a).total_cmp(&away(b)));
        let line = nearest.map_or(0, |(line, _)| line);
        let off = point - self.lines[line].start;
        self.nearest(line, if self.direction == Direction::Across { off.x } else { off.y })
    }

    /// The place `by` lines on, as far along; at the first or last line, the start or end of all.
    pub fn line_on(&self, place: Place, by: isize) -> Place {
        let (line, stop) = self.find(place);
        match line.checked_add_signed(by) {
            Some(to) if to < self.lines.len() => self.nearest(to, self.lines[line].stops[stop].1),
            Some(_) => self.place(self.lines.len() - 1, self.lines[self.lines.len() - 1].stops.len() - 1),
            None => self.place(0, 0),
        }
    }

    pub fn line_start(&self, place: Place) -> Place {
        self.place(self.find(place).0, 0)
    }

    pub fn line_end(&self, place: Place) -> Place {
        let line = self.find(place).0;
        self.place(line, self.lines[line].stops.len() - 1)
    }

    /// The boxes around the characters between two bytes, one for each line: its corner and its
    /// opposite one.
    pub fn boxes(&self, bytes: Range<usize>) -> Vec<[Vec2; 2]> {
        let mut boxes = Vec::new();
        for line in &self.lines {
            let far = |byte: usize| {
                let stop = line.stops.partition_point(|(at, _)| *at < byte);
                line.stops.get(stop).or(line.stops.last()).map_or(0.0, |(_, far)| *far)
            };
            let (from, to) = (far(bytes.start), far(bytes.end));
            if to > from {
                let [from, to] = [from, to].map(|far| line.start + along(self.direction, far));
                boxes.push([from, to + self.across_line()]);
            }
        }
        boxes
    }

    pub fn size(&self) -> Vec2 {
        self.max - self.min
    }

    /// Whether there is nothing to see.
    pub fn is_empty(&self) -> bool {
        self.outline.is_empty()
    }

    /// Draws all of it with `density` pixels for each of its own, or as many as can be: no side
    /// is longer than `largest`.
    pub fn draw(&self, density: f32, largest: u32, format: PixelFormat) -> Picture {
        let own = self.size();
        let density = density
            .min((MOST_PIXELS / (own.x * own.y)).sqrt())
            .min(largest as f32 / own.max_element());
        let size = (own * density).ceil().clamp(Vec2::ONE, Vec2::splat(largest as f32));
        let mut path = self.outline.clone();
        for point in path.points_mut() {
            *point = (*point - self.min) * size / own;
        }
        let geometry = path.fill(FillRule::NonZero, Tessellation::default());
        let [width, height] = [size.x as u32, size.y as u32];
        let mut bytes = vec![0; width as usize * height as usize * format.bytes_per_pixel()];
        let items = [geometry.item(Paint::Color(self.color), Affine2::IDENTITY)];
        let target = Target { pixels: &mut bytes, width, height, format };
        laminis_render::render(&items, [0.0; 4], Samples::X8, target);
        Picture { size: [width, height], bytes }
    }
}

/// Lines no longer than the text allows, of the pieces of one.
fn broken(pieces: Vec<Piece>, line: &str, text: &Text) -> Vec<Vec<Piece>> {
    let Some(longest) = text.line_length else {
        return vec![pieces];
    };
    let breaks: HashSet<usize> = linebreaks(line).map(|(at, _)| at).collect();
    let mut lines = Vec::new();
    let mut open: Vec<Piece> = Vec::new();
    for piece in pieces {
        let length: f32 = open.iter().map(|piece| piece.advance).sum();
        let too_long = length + piece.advance - text.spacing * text.size > longest + 0.01;
        if too_long && !piece.is_space && !open.is_empty() {
            // Before this piece or the last one that may begin a line; if none may, here
            let may = |piece: &Piece| breaks.contains(&piece.range.start);
            let at = if may(&piece) {
                open.len()
            } else {
                (1..open.len()).rev().find(|&n| may(&open[n])).unwrap_or(open.len())
            };
            let next = open.split_off(at);
            lines.push(std::mem::replace(&mut open, next));
        }
        open.push(piece);
    }
    lines.push(open);
    lines
}

#[derive(Default)]
struct Outline {
    path: Path,
    place: Affine2,
    last: Vec2,
}

impl Outline {
    fn add(&mut self, glyph: &Glyph) {
        self.place = glyph.place;
        if let Some(outline) = glyph.face.font().outline_glyphs().get(glyph.id) {
            let settings = DrawSettings::unhinted(Size::unscaled(), glyph.face.instance.coords());
            let _ = outline.draw(settings, self);
        }
    }

    fn at(&self, x: f32, y: f32) -> Vec2 {
        self.place.transform_point2(Vec2::new(x, y))
    }
}

impl OutlinePen for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.last = self.at(x, y);
        self.path.move_to(self.last);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.last = self.at(x, y);
        self.path.line_to(self.last);
    }

    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let (from, control, to) = (self.last, self.at(cx, cy), self.at(x, y));
        self.last = to;
        self.path.cubic_to(from.lerp(control, 2.0 / 3.0), to.lerp(control, 2.0 / 3.0), to);
    }

    fn curve_to(&mut self, ax: f32, ay: f32, bx: f32, by: f32, x: f32, y: f32) {
        let (a, b) = (self.at(ax, ay), self.at(bx, by));
        self.last = self.at(x, y);
        self.path.cubic_to(a, b, self.last);
    }

    fn close(&mut self) {
        self.path.close();
    }
}
