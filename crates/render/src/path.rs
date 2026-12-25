use std::sync::Arc;

use glam::Vec2;
use lyon_tessellation::geom::{CubicBezierSegment, Point};
use lyon_tessellation::path::{self, EndpointId};
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, LineCap, LineJoin,
    StrokeOptions, StrokeTessellator, StrokeVertex, VertexBuffers, VertexSource,
};

use crate::{Geometry, Mesh};

/// One step of a [`Path`], using up the next of its points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verb {
    /// Starts a part at a point.
    Move,
    /// A line to a point.
    Line,
    /// A curve by two control points to a third.
    Cubic,
    /// Joins the part's end to its start.
    Close,
}

impl Verb {
    /// How many points it uses.
    pub const fn points(self) -> usize {
        match self {
            Self::Move | Self::Line => 1,
            Self::Cubic => 3,
            Self::Close => 0,
        }
    }
}

/// Lines and curves, in one or more parts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    verbs: Vec<Verb>,
    points: Vec<Vec2>,
}

/// Where a point of the outline comes from: how much of which points of the
/// path.
type Source = [(u32, f32); 4];

/// A path's area cut into triangles once, to follow the path's points as they
/// move.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundFill {
    pub mesh: Arc<Mesh>,
    /// Per vertex: where its points begin in `shares`; and the end.
    starts: Vec<u32>,
    shares: Vec<(u32, f32)>,
}

impl BoundFill {
    /// The vertices for the path's points where they are now: as many as the
    /// path has, in its order.
    pub fn positions(&self, points: &[Vec2]) -> Vec<Vec2> {
        self.starts
            .windows(2)
            .map(|range| {
                self.shares[range[0] as usize..range[1] as usize]
                    .iter()
                    .map(|&(point, share)| points[point as usize] * share)
                    .sum()
            })
            .collect()
    }
}

/// How finely a path is cut into triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tessellation {
    /// How far the outline may be from the true curve. Cut again when the
    /// path is shown at twice the size.
    pub tolerance: f32,
    /// The longest piece of outline between two vertices; set it for shapes
    /// that will bend, since only vertices move.
    pub max_edge: Option<f32>,
}

impl Default for Tessellation {
    fn default() -> Self {
        Self {
            tolerance: 0.1,
            max_edge: None,
        }
    }
}

/// A line of some width along a path. Where a translucent stroke crosses
/// itself it is laid down twice; put it in a group to avoid that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stroke {
    pub width: f32,
    pub cap: LineCap,
    pub join: LineJoin,
}

impl Stroke {
    pub fn new(width: f32) -> Self {
        Self {
            width,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
        }
    }

    pub fn round(width: f32) -> Self {
        Self {
            width,
            cap: LineCap::Round,
            join: LineJoin::Round,
        }
    }
}

impl Path {
    pub fn new() -> Self {
        Self::default()
    }

    /// `None` unless the verbs use exactly these points and begin with a move.
    pub fn from_parts(verbs: Vec<Verb>, points: Vec<Vec2>) -> Option<Self> {
        let used: usize = verbs.iter().map(|v| v.points()).sum();
        let begins = matches!(verbs.first(), None | Some(Verb::Move));
        (begins && used == points.len()).then_some(Self { verbs, points })
    }

    pub fn verbs(&self) -> &[Verb] {
        &self.verbs
    }

    /// Every point, control points included, in the order they were given.
    pub fn points(&self) -> &[Vec2] {
        &self.points
    }

    pub fn points_mut(&mut self) -> &mut [Vec2] {
        &mut self.points
    }

    pub fn is_empty(&self) -> bool {
        self.verbs.is_empty()
    }

    /// Starts a part.
    pub fn move_to(&mut self, to: Vec2) -> &mut Self {
        self.push(Verb::Move, &[to])
    }

    pub fn line_to(&mut self, to: Vec2) -> &mut Self {
        self.push(Verb::Line, &[to])
    }

    pub fn cubic_to(&mut self, control1: Vec2, control2: Vec2, to: Vec2) -> &mut Self {
        self.push(Verb::Cubic, &[control1, control2, to])
    }

    /// Joins the part's end to its start.
    pub fn close(&mut self) -> &mut Self {
        self.push(Verb::Close, &[])
    }

    pub fn segment(&mut self, from: Vec2, to: Vec2) -> &mut Self {
        self.move_to(from).line_to(to)
    }

    pub fn polygon(&mut self, points: impl IntoIterator<Item = Vec2>) -> &mut Self {
        let mut points = points.into_iter();
        if let Some(first) = points.next() {
            self.move_to(first);
            for point in points {
                self.line_to(point);
            }
            self.close();
        }
        self
    }

    pub fn rect(&mut self, min: Vec2, max: Vec2) -> &mut Self {
        self.polygon([min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y)])
    }

    pub fn circle(&mut self, center: Vec2, radius: f32) -> &mut Self {
        // Control points at this distance make a cubic a quarter circle.
        const K: f32 = 0.552_284_8;
        let at = |x: f32, y: f32| center + Vec2::new(x, y) * radius;
        self.move_to(at(1.0, 0.0))
            .cubic_to(at(1.0, K), at(K, 1.0), at(0.0, 1.0))
            .cubic_to(at(-K, 1.0), at(-1.0, K), at(-1.0, 0.0))
            .cubic_to(at(-1.0, -K), at(-K, -1.0), at(0.0, -1.0))
            .cubic_to(at(K, -1.0), at(1.0, -K), at(1.0, 0.0))
            .close()
    }

    fn push(&mut self, verb: Verb, points: &[Vec2]) -> &mut Self {
        self.verbs.push(verb);
        self.points.extend_from_slice(points);
        self
    }

    /// The area inside.
    pub fn fill(&self, rule: FillRule, cut: Tessellation) -> Geometry {
        let bound = self.bind_fill(rule, cut);
        Geometry {
            positions: bound.positions(&self.points),
            mesh: bound.mesh,
        }
    }

    /// The area inside, to follow the path's points as they move.
    pub fn bind_fill(&self, rule: FillRule, cut: Tessellation) -> BoundFill {
        let options = FillOptions::default()
            .with_fill_rule(rule)
            .with_tolerance(cut.tolerance);
        let Outline { path, sources } = self.outline(cut);
        let source = |id: EndpointId| sources[id.0 as usize];
        let mut out = VertexBuffers::<Vec<(u32, f32)>, u32>::new();
        let done = FillTessellator::new().tessellate_with_ids(
            path.id_iter(),
            &path,
            None,
            &options,
            &mut BuffersBuilder::new(&mut out, |v: FillVertex| match v.sources().next() {
                Some(VertexSource::Endpoint { id }) => mix(source(id), source(id), 0.0),
                // Where the outline crosses itself.
                Some(VertexSource::Edge { from, to, t }) => mix(source(from), source(to), t),
                None => Vec::new(),
            }),
        );
        // Nothing if it has too many vertices for their numbers.
        if done.is_err() {
            return BoundFill::default();
        }
        let mut starts = vec![0];
        let mut shares = Vec::new();
        for vertex in out.vertices {
            shares.extend(vertex);
            starts.push(shares.len() as u32);
        }
        BoundFill {
            mesh: Arc::new(Mesh {
                uvs: Vec::new(),
                indices: out.indices,
            }),
            starts,
            shares,
        }
    }

    /// The line along it.
    pub fn stroke(&self, stroke: Stroke, cut: Tessellation) -> Geometry {
        let options = StrokeOptions::default()
            .with_line_width(stroke.width)
            .with_line_cap(stroke.cap)
            .with_line_join(stroke.join)
            .with_tolerance(cut.tolerance);
        let mut out = VertexBuffers::<Vec2, u32>::new();
        let done = StrokeTessellator::new().tessellate_path(
            &self.outline(cut).path,
            &options,
            &mut BuffersBuilder::new(&mut out, |v: StrokeVertex| {
                Vec2::from(v.position().to_array())
            }),
        );
        if done.is_err() {
            return Geometry::default();
        }
        Geometry {
            mesh: Arc::new(Mesh {
                uvs: Vec::new(),
                indices: out.indices,
            }),
            positions: out.vertices,
        }
    }

    /// The path in straight lines. Points that are no numbers are left out.
    fn outline(&self, cut: Tessellation) -> Outline {
        let mut out = OutlineBuilder {
            path: path::Path::builder(),
            sources: Vec::new(),
            max_edge: cut.max_edge.unwrap_or(f32::INFINITY).max(cut.tolerance),
            part: None,
            last: (Vec2::ZERO, [(0, 0.0); 4]),
        };
        let mut next = 0;
        for &verb in &self.verbs {
            let first = next;
            next += verb.points();
            let points = &self.points[first..next];
            if !points.iter().all(|p| p.is_finite()) {
                continue;
            }
            let at = |n: usize| (points[n], only((first + n) as u32));
            match verb {
                Verb::Move => out.begin(at(0)),
                Verb::Line => out.line(at(0)),
                Verb::Cubic => {
                    let from = out.start();
                    let curve = CubicBezierSegment {
                        from: to_point(from.0),
                        ctrl1: to_point(points[0]),
                        ctrl2: to_point(points[1]),
                        to: to_point(points[2]),
                    };
                    // The curve's start is a point of the path, or the origin
                    // if the path began with something that is no number.
                    let (start, start_share) = from.1[0];
                    curve.for_each_flattened_with_t(cut.tolerance, &mut |line, range| {
                        let count = out.pieces(line.length());
                        for n in 1..=count {
                            let part = n as f32 / count as f32;
                            let t = range.start + (range.end - range.start) * part;
                            let s = 1.0 - t;
                            let source = [
                                (start, s * s * s * start_share),
                                (first as u32, 3.0 * s * s * t),
                                (first as u32 + 1, 3.0 * s * t * t),
                                (first as u32 + 2, t * t * t),
                            ];
                            out.point((Vec2::from(curve.sample(t).to_array()), source));
                        }
                    });
                    out.last = at(2);
                }
                Verb::Close => out.end(true),
            }
        }
        out.end(false);
        Outline {
            path: out.path.build(),
            sources: out.sources,
        }
    }
}

type Sourced = (Vec2, Source);

fn only(point: u32) -> Source {
    [(point, 1.0), (point, 0.0), (point, 0.0), (point, 0.0)]
}

/// What lies between two points of the outline.
fn mix(from: Source, to: Source, t: f32) -> Vec<(u32, f32)> {
    let mut shares: Vec<(u32, f32)> = Vec::with_capacity(4);
    for (source, part) in [(from, 1.0 - t), (to, t)] {
        for (point, share) in source {
            if share * part != 0.0 {
                match shares.iter_mut().find(|(p, _)| *p == point) {
                    Some((_, sum)) => *sum += share * part,
                    None => shares.push((point, share * part)),
                }
            }
        }
    }
    shares
}

/// A path in straight lines, with the source of each point by its number.
struct Outline {
    path: path::Path,
    sources: Vec<Source>,
}

struct OutlineBuilder {
    path: path::path::Builder,
    sources: Vec<Source>,
    max_edge: f32,
    /// Where the open part started.
    part: Option<Sourced>,
    last: Sourced,
}

impl OutlineBuilder {
    fn record(&mut self, id: EndpointId, source: Source) {
        self.sources.resize(id.0 as usize + 1, source);
    }

    fn begin(&mut self, at: Sourced) {
        self.end(false);
        let id = self.path.begin(to_point(at.0));
        self.record(id, at.1);
        self.part = Some(at);
        self.last = at;
    }

    /// Where the next line or curve starts. After a close, that is where the
    /// closed part did.
    fn start(&mut self) -> Sourced {
        if self.part.is_none() {
            self.begin(self.last);
        }
        self.last
    }

    fn pieces(&self, length: f32) -> u32 {
        (length / self.max_edge).ceil().max(1.0) as u32
    }

    fn point(&mut self, at: Sourced) {
        let id = self.path.line_to(to_point(at.0));
        self.record(id, at.1);
        self.last = at;
    }

    /// A line between points of the path, in pieces no longer than allowed.
    fn line(&mut self, to: Sourced) {
        let from = self.start();
        let count = self.pieces(from.0.distance(to.0));
        for n in 1..count {
            let t = n as f32 / count as f32;
            let ((a, a_share), (b, b_share)) = (from.1[0], to.1[0]);
            let source = [
                (a, a_share * (1.0 - t)),
                (b, b_share * t),
                (0, 0.0),
                (0, 0.0),
            ];
            self.point((from.0.lerp(to.0, t), source));
        }
        self.point(to);
    }

    fn end(&mut self, close: bool) {
        let Some(start) = self.part else { return };
        if close && self.last.0 != start.0 && self.max_edge.is_finite() {
            self.line(start);
        }
        self.path.end(close);
        self.part = None;
        if close {
            self.last = start;
        }
    }
}

fn to_point(p: Vec2) -> Point<f32> {
    Point::new(p.x, p.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(g: &Geometry) -> f32 {
        let (triangles, _) = g.mesh.indices.as_chunks::<3>();
        let twice: f32 = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| g.positions[i as usize]);
                (b - a).perp_dot(c - a).abs()
            })
            .sum();
        twice / 2.0
    }

    #[test]
    fn fills_cover_their_area() {
        let cut = Tessellation::default();
        let mut path = Path::new();
        path.circle(Vec2::splat(50.0), 40.0);
        let circle = area(&path.fill(FillRule::NonZero, cut));
        assert!(
            (circle - 1600.0 * std::f32::consts::PI).abs() < 15.0,
            "{circle}"
        );
        // A hole, by the rule.
        path.circle(Vec2::splat(50.0), 20.0);
        let ring = area(&path.fill(FillRule::EvenOdd, cut));
        assert!(
            (ring - 1200.0 * std::f32::consts::PI).abs() < 25.0,
            "{ring}"
        );
        assert!(area(&path.fill(FillRule::NonZero, cut)) > ring * 1.2);
    }

    #[test]
    fn strokes_have_their_width() {
        let mut path = Path::new();
        path.segment(Vec2::ZERO, Vec2::new(100.0, 0.0));
        let line = path.stroke(Stroke::new(3.0), Tessellation::default());
        assert!((area(&line) - 300.0).abs() < 1e-3);
    }

    #[test]
    fn long_edges_are_divided_to_bend() {
        let mut path = Path::new();
        path.rect(Vec2::ZERO, Vec2::new(100.0, 10.0));
        let cut = Tessellation {
            max_edge: Some(5.0),
            ..Default::default()
        };
        let rect = path.fill(FillRule::NonZero, cut);
        assert_eq!(rect.positions.len(), 44);
        assert!((area(&rect) - 1000.0).abs() < 1e-2);
    }

    #[test]
    fn a_bound_fill_follows_the_points() {
        // Crosses itself, so some vertices are no points of the outline.
        let mut path = Path::new();
        path.move_to(Vec2::new(0.0, 0.0))
            .cubic_to(
                Vec2::new(90.0, 5.0),
                Vec2::new(90.0, 80.0),
                Vec2::new(10.0, 60.0),
            )
            .line_to(Vec2::new(80.0, -10.0))
            .close();
        for max_edge in [None, Some(3.0)] {
            let cut = Tessellation {
                tolerance: 0.01,
                max_edge,
            };
            let rule = FillRule::NonZero;
            let bound = path.bind_fill(rule, cut);
            let turn = glam::Affine2::from_scale_angle_translation(
                Vec2::new(2.0, 0.5),
                0.7,
                Vec2::new(-5.0, 9.0),
            );
            let moved: Vec<_> = path
                .points()
                .iter()
                .map(|p| turn.transform_point2(*p))
                .collect();
            let there = bound.positions(&moved);
            for (rest, moved) in bound.positions(path.points()).iter().zip(&there) {
                assert!(turn.transform_point2(*rest).distance(*moved) < 1e-3);
            }
            // Pulling a control point gives the area of the new curve, as long
            // as the outline does not cross itself.
            let mut simple = Path::new();
            simple
                .move_to(Vec2::ZERO)
                .cubic_to(
                    Vec2::new(90.0, 5.0),
                    Vec2::new(90.0, 80.0),
                    Vec2::new(10.0, 60.0),
                )
                .close();
            let bound = simple.bind_fill(rule, cut);
            let mut pulled = simple.clone();
            pulled.points_mut()[1].x += 25.0;
            let follows = Geometry {
                positions: bound.positions(pulled.points()),
                mesh: Arc::clone(&bound.mesh),
            };
            let anew = area(&pulled.fill(rule, cut));
            assert!((area(&follows) - anew).abs() < anew * 0.01);
        }
    }

    #[test]
    fn odd_paths_are_harmless() {
        let cut = Tessellation::default();
        let mut path = Path::new();
        assert!(path.fill(FillRule::NonZero, cut).positions.is_empty());
        path.close().line_to(Vec2::ONE).move_to(Vec2::NAN).close();
        path.cubic_to(Vec2::NAN, Vec2::ONE, Vec2::ONE)
            .move_to(Vec2::ONE);
        assert_eq!(area(&path.fill(FillRule::NonZero, cut)), 0.0);
        path.stroke(Stroke::round(2.0), cut);
    }
}
