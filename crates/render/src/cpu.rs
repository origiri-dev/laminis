use std::sync::{Arc, LazyLock};

use glam::{Vec2, Vec4};
use laminis_color::{BlendMode, BlendSpace, PixelFormat, Precision, composite, srgb_to_linear};

use crate::{Clip, Image, Item, Paint, Samples};

/// Where to draw: premultiplied pixels stored as `format` says, row by row
/// without gaps.
pub struct Target<'a> {
    pub pixels: &'a mut [u8],
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

/// Rows drawn at a time: samples are only kept for these.
const BAND: u32 = 32;

/// Positions are rounded to 1/256 pixel, as GPUs do, so that triangles
/// sharing an edge agree exactly about it.
const SUBPIXEL: i64 = 256;

/// Draws `items` over `background`, a straight sRGB color, replacing what the
/// target held.
pub fn render(items: &[Item<'_>], background: [f32; 4], samples: Samples, target: Target<'_>) {
    let Target {
        pixels,
        width,
        height,
        format,
    } = target;
    let row = width as usize * format.bytes_per_pixel();
    assert_eq!(pixels.len(), row * height as usize);
    if pixels.is_empty() {
        return;
    }
    let nodes = prepare(items, format.blend_space, width, height);
    let background = Vec4::from_array(format.blend_space.enter(background));
    let points = samples.positions();
    let mut layer = Vec::new();
    for (band, pixels) in pixels.chunks_mut(row * BAND as usize).enumerate() {
        let band = Band {
            width,
            top: band as u32 * BAND,
            rows: (pixels.len() / row) as u32,
            points,
            clamp: format.precision == Precision::U8,
        };
        layer.clear();
        layer.resize(band.pixels() * points.len(), background);
        band.draw(&nodes, &mut layer);
        let resolved: Vec<_> = band.resolve(&layer).iter().map(|c| c.to_array()).collect();
        pixels.copy_from_slice(&format.encode(&resolved));
    }
}

/// An item with everything that is the same for all bands.
struct Node<'a> {
    shape: Shape<'a>,
    opacity: f32,
    blend: BlendMode,
    clip: Option<Arc<Mask<'a>>>,
    /// The rows it touches.
    top: u32,
    bottom: u32,
}

enum Shape<'a> {
    Color(Vec<Triangle>, Vec4),
    Image(Vec<Triangle>, &'a Image),
    Group(Vec<Node<'a>>),
}

struct Mask<'a> {
    nodes: Vec<Node<'a>>,
    invert: bool,
}

/// Coordinates in 1/[`SUBPIXEL`] pixel, wound clockwise on screen.
struct Triangle {
    corners: [[i64; 2]; 3],
    uvs: [Vec2; 3],
    area: f32,
    level: usize,
    /// The pixels it may touch: left, top, right, bottom (exclusive).
    bounds: [u32; 4],
}

fn prepare<'a>(items: &[Item<'a>], space: BlendSpace, width: u32, height: u32) -> Vec<Node<'a>> {
    let mut last: Option<(&Arc<Clip<'a>>, Arc<Mask<'a>>)> = None;
    let mut nodes = Vec::with_capacity(items.len());
    for item in items {
        let style = item.style();
        let shape = match item {
            Item::Mesh {
                mesh,
                positions,
                paint,
                transform,
                ..
            } => {
                let corners: Vec<_> = positions
                    .iter()
                    .map(|p| snap(transform.transform_point2(*p)))
                    .collect();
                let image = match paint {
                    Paint::Color(_) => None,
                    Paint::Image(image) => {
                        assert_eq!(image.space(), space, "the image is for this blend space");
                        Some(&***image)
                    }
                };
                let (triangles, _) = mesh.indices.as_chunks::<3>();
                let triangles = triangles
                    .iter()
                    .filter_map(|t| {
                        let t = t.map(|i| i as usize);
                        let uvs = match image {
                            Some(_) => t.map(|i| mesh.uvs[i]),
                            None => [Vec2::ZERO; 3],
                        };
                        let [a, b, c] = t.map(|i| corners[i]);
                        Triangle::new([a?, b?, c?], uvs, image, [width, height])
                    })
                    .collect();
                match paint {
                    Paint::Color(color) => {
                        Shape::Color(triangles, Vec4::from_array(space.enter(*color)))
                    }
                    Paint::Image(image) => Shape::Image(triangles, image),
                }
            }
            Item::Group { items, .. } => Shape::Group(prepare(items, space, width, height)),
        };
        let rows = |all: &mut dyn Iterator<Item = [u32; 2]>| {
            all.fold([u32::MAX, 0], |a, b| [a[0].min(b[0]), a[1].max(b[1])])
        };
        let [top, bottom] = match &shape {
            Shape::Color(t, _) | Shape::Image(t, _) => {
                rows(&mut t.iter().map(|t| [t.bounds[1], t.bounds[3]]))
            }
            Shape::Group(nodes) => rows(&mut nodes.iter().map(|n| [n.top, n.bottom])),
        };
        if top >= bottom || style.opacity <= 0.0 {
            continue;
        }
        let clip = style.clip.as_ref().map(|clip| match &last {
            Some((of, mask)) if Arc::ptr_eq(of, clip) => Arc::clone(mask),
            _ => {
                let mask = Arc::new(Mask {
                    nodes: prepare(&clip.masks, space, width, height),
                    invert: clip.invert,
                });
                last = Some((clip, Arc::clone(&mask)));
                mask
            }
        });
        nodes.push(Node {
            shape,
            opacity: style.opacity.min(1.0),
            blend: style.blend,
            clip,
            top,
            bottom,
        });
    }
    nodes
}

/// `None` for points that are no numbers or absurdly far away.
fn snap(p: Vec2) -> Option<[i64; 2]> {
    let near = p.is_finite() && p.abs().max_element() < 1e6;
    let to_grid = |c: f32| (f64::from(c) * SUBPIXEL as f64).round() as i64;
    near.then(|| [to_grid(p.x), to_grid(p.y)])
}

/// Twice the area of `a b p`; positive when clockwise on screen.
fn edge(a: [i64; 2], b: [i64; 2], p: [i64; 2]) -> i64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

impl Triangle {
    fn new(
        mut corners: [[i64; 2]; 3],
        mut uvs: [Vec2; 3],
        image: Option<&Image>,
        [width, height]: [u32; 2],
    ) -> Option<Self> {
        let mut area = edge(corners[0], corners[1], corners[2]);
        if area == 0 {
            return None;
        }
        if area < 0 {
            corners.swap(1, 2);
            uvs.swap(1, 2);
            area = -area;
        }
        let range = |axis: usize, size: u32| {
            let along = corners.map(|c| c[axis]);
            let [a, b, c] = along;
            let from = a.min(b).min(c).div_euclid(SUBPIXEL);
            let to = a.max(b).max(c).div_euclid(SUBPIXEL) + 1;
            [from, to].map(|n| n.clamp(0, i64::from(size)) as u32)
        };
        let ([left, right], [top, bottom]) = (range(0, width), range(1, height));
        if left >= right || top >= bottom {
            return None;
        }
        let area = area as f32;
        let level = image.map_or(0, |image| {
            // How many texels land on one pixel.
            let size = Vec2::new(image.width() as f32, image.height() as f32);
            let [a, b, c] = uvs.map(|uv| uv * size);
            let texels = (b - a).perp_dot(c - a).abs();
            let pixels = area / (SUBPIXEL * SUBPIXEL) as f32;
            let level = (0.5 * (texels / pixels).log2()).max(0.0);
            (level + 0.5).floor().min((image.levels().len() - 1) as f32) as usize
        });
        Some(Self {
            corners,
            uvs,
            area,
            level,
            bounds: [left, top, right, bottom],
        })
    }
}

/// Some rows of the target. A layer holds `points.len()` samples per pixel.
struct Band {
    width: u32,
    top: u32,
    rows: u32,
    points: &'static [[i64; 2]],
    /// Whether stored colors end at 1.
    clamp: bool,
}

impl Band {
    fn pixels(&self) -> usize {
        self.width as usize * self.rows as usize
    }

    fn resolve(&self, layer: &[Vec4]) -> Vec<Vec4> {
        let count = self.points.len();
        let share = 1.0 / count as f32;
        layer
            .chunks_exact(count)
            .map(|samples| samples.iter().sum::<Vec4>() * share)
            .collect()
    }

    /// The nodes drawn together on nothing.
    fn isolated(&self, nodes: &[Node<'_>]) -> Vec<Vec4> {
        let mut layer = vec![Vec4::ZERO; self.pixels() * self.points.len()];
        self.draw(nodes, &mut layer);
        self.resolve(&layer)
    }

    fn draw(&self, nodes: &[Node<'_>], layer: &mut [Vec4]) {
        let mut mask: Option<(&Arc<Mask<'_>>, Vec<Vec4>)> = None;
        for node in nodes {
            if node.top >= self.top + self.rows || node.bottom <= self.top {
                continue;
            }
            if let Some(clip) = &node.clip
                && mask.as_ref().is_none_or(|(of, _)| !Arc::ptr_eq(of, clip))
            {
                mask = Some((clip, self.isolated(&clip.nodes)));
            }
            let clip = match (&node.clip, &mask) {
                (Some(clip), Some((_, alpha))) => Some((alpha.as_slice(), clip.invert)),
                _ => None,
            };
            let mut pen = Pen {
                band: self,
                blend: node.blend,
                opacity: node.opacity,
                clip,
                below: match node.blend {
                    BlendMode::Normal | BlendMode::Add | BlendMode::Screen => Vec::new(),
                    _ => self.resolve(layer),
                },
                layer: &mut *layer,
            };
            match &node.shape {
                Shape::Color(triangles, color) => {
                    for t in triangles {
                        self.cover(t, |at, covered, _| pen.lay(at, covered, *color));
                    }
                }
                Shape::Image(triangles, image) => {
                    for t in triangles {
                        self.cover(t, |at, covered, uv| {
                            pen.lay(at, covered, sample(image, t.level, uv));
                        });
                    }
                }
                Shape::Group(nodes) => {
                    for (at, color) in self.isolated(nodes).into_iter().enumerate() {
                        pen.lay(at, u32::MAX, color);
                    }
                }
            }
        }
    }

    /// Calls `f(pixel, covered samples, uv at its center)` for the pixels of
    /// this band the triangle covers.
    fn cover(&self, t: &Triangle, mut f: impl FnMut(usize, u32, Vec2)) {
        let [left, top, right, bottom] = t.bounds;
        let sides = [[1, 2], [2, 0], [0, 1]].map(|[a, b]| {
            let (a, b) = (t.corners[a], t.corners[b]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            // Points exactly on an edge belong to top and left edges.
            let bias = i64::from(!((dy == 0 && dx > 0) || dy < 0));
            let step = SUBPIXEL / 16;
            let along: [i64; 8] = std::array::from_fn(|n| {
                let [x, y] = self.points[n % self.points.len()];
                (dx * y - dy * x) * step
            });
            let nearest = along.iter().fold(i64::MAX, |m, v| m.min(*v));
            let farthest = along.iter().fold(i64::MIN, |m, v| m.max(*v));
            (a, b, bias, along, nearest, farthest)
        });
        for y in top.max(self.top)..bottom.min(self.top + self.rows) {
            let corner = |x: i64| [x * SUBPIXEL, i64::from(y) * SUBPIXEL];
            // The part of the row where no side rules out every sample.
            let (mut from, mut to) = (i64::from(left), i64::from(right));
            let sides = sides.map(|(a, b, bias, along, nearest, farthest)| {
                let first = edge(a, b, corner(0)) - bias;
                let slope = -(b[1] - a[1]) * SUBPIXEL;
                let reach = first + farthest;
                match slope {
                    1.. => from = from.max(-reach.div_euclid(slope)),
                    0 if reach < 0 => to = from,
                    0 => {}
                    _ => to = to.min(reach.div_euclid(-slope) + 1),
                }
                (first, slope, along, nearest, bias)
            });
            let line = (y - self.top) as usize * self.width as usize;
            for x in from..to {
                let values = sides.map(|(first, slope, ..)| first + slope * x);
                let inside = (0..3).all(|n| values[n] + sides[n].3 >= 0);
                let covered = if inside {
                    u32::MAX
                } else {
                    (0..self.points.len()).fold(0, |bits, p| {
                        let hit = (0..3).all(|n| values[n] + sides[n].2[p] >= 0);
                        bits | u32::from(hit) << p
                    })
                };
                if covered == 0 {
                    continue;
                }
                let mut uv = Vec2::ZERO;
                for n in 0..3 {
                    let (_, slope, .., bias) = sides[n];
                    let down = t.corners[(n + 2) % 3][0] - t.corners[(n + 1) % 3][0];
                    let center = values[n] + bias + slope / 2 + down * (SUBPIXEL / 2);
                    uv += t.uvs[n] * (center as f32 / t.area);
                }
                f(line + x as usize, covered, uv);
            }
        }
    }
}

/// Lays colors into a layer the way one node wants it.
struct Pen<'a> {
    band: &'a Band,
    blend: BlendMode,
    opacity: f32,
    clip: Option<(&'a [Vec4], bool)>,
    /// What was there before, for the modes that look at it.
    below: Vec<Vec4>,
    layer: &'a mut [Vec4],
}

impl Pen<'_> {
    fn lay(&mut self, at: usize, covered: u32, color: Vec4) {
        let shown = match self.clip {
            None => 1.0,
            Some((alpha, false)) => alpha[at].w,
            Some((alpha, true)) => 1.0 - alpha[at].w,
        };
        let mut src = color * (self.opacity * shown);
        if src.w <= 0.0 {
            return;
        }
        let rest = 1.0 - src.w;
        let mut keep = Vec4::splat(rest);
        match self.blend {
            BlendMode::Normal => {}
            BlendMode::Add => keep = Vec4::new(1.0, 1.0, 1.0, rest),
            BlendMode::Screen => keep = Vec4::ONE - src,
            // What the mode makes of both, without the share of what is below
            // that shows through: that is added per sample.
            mode => {
                let below = self.below[at];
                let mixed = composite(mode, src.to_array(), below.to_array());
                src = (Vec4::from_array(mixed) - below * rest)
                    .max(Vec4::ZERO)
                    .truncate()
                    .extend(src.w);
            }
        }
        let count = self.band.points.len();
        for (n, sample) in self.layer[at * count..][..count].iter_mut().enumerate() {
            if covered >> n & 1 != 0 {
                let mixed = src + *sample * keep;
                *sample = if self.band.clamp {
                    mixed.min(Vec4::ONE)
                } else {
                    mixed
                };
            }
        }
    }
}

/// Bilinear, clamped to the edges.
fn sample(image: &Image, level: usize, uv: Vec2) -> Vec4 {
    static LINEAR: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|n| srgb_to_linear(n as f32 / 255.0)));
    let (w, h) = image.level_size(level);
    let data = &image.levels()[level];
    let last = Vec2::new((w - 1) as f32, (h - 1) as f32);
    let at = (uv * Vec2::new(w as f32, h as f32) - 0.5).clamp(Vec2::ZERO, last);
    let (x, y) = (at.x as u32, at.y as u32);
    let (right, below) = ((x + 1).min(w - 1), (y + 1).min(h - 1));
    let part = at.fract();
    let texel = |x: u32, y: u32| {
        let i = (y as usize * w as usize + x as usize) * 4;
        let [r, g, b, a] = [data[i], data[i + 1], data[i + 2], data[i + 3]];
        match image.space() {
            BlendSpace::Srgb => Vec4::new(r.into(), g.into(), b.into(), a.into()) / 255.0,
            BlendSpace::Linear => {
                let [r, g, b] = [r, g, b].map(|c| LINEAR[usize::from(c)]);
                Vec4::new(r, g, b, f32::from(a) / 255.0)
            }
        }
    };
    let upper = texel(x, y).lerp(texel(right, y), part.x);
    let lower = texel(x, below).lerp(texel(right, below), part.x);
    upper.lerp(lower, part.y)
}

#[cfg(test)]
mod tests {
    use glam::Affine2;

    use super::*;
    use crate::{FillRule, Geometry, Path, Stroke, Style, Tessellation};

    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const NONE: [f32; 4] = [0.0; 4];

    fn draw(items: &[Item<'_>], size: u32) -> Vec<[u8; 4]> {
        let mut pixels = vec![9; (size * size * 4) as usize];
        let target = Target {
            pixels: &mut pixels,
            width: size,
            height: size,
            format: PixelFormat::default(),
        };
        render(items, NONE, Samples::X4, target);
        pixels.as_chunks().0.to_vec()
    }

    fn rect(min: [f32; 2], max: [f32; 2]) -> Geometry {
        let mut path = Path::new();
        path.rect(min.into(), max.into());
        path.fill(FillRule::NonZero, Tessellation::default())
    }

    #[test]
    fn edges_are_covered_by_how_much_they_cover() {
        let half = rect([0.0, 0.0], [2.5, 4.0]);
        let got = draw(&[half.item(Paint::Color(RED), Affine2::IDENTITY)], 4);
        assert_eq!(
            got[4..8].iter().map(|p| p[3]).collect::<Vec<_>>(),
            [255, 255, 128, 0]
        );
    }

    #[test]
    fn a_translucent_shape_has_no_seams_inside() {
        let mut path = Path::new();
        path.circle(Vec2::splat(50.3), 41.7);
        let circle = path.fill(FillRule::NonZero, Tessellation::default());
        let paint = Paint::Color([1.0, 0.0, 0.0, 0.5]);
        let got = draw(&[circle.item(paint, Affine2::from_angle(0.1))], 100);
        assert!(got.iter().all(|p| p[3] <= 128), "nothing is laid twice");
        let whole = got.iter().filter(|p| p[3] == 128).count() as f32;
        assert!(whole > 41.7 * 41.7 * std::f32::consts::PI * 0.93, "{whole}");
    }

    #[test]
    fn groups_fade_as_one() {
        let a = rect([0.0, 0.0], [3.0, 4.0]);
        let b = rect([1.0, 0.0], [4.0, 4.0]);
        let both = [&a, &b].map(|g| g.item(Paint::Color(RED), Affine2::IDENTITY));
        let group = Item::Group {
            items: both.to_vec(),
            style: Style {
                opacity: 0.5,
                ..Default::default()
            },
        };
        assert!(draw(&[group], 4).iter().all(|p| *p == [128, 0, 0, 128]));
    }

    #[test]
    fn clips_show_inside_or_outside() {
        let (all, left) = (rect([0.0; 2], [4.0; 2]), rect([0.0; 2], [2.0, 4.0]));
        let row = |invert| {
            let clip = Clip {
                masks: vec![left.item(Paint::Color(RED), Affine2::IDENTITY)],
                invert,
            };
            let item = all
                .item(Paint::Color(RED), Affine2::IDENTITY)
                .styled(Style {
                    clip: Some(Arc::new(clip)),
                    ..Default::default()
                });
            draw(&[item], 4)[..4]
                .iter()
                .map(|p| p[3])
                .collect::<Vec<_>>()
        };
        assert_eq!(row(false), [255, 255, 0, 0]);
        assert_eq!(row(true), [0, 0, 255, 255]);
    }

    #[test]
    fn an_image_at_its_size_is_itself() {
        let straight: Vec<u8> = (0..16u8).flat_map(|n| [n * 16, 255 - n, n, 255]).collect();
        let image = Arc::new(Image::new(4, 4, &straight, BlendSpace::Srgb));
        let mut quad = rect([0.0; 2], [4.0; 2]);
        quad.mesh = Arc::new(crate::Mesh {
            uvs: quad.positions.iter().map(|p| *p / 4.0).collect(),
            indices: quad.mesh.indices.clone(),
        });
        let got = draw(&[quad.item(Paint::Image(&image), Affine2::IDENTITY)], 4);
        assert_eq!(got.as_flattened(), straight);
    }

    #[test]
    fn shapes_outside_or_broken_are_harmless() {
        let mut path = Path::new();
        path.segment(Vec2::new(-50.0, 90.0), Vec2::new(90.0, -50.0));
        let mut line = path.stroke(Stroke::round(4.0), Tessellation::default());
        draw(&[line.item(Paint::Color(RED), Affine2::IDENTITY)], 40);
        line.positions[0] = Vec2::NAN;
        line.positions[1] = Vec2::splat(1e30);
        draw(&[line.item(Paint::Color(RED), Affine2::IDENTITY)], 40);
    }
}
