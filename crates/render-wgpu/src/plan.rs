//! What to draw where, in which order: a frame's items as render passes.

use std::ops::Range;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Affine2, Vec2};
use laminis_color::{BlendMode, BlendSpace};
use laminis_render::{Clip, Image, Item, Mesh, Paint};

/// The passes draw into `layers` multisampled textures and leave their
/// results in `flats` plain ones; both are used again once free.
pub struct Plan<'a> {
    pub passes: Vec<Pass>,
    pub draws: Vec<Draw<'a>>,
    pub positions: Vec<Vec2>,
    pub layers: usize,
    pub flats: usize,
    /// The flat texture the frame ends in, if not in the target itself.
    pub result: Option<usize>,
    free_layers: Vec<usize>,
    free_flats: Vec<usize>,
    space: BlendSpace,
    size: Vec2,
    whole: &'a Arc<Mesh>,
}

pub struct Pass {
    pub layer: usize,
    /// The color to begin with; else what the layer holds.
    pub clear: Option<[f32; 4]>,
    pub draws: Range<usize>,
    pub resolve: Option<Resolve>,
    /// Whether the layer's samples are not needed any more.
    pub last: bool,
}

#[derive(Clone, Copy)]
pub enum Resolve {
    Target,
    Flat(usize),
}

pub enum Source<'a> {
    Color,
    Image(&'a Arc<Image>),
    Layer(usize),
}

pub struct Draw<'a> {
    pub mesh: &'a Arc<Mesh>,
    /// Its part of the positions.
    pub vertices: Range<usize>,
    pub source: Source<'a>,
    pub blend: BlendMode,
    pub mask: Option<usize>,
    pub below: Option<usize>,
    invert: bool,
    transform: Affine2,
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
    x_row: [f32; 4],
    y_row: [f32; 4],
    color: [f32; 4],
    flags: [u32; 3],
}

impl Instance {
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Uint32x3];
}

impl Draw<'_> {
    pub fn instance(&self, to_clip: Affine2) -> Instance {
        let m = to_clip * self.transform;
        let (x, y, t) = (m.matrix2.x_axis, m.matrix2.y_axis, m.translation);
        Instance {
            x_row: [x.x, y.x, t.x, 0.0],
            y_row: [x.y, y.y, t.y, 0.0],
            color: self.color,
            flags: [
                match self.mask {
                    None => 0,
                    Some(_) if self.invert => 2,
                    Some(_) => 1,
                },
                self.blend.index(),
                u32::from(matches!(self.source, Source::Layer(_))),
            ],
        }
    }
}

/// One layer while its items are planned.
struct Drawing {
    layer: usize,
    clear: Option<[f32; 4]>,
    /// The first draw of the pass being filled.
    open: Option<usize>,
    /// Textures the open pass reads, free once it ends.
    held: Vec<usize>,
}

fn take(free: &mut Vec<usize>, count: &mut usize) -> usize {
    free.pop().unwrap_or_else(|| {
        *count += 1;
        *count - 1
    })
}

impl<'a> Plan<'a> {
    pub fn new(
        items: &'a [Item<'a>],
        background: [f32; 4],
        space: BlendSpace,
        size: Vec2,
        whole: &'a Arc<Mesh>,
        shown: bool,
    ) -> Self {
        let mut plan = Self {
            passes: Vec::new(),
            draws: Vec::new(),
            positions: Vec::new(),
            layers: 0,
            flats: 0,
            result: None,
            free_layers: Vec::new(),
            free_flats: Vec::new(),
            space,
            size,
            whole,
        };
        let into = if shown {
            let flat = plan.take_flat();
            plan.result = Some(flat);
            Resolve::Flat(flat)
        } else {
            Resolve::Target
        };
        plan.draw(items, background, into);
        plan
    }

    fn take_flat(&mut self) -> usize {
        take(&mut self.free_flats, &mut self.flats)
    }

    /// Plans the items on nothing; the flat texture their picture ends in.
    fn isolated(&mut self, items: &'a [Item<'a>]) -> usize {
        let flat = self.take_flat();
        self.draw(items, [0.0; 4], Resolve::Flat(flat));
        flat
    }

    fn end(&mut self, on: &mut Drawing, resolve: Option<Resolve>, last: bool) {
        // A pass with nothing to draw still clears and resolves.
        let from = match (on.open.take(), resolve) {
            (Some(from), _) => from,
            (None, Some(_)) => self.draws.len(),
            (None, None) => return,
        };
        self.passes.push(Pass {
            layer: on.layer,
            clear: on.clear.take(),
            draws: from..self.draws.len(),
            resolve,
            last,
        });
        self.free_flats.append(&mut on.held);
    }

    fn draw(&mut self, items: &'a [Item<'a>], background: [f32; 4], into: Resolve) {
        let mut on = Drawing {
            layer: take(&mut self.free_layers, &mut self.layers),
            clear: Some(background),
            open: None,
            held: Vec::new(),
        };
        let mut mask: Option<(&Arc<Clip<'a>>, usize)> = None;
        for item in items {
            let style = item.style();
            let empty = match item {
                Item::Mesh { mesh, .. } => mesh.indices.is_empty(),
                Item::Group { items, .. } => items.is_empty(),
            };
            if empty || style.opacity <= 0.0 {
                continue;
            }
            if let Some(clip) = &style.clip
                && mask.is_none_or(|(of, _)| !Arc::ptr_eq(of, clip))
            {
                self.end(&mut on, None, false);
                if let Some((_, old)) = mask {
                    self.free_flats.push(old);
                }
                mask = Some((clip, self.isolated(&clip.masks)));
            }
            let first = self.positions.len();
            let opacity = style.opacity.min(1.0);
            let (mesh, source, transform, color) = match item {
                Item::Mesh {
                    mesh,
                    positions,
                    paint,
                    transform,
                    ..
                } => {
                    assert!(
                        mesh.uvs.is_empty() || mesh.uvs.len() == positions.len(),
                        "one position per vertex"
                    );
                    self.positions.extend_from_slice(positions);
                    let (source, color) = match paint {
                        Paint::Color(color) => (Source::Color, self.space.enter(*color)),
                        Paint::Image(image) => {
                            assert_eq!(
                                image.space(),
                                self.space,
                                "the image is for this blend space"
                            );
                            (Source::Image(image), [1.0; 4])
                        }
                    };
                    (*mesh, source, *transform, color)
                }
                Item::Group { items, .. } => {
                    self.end(&mut on, None, false);
                    let flat = self.isolated(items);
                    on.held.push(flat);
                    let Vec2 { x, y } = self.size;
                    let corners = [
                        Vec2::ZERO,
                        Vec2::new(x, 0.0),
                        Vec2::new(x, y),
                        Vec2::new(0.0, y),
                    ];
                    // The nested items have added theirs.
                    self.positions.extend(corners);
                    (self.whole, Source::Layer(flat), Affine2::IDENTITY, [1.0; 4])
                }
            };
            let first = match item {
                Item::Mesh { .. } => first,
                Item::Group { .. } => self.positions.len() - 4,
            };
            let below = match style.blend {
                BlendMode::Normal | BlendMode::Add | BlendMode::Screen => None,
                _ => {
                    // The group's own picture is read by the next pass.
                    let read_next = match source {
                        Source::Layer(_) => on.held.pop(),
                        _ => None,
                    };
                    let flat = self.take_flat();
                    self.end(&mut on, Some(Resolve::Flat(flat)), false);
                    on.held.extend(read_next);
                    on.held.push(flat);
                    Some(flat)
                }
            };
            on.open.get_or_insert(self.draws.len());
            self.draws.push(Draw {
                mesh,
                vertices: first..self.positions.len(),
                source,
                blend: style.blend,
                mask: style.clip.as_ref().and(mask.map(|(_, flat)| flat)),
                below,
                invert: style.clip.as_ref().is_some_and(|c| c.invert),
                transform,
                color: color.map(|c| c * opacity),
            });
        }
        self.end(&mut on, Some(into), true);
        self.free_flats.extend(mask.map(|(_, flat)| flat));
        self.free_layers.push(on.layer);
    }
}
