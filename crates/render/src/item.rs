use std::sync::Arc;

use glam::{Affine2, Vec2};
use laminis_color::BlendMode;

use crate::Image;

/// The part of a shape that stays when its vertices move. Renderers keep what
/// they prepare for it as long as the `Arc` around it lives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// One per vertex, `0..=1` over the image; empty if only painted with
    /// colors.
    pub uvs: Vec<Vec2>,
    /// Three vertex numbers per triangle, wound either way.
    pub indices: Vec<u32>,
}

/// A mesh with its vertices where they are now.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    pub mesh: Arc<Mesh>,
    pub positions: Vec<Vec2>,
}

impl Geometry {
    /// This shape in one color or image, over what is below it.
    pub fn item<'a>(&'a self, paint: Paint<'a>, transform: Affine2) -> Item<'a> {
        Item::Mesh {
            mesh: &self.mesh,
            positions: &self.positions,
            paint,
            transform,
            style: Style::default(),
        }
    }
}

/// One thing to draw.
#[derive(Clone, Debug)]
pub enum Item<'a> {
    Mesh {
        mesh: &'a Arc<Mesh>,
        /// One per vertex.
        positions: &'a [Vec2],
        paint: Paint<'a>,
        /// From positions to pixels of the target, y down.
        transform: Affine2,
        style: Style<'a>,
    },
    /// Items drawn together on nothing first, then laid down as one picture.
    Group {
        items: Vec<Item<'a>>,
        style: Style<'a>,
    },
}

impl<'a> Item<'a> {
    pub fn style(&self) -> &Style<'a> {
        match self {
            Self::Mesh { style, .. } | Self::Group { style, .. } => style,
        }
    }

    pub fn styled(mut self, new: Style<'a>) -> Self {
        match &mut self {
            Self::Mesh { style, .. } | Self::Group { style, .. } => *style = new,
        }
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Paint<'a> {
    /// A straight sRGB color.
    Color([f32; 4]),
    Image(&'a Arc<Image>),
}

/// How an item is laid over what is below it.
#[derive(Clone, Debug)]
pub struct Style<'a> {
    pub opacity: f32,
    pub blend: BlendMode,
    /// Items sharing one `Arc` in a row share the work of drawing it.
    pub clip: Option<Arc<Clip<'a>>>,
}

impl Default for Style<'_> {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            blend: BlendMode::Normal,
            clip: None,
        }
    }
}

/// Shows an item only where `masks`, drawn on nothing, are opaque.
#[derive(Clone, Debug)]
pub struct Clip<'a> {
    pub masks: Vec<Item<'a>>,
    /// Shows it only where they are not.
    pub invert: bool,
}

/// How many points of each pixel are tested against a shape's edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Samples {
    /// For the screen.
    #[default]
    X4,
    /// For pictures that are kept.
    X8,
}

impl Samples {
    pub const fn count(self) -> u32 {
        match self {
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }

    /// Where they are, in 1/16 pixel from its top left: the positions GPUs
    /// use.
    pub const fn positions(self) -> &'static [[i64; 2]] {
        match self {
            Self::X4 => &[[6, 2], [14, 6], [2, 10], [10, 14]],
            Self::X8 => &[
                [9, 5],
                [7, 11],
                [13, 9],
                [5, 3],
                [3, 13],
                [1, 7],
                [11, 15],
                [15, 1],
            ],
        }
    }
}
