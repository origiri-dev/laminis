//! Photoshop documents (`.psd`, and `.psb` to read): bytes to a tree of
//! layers and back.
//!
//! No GPU and no canvas here: `laminis-project` puts a [`Document`] on a
//! canvas, and programs that only want the layers of a picture need nothing
//! else. Colors are straight sRGB, 8 bits a channel; finer files are rounded.

mod pack;
mod read;
mod write;

use laminis_color::BlendMode;

pub use read::read;
pub use write::write;

#[derive(Debug, thiserror::Error)]
pub enum PsdError {
    #[error("this is not a Photoshop document")]
    NotPsd,
    #[error("the Photoshop document is damaged: {0}")]
    Damaged(&'static str),
    #[error("{0} documents cannot be read; convert it to 8 bit RGB")]
    Unsupported(String),
    #[error("the picture is too large for a PSD ({0})")]
    TooLarge(&'static str),
}

pub type Result<T> = std::result::Result<T, PsdError>;

#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    pub width: u32,
    pub height: u32,
    /// Pixels per inch.
    pub dpi: f32,
    /// The bottom one first.
    pub layers: Vec<Layer>,
}

impl Document {
    /// The layers, however deep, that ask for a blend mode there is no
    /// [`BlendMode`] for: they look different here.
    pub fn other_blends(&self) -> Vec<&Layer> {
        fn find<'a>(layers: &'a [Layer], out: &mut Vec<&'a Layer>) {
            for layer in layers {
                if layer.other_blend.is_some() {
                    out.push(layer);
                }
                if let Content::Folder { layers, .. } = &layer.content {
                    find(layers, out);
                }
            }
        }
        let mut out = Vec::new();
        find(&self.layers, &mut out);
        out
    }
}

/// A layer or a folder of them.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub visible: bool,
    /// From 0 to 1.
    pub opacity: f32,
    pub blend_mode: BlendMode,
    /// The file asks for a blend mode there is no [`BlendMode`] for, by its
    /// key; [`Self::blend_mode`] is `Normal` then. Not written.
    pub other_blend: Option<String>,
    /// Shows only where the layer below it that is not clipped does.
    pub clipped: bool,
    /// Its transparent pixels stay so.
    pub alpha_locked: bool,
    pub locked: bool,
    pub mask: Option<Mask>,
    pub content: Content,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    /// Empty for a layer that has none, such as an adjustment.
    Pixels(Pixels),
    Folder {
        expanded: bool,
        /// The bottom one first.
        layers: Vec<Layer>,
    },
}

/// Where something is on the picture; it may reach over the edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Area {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pixels {
    pub area: Area,
    /// Straight sRGB, row by row.
    pub rgba: Vec<u8>,
}

/// What of a layer shows: 255 all, 0 nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub enabled: bool,
    pub area: Area,
    pub values: Vec<u8>,
    /// The value around [`Self::area`].
    pub outside: u8,
}

impl Area {
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub(crate) fn len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The index of a place on the picture, if it is in here.
    pub fn index(&self, x: i32, y: i32) -> Option<usize> {
        let (x, y) = (i64::from(x) - i64::from(self.left), i64::from(y) - i64::from(self.top));
        let inside = (0..i64::from(self.width)).contains(&x) && (0..i64::from(self.height)).contains(&y);
        inside.then(|| y as usize * self.width as usize + x as usize)
    }
}

impl Mask {
    /// How much shows at a place on the picture.
    pub fn at(&self, x: i32, y: i32) -> u8 {
        match self.area.index(x, y) {
            _ if !self.enabled => 255,
            Some(index) => self.values[index],
            None => self.outside,
        }
    }
}

impl Pixels {
    /// Takes away what a mask hides.
    pub fn apply(&mut self, mask: &Mask) {
        if self.area.is_empty() || !mask.enabled {
            return;
        }
        let width = self.area.width as usize;
        for (n, pixel) in self.rgba.chunks_exact_mut(4).enumerate() {
            let x = self.area.left + (n % width) as i32;
            let y = self.area.top + (n / width) as i32;
            pixel[3] = ((u32::from(pixel[3]) * u32::from(mask.at(x, y)) + 127) / 255) as u8;
        }
    }

    /// Only as large as what is not transparent; empty if nothing is.
    pub fn trimmed(&self) -> Self {
        if self.area.is_empty() {
            return Self::default();
        }
        let width = self.area.width as usize;
        let (mut left, mut right, mut top, mut bottom) = (width, 0, usize::MAX, 0);
        for (y, row) in self.rgba.chunks_exact(width * 4).enumerate() {
            let shows = |pixel: &[u8]| pixel[3] > 0;
            let Some(first) = row.chunks_exact(4).position(shows) else {
                continue;
            };
            let last = row.chunks_exact(4).rposition(shows).unwrap_or(first);
            (left, right) = (left.min(first), right.max(last + 1));
            (top, bottom) = (top.min(y), y + 1);
        }
        if right == 0 {
            return Self::default();
        }
        let rows = self.rgba.chunks_exact(width * 4).take(bottom).skip(top);
        Self {
            area: Area {
                left: self.area.left + left as i32,
                top: self.area.top + top as i32,
                width: (right - left) as u32,
                height: (bottom - top) as u32,
            },
            rgba: rows.flat_map(|row| &row[left * 4..right * 4]).copied().collect(),
        }
    }
}

impl Layer {
    fn new(name: impl Into<String>, content: Content) -> Self {
        Self {
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            other_blend: None,
            clipped: false,
            alpha_locked: false,
            locked: false,
            mask: None,
            content,
        }
    }

    pub fn pixels(name: impl Into<String>, pixels: Pixels) -> Self {
        Self::new(name, Content::Pixels(pixels))
    }

    pub fn folder(name: impl Into<String>, layers: Vec<Self>) -> Self {
        Self::new(name, Content::Folder { expanded: true, layers })
    }
}

const BLEND_KEYS: [(BlendMode, &[u8; 4]); 14] = [
    (BlendMode::Normal, b"norm"),
    (BlendMode::Multiply, b"mul "),
    (BlendMode::Screen, b"scrn"),
    (BlendMode::Overlay, b"over"),
    (BlendMode::Darken, b"dark"),
    (BlendMode::Lighten, b"lite"),
    (BlendMode::ColorDodge, b"div "),
    (BlendMode::ColorBurn, b"idiv"),
    (BlendMode::HardLight, b"hLit"),
    (BlendMode::SoftLight, b"sLit"),
    (BlendMode::Difference, b"diff"),
    (BlendMode::Exclusion, b"smud"),
    (BlendMode::Add, b"lddg"),
    (BlendMode::Subtract, b"fsub"),
];

/// A folder whose layers mix with what is under it, as if it were not there.
const PASS_THROUGH: &[u8; 4] = b"pass";
