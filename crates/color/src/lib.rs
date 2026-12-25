//! How laminis holds and mixes colors.
//!
//! Two independent properties describe the pixels of a document
//! ([`PixelFormat`]): the space colors are mixed in ([`BlendSpace`]) and how
//! precisely they are stored ([`Precision`]). Primaries are always sRGB.
//!
//! There is one rule: everything inside a document is computed on *working
//! values*, premultiplied colors in its blend space. Colors are converted
//! only where they enter or leave: brush colors, images, backgrounds on the
//! way in; the screen, exports and the eyedropper on the way out.
//!
//! No GPU here. The blend modes exist twice, in Rust ([`composite`]) and as
//! WGSL ([`BLEND_WGSL`]); renderers test that both agree.

mod blend;
mod f16;
mod pixel;
mod space;

pub use blend::{BlendMode, composite, over};
pub use f16::{f16_to_f32, f32_to_f16};
pub use pixel::{PixelFormat, Precision};
pub use space::{BlendSpace, linear_to_srgb, srgb_to_linear};

/// WGSL: the pipeline constant `blend_linear` and conversions between sRGB
/// and the blend space (`from_srgb`, `to_srgb`, `to_linear`, `from_linear`),
/// and `dither_tri(pixel)` for showing finer colors in 8 bits.
pub const COLOR_WGSL: &str = include_str!("color.wgsl");

/// WGSL: `composite(mode, src, dst)`, the twin of [`composite`]; modes are
/// numbered as in [`BlendMode::index`].
pub const BLEND_WGSL: &str = include_str!("blend.wgsl");
