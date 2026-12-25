//! Turns shapes into pictures: textured meshes and vector paths, with clips,
//! groups and blend modes.
//!
//! A frame is a list of [`Item`]s, back to front, over one background color.
//! A [`Path`] becomes a [`Mesh`] with [`Path::fill`] or [`Path::stroke`], so
//! whatever moves a mesh's vertices moves a path as well.
//!
//! [`render`] draws on the CPU; `laminis-render-wgpu` draws the same picture
//! on the GPU. The rules both follow:
//!
//! - Colors are mixed as the target's [`PixelFormat`] says, on working values
//!   (see `laminis-color`).
//! - Edges are antialiased by [`Samples`] per pixel, at the positions GPUs
//!   use; paint is computed once per pixel, at its center.
//! - Shapes sharing an edge meet without a seam.
//! - An image is sampled bilinearly from the mip level nearest to its size on
//!   screen.
//! - A blend mode sees what was drawn before the item, not the item itself.

mod cpu;
mod image;
mod item;
mod path;

pub use cpu::{Target, render};
pub use image::Image;
pub use item::{Clip, Geometry, Item, Mesh, Paint, Samples, Style};
pub use laminis_color::{BlendMode, BlendSpace, PixelFormat, Precision};
pub use lyon_tessellation::{FillRule, LineCap, LineJoin};
pub use path::{BoundFill, Path, Stroke, Tessellation, Verb};
