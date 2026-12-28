//! Sets text into lines, across or down the page, and draws it.
//!
//! A [`Text`] is what is written and how; [`Layout`] is where every glyph of it is.
//!
//! - Lines break as Unicode's line breaking says (UAX #14), which keeps closing marks and small
//!   kana from the start of a line, and opening brackets from its end.
//! - Down the page, each character stands or lies as UAX #50 says, with the font's own glyphs for
//!   it. Short numbers and pairs of `!` and `?` stand across the line ([`Text::upright_digits`]).
//! - `｜base《ruby》` puts small characters beside others; after kanji the `｜` can be left out.
//!   `｜《` is a plain `《`.
//!
//! What no font of the chosen family has is taken from another one. A run from right to left is
//! shaped, but not mixed with others as the Unicode bidirectional algorithm would.

mod fonts;
mod layout;
mod markup;
mod shape;

use serde::{Deserialize, Serialize};

pub use fonts::{default_family, families, has_family, weights};
pub use layout::{Layout, Picture, Place};

/// Which way lines go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// From left to right, one below the other.
    #[default]
    Across,
    /// From top to bottom, one to the left of the other.
    Down,
}

/// What of each line is above or beside each other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Align {
    #[default]
    Start,
    Middle,
    End,
}

/// Text in one style.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Text {
    pub content: String,
    pub family: String,
    /// From 100 to 900; 400 is regular.
    pub weight: u16,
    /// Slanted, by the font or else by leaning it.
    pub italic: bool,
    /// The side of a full character, in pixels.
    pub size: f32,
    /// Straight sRGB.
    pub color: [f32; 4],
    pub direction: Direction,
    pub align: Align,
    /// From one line to the next, as a multiple of `size`.
    pub line_height: f32,
    /// Added between characters, as a share of `size`.
    pub spacing: f32,
    /// How long lines may be, in pixels; `None` where only line feeds end them.
    pub line_length: Option<f32>,
    /// Down the page, numbers of up to so many digits stand across the line.
    pub upright_digits: u8,
}

impl Default for Text {
    fn default() -> Self {
        Self {
            content: String::new(),
            family: default_family(),
            weight: 400,
            italic: false,
            size: 64.0,
            color: [0.0, 0.0, 0.0, 1.0],
            direction: Direction::Across,
            align: Align::Start,
            // Leaves room for ruby
            line_height: 1.5,
            spacing: 0.0,
            line_length: None,
            upright_digits: 2,
        }
    }
}
