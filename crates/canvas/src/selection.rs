//! 1-channel selection mask (`R8Unorm`) supporting Rectangle, Ellipse, Lasso,
//! and Magic Wand selection with Replace / Add / Subtract, Invert, and Select All.

use std::collections::VecDeque;

use glam::{Affine2, IVec2, Vec2};

/// Boolean combination mode for modifying an existing selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectionMode {
    #[default]
    Replace,
    Add,
    Subtract,
}

impl SelectionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Replace => "replace",
            Self::Add => "add",
            Self::Subtract => "subtract",
        }
    }

    pub fn from_str_id(s: &str) -> Self {
        match s {
            "add" => Self::Add,
            "subtract" => Self::Subtract,
            _ => Self::Replace,
        }
    }
}

/// The whole pixels a rectangle between two corners covers, as its corners.
pub(crate) fn rect_bounds(a: Vec2, b: Vec2) -> (Vec2, Vec2) {
    (a.min(b).floor(), a.max(b).ceil())
}

/// Canvas-resolution 1-channel (`0..=255`) selection mask.
///
/// Allocates zero heap memory when inactive (`!self.active`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionMask {
    pub width: u32,
    pub height: u32,
    pub active: bool,
    pub data: Vec<u8>,
}

/// A selection put away in the history. Its pixels are mostly alike, so it is
/// far smaller than a mask.
#[derive(Clone, Debug)]
pub(crate) struct StoredSelection {
    width: u32,
    height: u32,
    /// `None` where nothing is selected.
    compressed: Option<Vec<u8>>,
}

impl StoredSelection {
    pub fn of(mask: &SelectionMask) -> Self {
        Self {
            width: mask.width,
            height: mask.height,
            compressed: mask
                .active
                .then(|| lz4_flex::compress_prepend_size(&mask.data)),
        }
    }

    pub fn restore(&self) -> SelectionMask {
        let mut mask = SelectionMask::new(self.width, self.height);
        let data = self.compressed.as_deref().map(lz4_flex::decompress_size_prepended);
        if let Some(Ok(data)) = data {
            mask.data = data;
            mask.active = true;
        }
        mask
    }
}

impl SelectionMask {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            active: false,
            data: Vec::new(),
        }
    }

    fn ensure_buffer(&mut self) {
        let len = (self.width * self.height) as usize;
        if self.data.len() != len {
            self.data = vec![0u8; len];
        }
    }

    fn refresh_active(&mut self) {
        self.active = self.data.iter().any(|&v| v > 0);
        if !self.active {
            self.data.clear();
            self.data.shrink_to_fit();
        }
    }

    /// Selects the entire canvas.
    pub fn select_all(&mut self) {
        let len = (self.width * self.height) as usize;
        self.data = vec![255u8; len];
        self.active = len > 0;
    }

    /// Clears the selection and frees mask memory.
    pub fn deselect(&mut self) {
        self.active = false;
        self.data.clear();
        self.data.shrink_to_fit();
    }

    /// Inverts the selection mask (or selects all if inactive).
    pub fn invert(&mut self) {
        if !self.active {
            self.select_all();
            return;
        }
        for v in &mut self.data {
            *v = 255 - *v;
        }
        self.refresh_active();
    }

    #[inline]
    pub fn value_at(&self, x: u32, y: u32) -> u8 {
        if !self.active || x >= self.width || y >= self.height {
            return if self.active { 0 } else { 255 };
        }
        self.data[(y * self.width + x) as usize]
    }

    #[inline]
    pub fn is_selected(&self, x: u32, y: u32) -> bool {
        self.value_at(x, y) >= 128
    }

    /// Returns tight bounding box `(min_x, min_y, max_x_exclusive, max_y_exclusive)` of selected pixels.
    pub fn bounds(&self) -> Option<(u32, u32, u32, u32)> {
        if !self.active {
            return None;
        }
        let mut min_x = self.width;
        let mut min_y = self.height;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut found = false;
        for y in 0..self.height {
            let row = (y * self.width) as usize;
            for x in 0..self.width {
                if self.data[row + x as usize] > 0 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                    found = true;
                }
            }
        }
        if found {
            Some((min_x, min_y, max_x, max_y))
        } else {
            None
        }
    }

    /// Whether the outline goes by within `radius` of a point of the canvas.
    pub fn has_outline_near(&self, point: Vec2, radius: f32) -> bool {
        if !self.active {
            return false;
        }
        let at = |p: Vec2| {
            let inside = p.x >= 0.0 && p.y >= 0.0;
            inside && self.data_at(p.x as u32, p.y as u32) >= 128
        };
        let here = at(point.floor());
        // Every pixel close by; far zoomed out, some of them do.
        let step = (radius / 16.0).max(1.0);
        let reach = (radius / step).ceil() as i32;
        (-reach..=reach).any(|y| {
            (-reach..=reach).any(|x| {
                let by = Vec2::new(x as f32, y as f32) * step;
                by.length() <= radius && at((point + by).floor()) != here
            })
        })
    }

    /// 0 also outside of the canvas.
    fn data_at(&self, x: u32, y: u32) -> u8 {
        match x < self.width && y < self.height {
            true => self.data[(y * self.width + x) as usize],
            false => 0,
        }
    }

    /// The selection moved by whole pixels. What leaves the canvas is cut off.
    pub(crate) fn moved(&self, by: IVec2) -> Self {
        let mut made = Self::new(self.width, self.height);
        if !self.active {
            return made;
        }
        made.ensure_buffer();
        let (width, height) = (self.width as i32, self.height as i32);
        let (from, to) = (by.x.max(0), (width + by.x.min(0)).max(0));
        for y in by.y.max(0)..(height + by.y.min(0)).max(0) {
            if from >= to {
                break;
            }
            let row = |y: i32, x: i32| (y * width + x) as usize;
            let source = row(y - by.y, from - by.x)..row(y - by.y, to - by.x);
            made.data[row(y, from)..row(y, to)].copy_from_slice(&self.data[source]);
        }
        made.refresh_active();
        made
    }

    /// The selection with everything in it put where `map` takes it.
    pub(crate) fn transformed(&self, map: Affine2) -> Self {
        let whole = map.translation.round();
        if map.abs_diff_eq(Affine2::from_translation(whole), 1e-4) {
            return self.moved(whole.as_ivec2());
        }
        let mut made = Self::new(self.width, self.height);
        let Some((left, top, right, bottom)) = self.bounds().filter(|_| map.matrix2.determinant() != 0.0) else {
            return made;
        };
        let corners = [(left, top), (right, top), (left, bottom), (right, bottom)]
            .map(|(x, y)| map.transform_point2(Vec2::new(x as f32, y as f32)));
        let min = corners.into_iter().fold(Vec2::INFINITY, Vec2::min).floor();
        let max = corners.into_iter().fold(Vec2::NEG_INFINITY, Vec2::max).ceil();
        let size = Vec2::new(self.width as f32, self.height as f32);
        let (min, max) = (min.clamp(Vec2::ZERO, size), max.clamp(Vec2::ZERO, size));

        let at = |x: i64, y: i64| -> f32 {
            let inside = x >= 0 && y >= 0 && x < i64::from(self.width) && y < i64::from(self.height);
            match inside {
                true => f32::from(self.data[(y * i64::from(self.width) + x) as usize]),
                false => 0.0,
            }
        };
        let back = map.inverse();
        made.ensure_buffer();
        for y in min.y as u32..max.y as u32 {
            for x in min.x as u32..max.x as u32 {
                // Between the four pixels around where it came from.
                let from = back.transform_point2(Vec2::new(x as f32 + 0.5, y as f32 + 0.5)) - 0.5;
                let (cell, part) = (from.floor(), from - from.floor());
                let (cx, cy) = (cell.x as i64, cell.y as i64);
                let upper = at(cx, cy) * (1.0 - part.x) + at(cx + 1, cy) * part.x;
                let lower = at(cx, cy + 1) * (1.0 - part.x) + at(cx + 1, cy + 1) * part.x;
                let value = upper * (1.0 - part.y) + lower * part.y;
                made.data[(y * self.width + x) as usize] = value.round() as u8;
            }
        }
        made.refresh_active();
        made
    }

    /// Combines a boolean region mask into `self` according to `mode`.
    fn apply_region_fn<F>(&mut self, mode: SelectionMode, mut inside: F)
    where
        F: FnMut(u32, u32) -> bool,
    {
        match mode {
            SelectionMode::Replace => {
                self.ensure_buffer();
                self.data.fill(0);
            }
            SelectionMode::Add => {
                if !self.active {
                    self.ensure_buffer();
                    self.data.fill(0);
                }
            }
            SelectionMode::Subtract => {
                if !self.active {
                    return;
                }
            }
        }

        for y in 0..self.height {
            let row = (y * self.width) as usize;
            for x in 0..self.width {
                if inside(x, y) {
                    let idx = row + x as usize;
                    match mode {
                        SelectionMode::Replace | SelectionMode::Add => self.data[idx] = 255,
                        SelectionMode::Subtract => self.data[idx] = 0,
                    }
                }
            }
        }
        self.refresh_active();
    }

    /// Selects an axis-aligned rectangle defined by two canvas points.
    pub fn select_rect(&mut self, p0: Vec2, p1: Vec2, mode: SelectionMode) {
        let size = Vec2::new(self.width as f32, self.height as f32);
        let (min, max) = rect_bounds(p0, p1);
        let (min_x, min_y) = (min.x.max(0.0) as u32, min.y.max(0.0) as u32);
        let max = max.clamp(Vec2::ZERO, size);
        let (max_x, max_y) = (max.x as u32, max.y as u32);
        if max_x <= min_x || max_y <= min_y {
            if mode == SelectionMode::Replace {
                self.deselect();
            }
            return;
        }
        self.apply_region_fn(mode, |x, y| x >= min_x && x < max_x && y >= min_y && y < max_y);
    }

    /// Selects an ellipse inscribed in the rectangle `(p0, p1)`.
    pub fn select_ellipse(&mut self, p0: Vec2, p1: Vec2, mode: SelectionMode) {
        let min_x = p0.x.min(p1.x);
        let min_y = p0.y.min(p1.y);
        let max_x = p0.x.max(p1.x);
        let max_y = p0.y.max(p1.y);
        let rx = (max_x - min_x) * 0.5;
        let ry = (max_y - min_y) * 0.5;
        if rx < 0.5 || ry < 0.5 {
            if mode == SelectionMode::Replace {
                self.deselect();
            }
            return;
        }
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let inv_rx2 = 1.0 / (rx * rx);
        let inv_ry2 = 1.0 / (ry * ry);

        self.apply_region_fn(mode, |x, y| {
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            dx * dx * inv_rx2 + dy * dy * inv_ry2 <= 1.0
        });
    }

    /// Selects a freehand closed polygon (lasso) via scanline even-odd rasterization.
    pub fn select_lasso(&mut self, points: &[Vec2], mode: SelectionMode) {
        if points.len() < 3 {
            if mode == SelectionMode::Replace {
                self.deselect();
            }
            return;
        }
        match mode {
            SelectionMode::Replace => {
                self.ensure_buffer();
                self.data.fill(0);
            }
            SelectionMode::Add => {
                if !self.active {
                    self.ensure_buffer();
                    self.data.fill(0);
                }
            }
            SelectionMode::Subtract => {
                if !self.active {
                    return;
                }
            }
        }

        let mut min_y = self.height as f32;
        let mut max_y = 0.0f32;
        for p in points {
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        let y_start = min_y.floor().clamp(0.0, self.height as f32) as u32;
        let y_end = max_y.ceil().clamp(0.0, self.height as f32) as u32;

        let n = points.len();
        let mut xs: Vec<f32> = Vec::with_capacity(32);

        for y in y_start..y_end {
            let sy = y as f32 + 0.5;
            xs.clear();
            for i in 0..n {
                let a = points[i];
                let b = points[(i + 1) % n];
                if (a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy) {
                    let t = (sy - a.y) / (b.y - a.y);
                    xs.push(a.x + t * (b.x - a.x));
                }
            }
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let row = (y * self.width) as usize;
            let mut k = 0;
            while k + 1 < xs.len() {
                let x0 = xs[k].ceil().clamp(0.0, self.width as f32) as u32;
                let x1 = xs[k + 1].floor().clamp(0.0, self.width as f32) as u32;
                for x in x0..x1.min(self.width) {
                    let idx = row + x as usize;
                    match mode {
                        SelectionMode::Replace | SelectionMode::Add => self.data[idx] = 255,
                        SelectionMode::Subtract => self.data[idx] = 0,
                    }
                }
                k += 2;
            }
        }
        self.refresh_active();
    }

    /// Selects a contiguous region matching the RGBA8 color at `(seed_x, seed_y)` within `tolerance ∈ [0, 1]`.
    pub fn select_magic_wand(
        &mut self,
        rgba_pixels: &[u8],
        seed_x: u32,
        seed_y: u32,
        tolerance: f32,
        mode: SelectionMode,
    ) {
        if seed_x >= self.width
            || seed_y >= self.height
            || rgba_pixels.len() < (self.width * self.height * 4) as usize
        {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let max_diff = (tolerance.clamp(0.0, 1.0) * 255.0).round() as i32;

        let seed_off = (seed_y as usize * w + seed_x as usize) * 4;
        let seed_px = [
            rgba_pixels[seed_off] as i32,
            rgba_pixels[seed_off + 1] as i32,
            rgba_pixels[seed_off + 2] as i32,
            rgba_pixels[seed_off + 3] as i32,
        ];

        let matches = |idx: usize| -> bool {
            let off = idx * 4;
            let dr = (rgba_pixels[off] as i32 - seed_px[0]).abs();
            let dg = (rgba_pixels[off + 1] as i32 - seed_px[1]).abs();
            let db = (rgba_pixels[off + 2] as i32 - seed_px[2]).abs();
            let da = (rgba_pixels[off + 3] as i32 - seed_px[3]).abs();
            dr.max(dg).max(db).max(da) <= max_diff
        };

        let mut visited = vec![false; w * h];
        let mut queue = VecDeque::new();
        let start = seed_y as usize * w + seed_x as usize;
        visited[start] = true;
        queue.push_back((seed_x as usize, seed_y as usize));

        while let Some((x, y)) = queue.pop_front() {
            if x > 0 {
                let n = y * w + (x - 1);
                if !visited[n] && matches(n) {
                    visited[n] = true;
                    queue.push_back((x - 1, y));
                }
            }
            if x + 1 < w {
                let n = y * w + (x + 1);
                if !visited[n] && matches(n) {
                    visited[n] = true;
                    queue.push_back((x + 1, y));
                }
            }
            if y > 0 {
                let n = (y - 1) * w + x;
                if !visited[n] && matches(n) {
                    visited[n] = true;
                    queue.push_back((x, y - 1));
                }
            }
            if y + 1 < h {
                let n = (y + 1) * w + x;
                if !visited[n] && matches(n) {
                    visited[n] = true;
                    queue.push_back((x, y + 1));
                }
            }
        }

        match mode {
            SelectionMode::Replace => {
                self.ensure_buffer();
                self.data.fill(0);
            }
            SelectionMode::Add => {
                if !self.active {
                    self.ensure_buffer();
                    self.data.fill(0);
                }
            }
            SelectionMode::Subtract => {
                if !self.active {
                    return;
                }
            }
        }

        for (i, &hit) in visited.iter().enumerate() {
            if hit {
                match mode {
                    SelectionMode::Replace | SelectionMode::Add => self.data[i] = 255,
                    SelectionMode::Subtract => self.data[i] = 0,
                }
            }
        }
        self.refresh_active();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_add_subtract_and_invert_work() {
        let mut sel = SelectionMask::new(64, 64);
        assert!(!sel.active);
        sel.select_rect(Vec2::new(10.0, 10.0), Vec2::new(30.0, 30.0), SelectionMode::Replace);
        assert!(sel.active);
        assert!(sel.is_selected(15, 15));
        assert!(!sel.is_selected(5, 5));

        sel.select_rect(Vec2::new(20.0, 20.0), Vec2::new(40.0, 40.0), SelectionMode::Add);
        assert!(sel.is_selected(35, 35));

        sel.select_rect(Vec2::new(10.0, 10.0), Vec2::new(20.0, 20.0), SelectionMode::Subtract);
        assert!(!sel.is_selected(15, 15));
        assert!(sel.is_selected(25, 25));

        sel.invert();
        assert!(sel.is_selected(5, 5));
        assert!(!sel.is_selected(25, 25));

        sel.deselect();
        assert!(!sel.active);
        assert!(sel.data.is_empty());
    }

    #[test]
    fn lasso_triangle_selects_interior() {
        let mut sel = SelectionMask::new(64, 64);
        let tri = vec![Vec2::new(10.0, 10.0), Vec2::new(50.0, 10.0), Vec2::new(30.0, 50.0)];
        sel.select_lasso(&tri, SelectionMode::Replace);
        assert!(sel.is_selected(30, 20));
        assert!(!sel.is_selected(12, 48));
    }

    #[test]
    fn magic_wand_respects_color_boundary() {
        let mut img = vec![0u8; 32 * 32 * 4];
        // Draw a solid black box wall from x=15..16
        for y in 0..32 {
            let off = (y * 32 + 15) * 4;
            img[off + 3] = 255;
        }
        let mut sel = SelectionMask::new(32, 32);
        sel.select_magic_wand(&img, 5, 5, 0.1, SelectionMode::Replace);
        assert!(sel.is_selected(2, 2));
        assert!(!sel.is_selected(15, 5));
        assert!(!sel.is_selected(25, 5));
    }
}
