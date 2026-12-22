//! Flood Fill (Bucket) algorithm with tolerance, morphological gap closing,
//! area scaling (expand/shrink), reference layer selection, and selection mask clipping.

use std::collections::VecDeque;

use crate::selection::SelectionMask;

/// Which layers determine fill boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FillReference {
    ActiveLayer,
    ReferenceLayers,
    #[default]
    AllVisibleLayers,
}

impl FillReference {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ActiveLayer => "active",
            Self::ReferenceLayers => "reference",
            Self::AllVisibleLayers => "visible",
        }
    }

    pub fn from_str_id(s: &str) -> Self {
        match s {
            "active" => Self::ActiveLayer,
            "reference" => Self::ReferenceLayers,
            _ => Self::AllVisibleLayers,
        }
    }
}

/// Configurable Flood Fill (Bucket tool) parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillSettings {
    /// Color matching tolerance in `[0.0, 1.0]` (0.15 ≈ 38/255).
    pub tolerance: f32,
    /// Post-fill dilation (`> 0`) or erosion (`< 0`) in pixels to avoid anti-aliasing halos.
    pub area_scaling: i32,
    /// Morphological gap-close radius in pixels (`0..=8`) to prevent leaking through lineart gaps.
    pub gap_close: u32,
    /// Which layer(s) are sampled as boundary reference.
    pub reference: FillReference,
}

impl Default for FillSettings {
    fn default() -> Self {
        Self {
            tolerance: 0.15,
            area_scaling: 1,
            gap_close: 0,
            reference: FillReference::AllVisibleLayers,
        }
    }
}

/// Computes a binary fill mask (`Vec<u8>`, `0` or `255`) for `width × height` RGBA8 `ref_rgba`
/// starting from `(seed_x, seed_y)`, optionally clipped to `selection`.
///
/// Returns `None` if `(seed_x, seed_y)` is out of bounds or outside an active selection.
pub fn compute_flood_fill_mask(
    ref_rgba: &[u8],
    width: u32,
    height: u32,
    seed_x: u32,
    seed_y: u32,
    settings: &FillSettings,
    selection: Option<&SelectionMask>,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || seed_x >= width || seed_y >= height {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    if ref_rgba.len() < w * h * 4 {
        return None;
    }
    if let Some(sel) = selection {
        if sel.active && !sel.is_selected(seed_x, seed_y) {
            return None;
        }
    }

    let max_diff = (settings.tolerance.clamp(0.0, 1.0) * 255.0).round() as i32;
    let seed_off = (seed_y as usize * w + seed_x as usize) * 4;
    let seed_px = [
        ref_rgba[seed_off] as i32,
        ref_rgba[seed_off + 1] as i32,
        ref_rgba[seed_off + 2] as i32,
        ref_rgba[seed_off + 3] as i32,
    ];

    // 1. Build passable map (1 = matches seed color & inside selection, 0 = barrier)
    let mut barrier = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let off = idx * 4;
            let dr = (ref_rgba[off] as i32 - seed_px[0]).abs();
            let dg = (ref_rgba[off + 1] as i32 - seed_px[1]).abs();
            let db = (ref_rgba[off + 2] as i32 - seed_px[2]).abs();
            let da = (ref_rgba[off + 3] as i32 - seed_px[3]).abs();
            let is_match = dr.max(dg).max(db).max(da) <= max_diff;
            let in_sel = selection.map_or(true, |s| !s.active || s.is_selected(x as u32, y as u32));
            if !is_match || !in_sel {
                barrier[idx] = 1;
            }
        }
    }

    // 2. Optional morphological closing on barrier map to seal tiny lineart gaps
    let gap_r = settings.gap_close.min(8) as usize;
    if gap_r > 0 {
        let dilated = morph_dilate(&barrier, w, h, gap_r);
        barrier = morph_erode(&dilated, w, h, gap_r);
        // Ensure seed itself stays passable
        barrier[seed_y as usize * w + seed_x as usize] = 0;
    }

    // 3. Scanline BFS flood fill from seed
    let mut mask = vec![0u8; w * h];
    let mut queue = VecDeque::with_capacity(4096);
    let start_idx = seed_y as usize * w + seed_x as usize;
    if barrier[start_idx] != 0 {
        return None;
    }
    mask[start_idx] = 255;
    queue.push_back((seed_x as usize, seed_y as usize));

    while let Some((sx, y)) = queue.pop_front() {
        let row = y * w;
        // Walk left to span start
        let mut lx = sx;
        while lx > 0 && barrier[row + lx - 1] == 0 && mask[row + lx - 1] == 0 {
            lx -= 1;
            mask[row + lx] = 255;
        }
        // Walk right to span end
        let mut rx = sx;
        while rx + 1 < w && barrier[row + rx + 1] == 0 && mask[row + rx + 1] == 0 {
            rx += 1;
            mask[row + rx] = 255;
        }
        // Queue contiguous runs on rows y-1 and y+1
        for ny in [y.wrapping_sub(1), y + 1] {
            if ny >= h {
                continue;
            }
            let nrow = ny * w;
            let mut in_run = false;
            for x in lx..=rx {
                let nidx = nrow + x;
                if barrier[nidx] == 0 && mask[nidx] == 0 {
                    if !in_run {
                        mask[nidx] = 255;
                        queue.push_back((x, ny));
                        in_run = true;
                    }
                } else {
                    in_run = false;
                }
            }
        }
    }

    // 4. Optional area scaling (expand > 0 or shrink < 0)
    let scale = settings.area_scaling.clamp(-6, 8);
    if scale > 0 {
        mask = morph_dilate(&mask, w, h, scale as usize);
    } else if scale < 0 {
        mask = morph_erode(&mask, w, h, (-scale) as usize);
    }

    // Re-clip strictly against active selection after area scaling
    if let Some(sel) = selection {
        if sel.active {
            for (m, &sv) in mask.iter_mut().zip(sel.data.iter()) {
                if sv < 128 {
                    *m = 0;
                }
            }
        }
    }

    Some(mask)
}

/// Fast separable box dilation (Chebyshev radius `r`) on a `w × h` binary byte map.
fn morph_dilate(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    let mut out = vec![0u8; w * h];

    // Horizontal pass with sliding count
    for y in 0..h {
        let row = y * w;
        let mut count = 0usize;
        for x in 0..=r.min(w - 1) {
            if src[row + x] > 0 {
                count += 1;
            }
        }
        for x in 0..w {
            if count > 0 {
                tmp[row + x] = 255;
            }
            if x + r + 1 < w && src[row + x + r + 1] > 0 {
                count += 1;
            }
            if x >= r && src[row + x - r] > 0 {
                count -= 1;
            }
        }
    }

    // Vertical pass with sliding count
    for x in 0..w {
        let mut count = 0usize;
        for y in 0..=r.min(h - 1) {
            if tmp[y * w + x] > 0 {
                count += 1;
            }
        }
        for y in 0..h {
            if count > 0 {
                out[y * w + x] = 255;
            }
            if y + r + 1 < h && tmp[(y + r + 1) * w + x] > 0 {
                count += 1;
            }
            if y >= r && tmp[(y - r) * w + x] > 0 {
                count -= 1;
            }
        }
    }

    out
}

/// Fast separable box erosion (Chebyshev radius `r`) on a `w × h` binary byte map.
fn morph_erode(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    let mut out = vec![0u8; w * h];

    for y in 0..h {
        let row = y * w;
        let mut zeros = 0usize;
        for x in 0..=r.min(w - 1) {
            if src[row + x] == 0 {
                zeros += 1;
            }
        }
        for x in 0..w {
            if zeros == 0 {
                tmp[row + x] = 255;
            }
            if x + r + 1 < w && src[row + x + r + 1] == 0 {
                zeros += 1;
            }
            if x >= r && src[row + x - r] == 0 {
                zeros -= 1;
            }
        }
    }

    for x in 0..w {
        let mut zeros = 0usize;
        for y in 0..=r.min(h - 1) {
            if tmp[y * w + x] == 0 {
                zeros += 1;
            }
        }
        for y in 0..h {
            if zeros == 0 {
                out[y * w + x] = 255;
            }
            if y + r + 1 < h && tmp[(y + r + 1) * w + x] == 0 {
                zeros += 1;
            }
            if y >= r && tmp[(y - r) * w + x] == 0 {
                zeros -= 1;
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flood_fill_stops_at_box_wall_and_expands_by_area_scaling() {
        let w = 32u32;
        let h = 32u32;
        let mut img = vec![0u8; (w * h * 4) as usize];
        // Draw opaque black rectangle perimeter at x=8..24, y=8..24
        for i in 8..=24 {
            for &(x, y) in &[(i, 8), (i, 24), (8, i), (24, i)] {
                let off = ((y * w + x) * 4) as usize;
                img[off + 3] = 255;
            }
        }

        let settings = FillSettings {
            tolerance: 0.1,
            area_scaling: 1,
            gap_close: 0,
            reference: FillReference::ActiveLayer,
        };
        let mask = compute_flood_fill_mask(&img, w, h, 16, 16, &settings, None).unwrap();
        assert_eq!(mask[(16 * w + 16) as usize], 255);
        // Area scaling +1 tucks 1px onto the lineart edge (x=8) without leaking to x=7
        assert_eq!(mask[(16 * w + 8) as usize], 255);
        assert_eq!(mask[(16 * w + 7) as usize], 0);
    }

    #[test]
    fn gap_close_seals_small_lineart_gap() {
        let w = 32u32;
        let h = 32u32;
        let mut img = vec![0u8; (w * h * 4) as usize];
        // Vertical wall at x=16 with a 2px gap at y=15,16
        for y in 0..h {
            if y == 15 || y == 16 {
                continue;
            }
            let off = ((y * w + 16) * 4) as usize;
            img[off + 3] = 255;
        }

        // Without gap close, fill leaks to right half (x=24)
        let no_gap = FillSettings {
            tolerance: 0.1,
            area_scaling: 0,
            gap_close: 0,
            reference: FillReference::ActiveLayer,
        };
        let leaked = compute_flood_fill_mask(&img, w, h, 4, 15, &no_gap, None).unwrap();
        assert_eq!(leaked[(15 * w + 24) as usize], 255);

        // With gap_close = 2, the 2px gap is sealed and right half stays unfilled!
        let sealed_cfg = FillSettings {
            tolerance: 0.1,
            area_scaling: 0,
            gap_close: 2,
            reference: FillReference::ActiveLayer,
        };
        let sealed = compute_flood_fill_mask(&img, w, h, 4, 15, &sealed_cfg, None).unwrap();
        assert_eq!(sealed[(15 * w + 4) as usize], 255);
        assert_eq!(sealed[(15 * w + 24) as usize], 0);
    }
}
