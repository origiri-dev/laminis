//! Brush tip image and seamless tileable paper grain texture definitions
//! and built-in procedural generators.

use serde::{Deserialize, Serialize};

/// Canonical resolution for GPU brush tip texture array layers (`256 × 256` R8Unorm).
pub const TIP_TEX_SIZE: u32 = 256;

/// Canonical resolution for GPU paper grain texture array layers (`256 × 256` R8Unorm).
pub const GRAIN_TEX_SIZE: u32 = 256;

/// Brush tip shape source.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BrushTipKind {
    /// Analytic smooth circle/ellipse with continuous hardness SDF.
    #[default]
    Round,
    /// Soft Gaussian airbrush falloff.
    Gaussian,
    /// Flat calligraphic chisel tip.
    FlatChisel,
    /// Custom or built-in grayscale alpha tip texture referenced by ID.
    Textured { id: String },
}

impl BrushTipKind {
    pub fn id_label(&self) -> String {
        match self {
            Self::Round => "round".into(),
            Self::Gaussian => "gaussian".into(),
            Self::FlatChisel => "flat_chisel".into(),
            Self::Textured { id } => id.clone(),
        }
    }

    pub fn from_id_label(label: &str) -> Self {
        match label {
            "round" | "Round" => Self::Round,
            "gaussian" | "Gaussian" => Self::Gaussian,
            "flat_chisel" | "FlatChisel" | "Chisel" => Self::FlatChisel,
            other => Self::Textured {
                id: other.to_string(),
            },
        }
    }

    /// Procedural fallback `tip_mode` value for `DabInstance`.
    pub fn procedural_tip_mode(&self) -> f32 {
        match self {
            Self::Round => 0.0,
            Self::Gaussian => 2.0,
            Self::FlatChisel => 3.0,
            Self::Textured { .. } => 0.0,
        }
    }
}

/// World-locked paper grain texture source.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PaperGrainKind {
    #[default]
    None,
    /// Legacy procedural coordinate hash tooth.
    Procedural,
    /// Seamless tileable grayscale paper texture referenced by ID.
    Textured { id: String },
}

impl PaperGrainKind {
    pub fn id_label(&self) -> String {
        match self {
            Self::None => "none".into(),
            Self::Procedural => "procedural".into(),
            Self::Textured { id } => id.clone(),
        }
    }

    pub fn from_id_label(label: &str) -> Self {
        match label {
            "none" | "None" | "" => Self::None,
            "procedural" | "Procedural" => Self::Procedural,
            other => Self::Textured {
                id: other.to_string(),
            },
        }
    }
}

/// Single-channel grayscale alpha mask (`0 = transparent`, `255 = opaque`)
/// ready to upload into a GPU `R8Unorm` `Texture2DArray` layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrayscaleTexture {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub alpha: Vec<u8>,
}

impl GrayscaleTexture {
    pub fn from_luma8(
        id: impl Into<String>,
        name: impl Into<String>,
        width: u32,
        height: u32,
        alpha: Vec<u8>,
    ) -> Self {
        assert_eq!(
            alpha.len(),
            (width * height) as usize,
            "alpha buffer length must equal width * height"
        );
        Self {
            id: id.into(),
            name: name.into(),
            width,
            height,
            alpha,
        }
    }

    /// A tip from a picture (straight RGBA): its opaque parts, or its dark ones where all of it
    /// is opaque. What is empty around it is cut off, and it is square and of the tips' size.
    /// `None` if nothing is on the picture.
    pub fn tip_from_rgba(
        id: impl Into<String>,
        name: impl Into<String>,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Option<Self> {
        let (w, h) = (width as usize, height as usize);
        let pixels = rgba.get(..w * h * 4)?.chunks_exact(4);
        let opaque = pixels.clone().all(|p| p[3] == 255);
        let ink: Vec<u8> = pixels
            .map(|p| {
                let [r, g, b] = [p[0], p[1], p[2]].map(u32::from);
                let luma = (r * 54 + g * 183 + b * 19) >> 8;
                if opaque { 255 - luma as u8 } else { p[3] }
            })
            .collect();
        let inked = |x: usize, y: usize| ink[y * w + x] > 2;
        let left = (0..w).find(|&x| (0..h).any(|y| inked(x, y)))?;
        let right = (0..w).rfind(|&x| (0..h).any(|y| inked(x, y)))? + 1;
        let top = (0..h).find(|&y| (0..w).any(|x| inked(x, y)))?;
        let bottom = (0..h).rfind(|&y| (0..w).any(|x| inked(x, y)))? + 1;

        let side = (right - left).max(bottom - top) as f32;
        let corner_x = (left + right) as f32 / 2.0 - side / 2.0;
        let corner_y = (top + bottom) as f32 / 2.0 - side / 2.0;
        let scale = side / TIP_TEX_SIZE as f32;
        // Each pixel is the average of a grid of points in what it stands for
        let points = (scale.ceil() as u32).clamp(1, 16);
        let mut alpha = Vec::with_capacity((TIP_TEX_SIZE * TIP_TEX_SIZE) as usize);
        for y in 0..TIP_TEX_SIZE {
            for x in 0..TIP_TEX_SIZE {
                let mut sum = 0.0;
                for n in 0..points * points {
                    let at = |pixel: u32, n: u32| {
                        (pixel as f32 + (n as f32 + 0.5) / points as f32) * scale
                    };
                    let px = corner_x + at(x, n % points);
                    let py = corner_y + at(y, n / points);
                    if px >= 0.0 && py >= 0.0 && (px as usize) < w && (py as usize) < h {
                        sum += f32::from(ink[py as usize * w + px as usize]);
                    }
                }
                alpha.push((sum / (points * points) as f32).round() as u8);
            }
        }
        Some(Self::from_luma8(id, name, TIP_TEX_SIZE, TIP_TEX_SIZE, alpha))
    }

    /// This texture at half its size, each pixel the average of four.
    pub fn halved(&self) -> Self {
        let (w, h) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let at = |x: u32, y: u32| {
            let (x, y) = (x.min(self.width - 1), y.min(self.height - 1));
            u32::from(self.alpha[(y * self.width + x) as usize])
        };
        let alpha = (0..w * h).map(|n| {
            let (x, y) = (n % w * 2, n / w * 2);
            ((at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) / 4) as u8
        });
        Self::from_luma8(self.id.clone(), self.name.clone(), w, h, alpha.collect())
    }

    /// Resamples this texture to `target_w × target_h` using bilinear filtering.
    pub fn resized(&self, target_w: u32, target_h: u32) -> Self {
        if self.width == target_w && self.height == target_h {
            return self.clone();
        }
        let mut out = vec![0u8; (target_w * target_h) as usize];
        let sw = self.width.max(1) as f32;
        let sh = self.height.max(1) as f32;
        for y in 0..target_h {
            let fy = ((y as f32 + 0.5) * sh / target_h as f32 - 0.5).clamp(0.0, sh - 1.0);
            let y0 = (fy.floor() as u32).min(self.height - 1);
            let y1 = (y0 + 1).min(self.height - 1);
            let ty = fy - y0 as f32;
            for x in 0..target_w {
                let fx = ((x as f32 + 0.5) * sw / target_w as f32 - 0.5).clamp(0.0, sw - 1.0);
                let x0 = (fx.floor() as u32).min(self.width - 1);
                let x1 = (x0 + 1).min(self.width - 1);
                let tx = fx - x0 as f32;

                let p00 = self.alpha[(y0 * self.width + x0) as usize] as f32;
                let p10 = self.alpha[(y0 * self.width + x1) as usize] as f32;
                let p01 = self.alpha[(y1 * self.width + x0) as usize] as f32;
                let p11 = self.alpha[(y1 * self.width + x1) as usize] as f32;
                let top = p00 + (p10 - p00) * tx;
                let bot = p01 + (p11 - p01) * tx;
                let val = top + (bot - top) * ty;
                out[(y * target_w + x) as usize] = val.clamp(0.0, 255.0) as u8;
            }
        }
        Self {
            id: self.id.clone(),
            name: self.name.clone(),
            width: target_w,
            height: target_h,
            alpha: out,
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

#[inline]
fn hash_2d(ix: u32, iy: u32, seed: u32) -> f32 {
    hash_u32(ix.wrapping_mul(374_761_393) ^ iy.wrapping_mul(668_265_263) ^ seed.wrapping_mul(2_246_822_519))
}

/// Tileable periodic value noise with integer period `period`.
fn tileable_value_noise(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let p = period as i32;
    let ix0 = x0.rem_euclid(p) as u32;
    let iy0 = y0.rem_euclid(p) as u32;
    let ix1 = (x0 + 1).rem_euclid(p) as u32;
    let iy1 = (y0 + 1).rem_euclid(p) as u32;

    let n00 = hash_2d(ix0, iy0, seed);
    let n10 = hash_2d(ix1, iy0, seed);
    let n01 = hash_2d(ix0, iy1, seed);
    let n11 = hash_2d(ix1, iy1, seed);

    let top = n00 + (n10 - n00) * sx;
    let bot = n01 + (n11 - n01) * sx;
    top + (bot - top) * sy
}

/// Tileable multi-octave fBM in `[0.0, 1.0]`.
fn tileable_fbm(u: f32, v: f32, base_period: u32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    let mut period = base_period;
    for oct in 0..octaves {
        sum += tileable_value_noise(u, v, period, seed + oct * 97) * amp;
        norm += amp;
        amp *= 0.5;
        period = period.saturating_mul(2);
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

/// Generates all built-in grayscale brush tip images (`256 × 256`).
pub fn builtin_tip_textures() -> Vec<GrayscaleTexture> {
    vec![
        generate_bristle_tip(),
        generate_chalk_tip(),
        generate_flat_bristle_tip(),
        generate_splatter_tip(),
        generate_knife_tip(),
        generate_wet_blot_tip(),
        generate_flat_hair_tip(),
    ]
}

/// Generates all built-in seamless tileable paper grain textures (`256 × 256`).
pub fn builtin_grain_textures() -> Vec<GrayscaleTexture> {
    vec![
        generate_sketch_tooth_grain(),
        generate_watercolor_cold_press_grain(),
        generate_canvas_weave_grain(),
    ]
}

/// 1. Round Bristle Cluster (expressive painterly brush hair bundle)
fn generate_bristle_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    let bristles: Vec<(f32, f32, f32, f32)> = (0..64u32)
        .map(|i| {
            let angle = hash_u32(i * 13 + 1) * std::f32::consts::TAU;
            let dist = hash_u32(i * 17 + 3).sqrt() * 0.78;
            let radius = 0.07 + hash_u32(i * 23 + 7) * 0.11;
            let strength = 0.55 + hash_u32(i * 29 + 11) * 0.45;
            (angle.cos() * dist, angle.sin() * dist, radius, strength)
        })
        .collect();

    for y in 0..n {
        let ny = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        for x in 0..n {
            let nx = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let r_outer = (nx * nx + ny * ny).sqrt();
            if r_outer >= 1.0 {
                continue;
            }
            let envelope = 1.0 - smoothstep(0.75, 1.0, r_outer);
            let mut val = 0.0f32;
            for &(bx, by, br, bs) in &bristles {
                let d = ((nx - bx).powi(2) + (ny - by).powi(2)).sqrt() / br;
                if d < 1.0 {
                    let contrib = (1.0 - smoothstep(0.25, 1.0, d)) * bs;
                    val = val.max(contrib);
                }
            }
            let final_a = (val * envelope).clamp(0.0, 1.0);
            alpha[(y * n + x) as usize] = (final_a * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("bristle", "Bristle Cluster", n, n, alpha)
}

/// 2. Organic Chalk / Charcoal tip (grainy irregular core & crumbled edges)
fn generate_chalk_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        let ny = v * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let nx = u * 2.0 - 1.0;
            let r = (nx * nx + ny * ny).sqrt();
            if r >= 1.0 {
                continue;
            }
            let coarse = tileable_fbm(u, v, 6, 3, 101);
            let fine = tileable_fbm(u, v, 24, 3, 211);
            let edge = 1.0 - smoothstep(0.45 + coarse * 0.35, 0.98, r);
            let grain = smoothstep(0.22, 0.78, fine * 0.65 + coarse * 0.35);
            let val = (edge * (0.35 + 0.65 * grain)).clamp(0.0, 1.0);
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("chalk", "Chalk / Charcoal", n, n, alpha)
}

/// 3. Flat Oil Bristle (broad rectangular bristle rows for impasto oil painting)
fn generate_flat_bristle_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    let strands = 26u32;
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        let ny = v * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let nx = u * 2.0 - 1.0;
            // Rounded rectangle envelope (wider horizontally)
            let dx = (nx.abs() - 0.78).max(0.0);
            let dy = (ny.abs() - 0.36).max(0.0);
            let box_dist = (dx * dx + dy * dy).sqrt();
            if box_dist >= 0.22 {
                continue;
            }
            let env = 1.0 - smoothstep(0.08, 0.22, box_dist);
            // Individual hair strands along X with slight organic noise
            let strand_phase = (u * strands as f32) * std::f32::consts::TAU;
            let strand_wave = 0.5 + 0.5 * strand_phase.sin();
            let variation = tileable_fbm(u, v, 10, 3, 307);
            let val = (env * (0.45 + 0.45 * strand_wave) * (0.65 + 0.45 * variation)).clamp(0.0, 1.0);
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("flat_bristle", "Flat Oil Bristle", n, n, alpha)
}

/// 4. Ink Splatter / Spray droplets
fn generate_splatter_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    let drops: Vec<(f32, f32, f32)> = (0..42u32)
        .map(|i| {
            let a = hash_u32(i * 31 + 5) * std::f32::consts::TAU;
            let d = hash_u32(i * 37 + 9).sqrt() * 0.85;
            let r = 0.03 + hash_u32(i * 41 + 13).powi(2) * 0.16;
            (a.cos() * d, a.sin() * d, r)
        })
        .collect();

    for y in 0..n {
        let ny = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        for x in 0..n {
            let nx = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let mut val = 0.0f32;
            for &(dx, dy, dr) in &drops {
                let d = ((nx - dx).powi(2) + (ny - dy).powi(2)).sqrt() / dr;
                if d < 1.0 {
                    val = val.max(1.0 - smoothstep(0.55, 1.0, d));
                }
            }
            alpha[(y * n + x) as usize] = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("splatter", "Ink Splatter", n, n, alpha)
}

/// 5. Painting knife: a thin straight blade that leaves streaks where the paint is thin on it
fn generate_knife_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        let ny = v * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let nx = u * 2.0 - 1.0;
            let blade = (1.0 - smoothstep(0.93, 0.98, nx.abs()))
                * (1.0 - smoothstep(0.2, 0.26, ny.abs()));
            // The same along the whole width of the blade, so that it streaks
            let load = tileable_fbm(u, 0.5, 14, 3, 811);
            let val = blade * smoothstep(0.24, 0.46, load);
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("knife", "Painting Knife", n, n, alpha)
}

/// 6. Wet blot: soft paint with an uneven outline, as it runs into wet paper
fn generate_wet_blot_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        let ny = v * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let nx = u * 2.0 - 1.0;
            let r = (nx * nx + ny * ny).sqrt();
            let outline = 0.55 + 0.45 * tileable_fbm(u, v, 5, 4, 907);
            let val = 1.0 - smoothstep(0.35, 1.0, r / outline.max(0.1));
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("wet_blot", "Wet Blot", n, n, alpha)
}

/// 7. Flat hair: a wide brush whose tufts are uneven, wide enough to show in small sizes
fn generate_flat_hair_tip() -> GrayscaleTexture {
    let n = TIP_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        let ny = v * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let nx = u * 2.0 - 1.0;
            let tuft = tileable_fbm(u, 0.25, 11, 2, 1013);
            // Tufts end unevenly
            let length = 0.3 + 0.22 * tileable_fbm(u, 0.75, 16, 2, 1061);
            let val = (1.0 - smoothstep(0.86, 0.98, nx.abs()))
                * (1.0 - smoothstep(length - 0.12, length, ny.abs()))
                * (0.12 + 0.88 * smoothstep(0.25, 0.7, tuft));
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("flat_hair", "Flat Hair", n, n, alpha)
}

/// Paper Grain 1: Sketchbook paper tooth (high-frequency fine tooth for pencil/charcoal)
fn generate_sketch_tooth_grain() -> GrayscaleTexture {
    let n = GRAIN_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = y as f32 / n as f32;
        for x in 0..n {
            let u = x as f32 / n as f32;
            let fine = tileable_fbm(u, v, 32, 3, 503);
            let mid = tileable_fbm(u, v, 12, 2, 541);
            let combined = (fine * 0.72 + mid * 0.28).clamp(0.0, 1.0);
            let tooth = smoothstep(0.18, 0.85, combined);
            alpha[(y * n + x) as usize] = (tooth * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("sketch_tooth", "Sketchbook Tooth", n, n, alpha)
}

/// Paper Grain 2: Cold-press watercolor paper (medium dimpled cotton fiber bumps)
fn generate_watercolor_cold_press_grain() -> GrayscaleTexture {
    let n = GRAIN_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    for y in 0..n {
        let v = y as f32 / n as f32;
        for x in 0..n {
            let u = x as f32 / n as f32;
            let broad = tileable_fbm(u, v, 8, 4, 607);
            let dimple = tileable_fbm(u, v, 20, 3, 643);
            let combined = (broad * 0.55 + dimple * 0.45).clamp(0.0, 1.0);
            let tooth = smoothstep(0.22, 0.82, combined);
            alpha[(y * n + x) as usize] = (tooth * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("watercolor_cold_press", "Watercolor Cold-Press", n, n, alpha)
}

/// Paper Grain 3: Woven oil canvas (orthogonal linen warp/weft with organic fiber variation)
fn generate_canvas_weave_grain() -> GrayscaleTexture {
    let n = GRAIN_TEX_SIZE;
    let mut alpha = vec![0u8; (n * n) as usize];
    let threads = 32.0f32;
    for y in 0..n {
        let v = y as f32 / n as f32;
        let wy = (v * threads * std::f32::consts::TAU).sin();
        for x in 0..n {
            let u = x as f32 / n as f32;
            let wx = (u * threads * std::f32::consts::TAU).sin();
            let weave = 0.5 + 0.25 * wx + 0.25 * wy + 0.12 * (wx * wy);
            let fiber = tileable_fbm(u, v, 16, 3, 709);
            let val = (weave * 0.72 + fiber * 0.28).clamp(0.0, 1.0);
            alpha[(y * n + x) as usize] = (val * 255.0 + 0.5) as u8;
        }
    }
    GrayscaleTexture::from_luma8("canvas_weave", "Canvas Weave", n, n, alpha)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_textures_have_valid_dimensions_and_nonempty_alpha() {
        let tips = builtin_tip_textures();
        assert_eq!(tips.len(), 7);
        for t in &tips {
            assert_eq!(t.width, TIP_TEX_SIZE);
            assert_eq!(t.height, TIP_TEX_SIZE);
            assert!(t.alpha.iter().any(|&a| a > 128), "tip {} should have opaque pixels", t.id);
        }

        let grains = builtin_grain_textures();
        assert_eq!(grains.len(), 3);
        for g in &grains {
            assert_eq!(g.width, GRAIN_TEX_SIZE);
            assert_eq!(g.height, GRAIN_TEX_SIZE);
            let min_v = *g.alpha.iter().min().unwrap();
            let max_v = *g.alpha.iter().max().unwrap();
            assert!(max_v > min_v + 40, "grain {} should have visible contrast", g.id);
        }
    }

    #[test]
    fn a_picture_becomes_a_tip() {
        // A dark bar on white, and the same on nothing
        for opaque in [true, false] {
            let picture: Vec<u8> = (0..400u32 * 300)
                .flat_map(|n| {
                    let (x, y) = (n % 400, n / 400);
                    let bar = (100..300).contains(&x) && (100..150).contains(&y);
                    match (bar, opaque) {
                        (true, _) => [0, 0, 0, 255],
                        (false, true) => [255; 4],
                        (false, false) => [0; 4],
                    }
                })
                .collect();
            let tip = GrayscaleTexture::tip_from_rgba("bar", "Bar", 400, 300, &picture).unwrap();
            let at = |x: u32, y: u32| tip.alpha[(y * TIP_TEX_SIZE + x) as usize];
            // As wide as the tip, a quarter as high, in the middle
            assert_eq!([at(2, 128), at(253, 128), at(128, 100), at(128, 155)], [255; 4]);
            assert_eq!([at(128, 90), at(128, 165)], [0; 2]);
        }
        assert!(GrayscaleTexture::tip_from_rgba("no", "No", 2, 2, &[255; 16]).is_none());
    }
}
