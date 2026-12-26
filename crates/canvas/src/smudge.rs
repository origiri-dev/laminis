use std::collections::HashMap;

use laminis_brush::DabInstance;
use laminis_color::{BlendSpace, over};

use crate::selection::SelectionMask;
use crate::tile::{TILE_SIZE, TileCoord, tiles_for_rect};

/// Canvas color pickup and wet paint smearing, inspired by Krita's Color Smudge paintop.
///
/// It works on the pixels of the layer being painted: the canvas loads each tile a stroke
/// reaches ([`Self::load_tile`]) before its first dab there, and every dab is stamped into the
/// loaded tiles, so the next dab drags its paint forward without waiting for the GPU. The tiles
/// last for one stroke; the next one starts from the layer again, whatever changed it.
///
/// Stamps are round with the dab's hardness: tip and grain textures do not show in what is
/// picked up, which is an average over the dab anyway.
#[derive(Clone, Debug)]
pub struct ColorSmudgeEngine {
    width: u32,
    height: u32,
    blend_space: BlendSpace,
    /// Working values (premultiplied, in the blend space).
    tiles: HashMap<TileCoord, Vec<[f32; 4]>>,
}

impl ColorSmudgeEngine {
    pub fn new(width: u32, height: u32, blend_space: BlendSpace) -> Self {
        Self {
            width,
            height,
            blend_space,
            tiles: HashMap::new(),
        }
    }

    /// Forgets the paint: the stroke is over.
    pub fn clear(&mut self) {
        self.tiles = HashMap::new();
    }

    pub fn has_tile(&self, coord: TileCoord) -> bool {
        self.tiles.contains_key(&coord)
    }

    /// Takes the working values of a whole tile of the layer.
    pub fn load_tile(&mut self, coord: TileCoord, pixels: Vec<[f32; 4]>) {
        self.tiles.insert(coord, pixels);
    }

    /// The paint at a pixel; transparent where nothing is loaded.
    fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        let coord = TileCoord::new(x / TILE_SIZE, y / TILE_SIZE);
        self.tiles.get(&coord).map_or([0.0; 4], |pixels| {
            pixels[(y % TILE_SIZE * TILE_SIZE + x % TILE_SIZE) as usize]
        })
    }

    /// Samples the paint at `(cx, cy)` across `radius`.
    /// Returns a working value (premultiplied, in the blend space).
    pub fn sample_color(&self, cx: f32, cy: f32, radius: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }

        let r = radius.max(1.0);
        let offsets = [
            (0.0, 0.0, 2.0),
            (-r * 0.5, 0.0, 1.0),
            (r * 0.5, 0.0, 1.0),
            (0.0, -r * 0.5, 1.0),
            (0.0, r * 0.5, 1.0),
        ];

        let mut sum = [0.0f32; 4];
        let mut total = 0.0;
        for (dx, dy, weight) in offsets {
            let px = (cx + dx).floor().clamp(0.0, (self.width - 1) as f32) as u32;
            let py = (cy + dy).floor().clamp(0.0, (self.height - 1) as f32) as u32;
            for (sum, value) in sum.iter_mut().zip(self.pixel(px, py)) {
                *sum += value * weight;
            }
            total += weight;
        }
        sum.map(|c| c / total)
    }

    /// Mixes the dab's color with the paint under it, and stamps the result so that the next
    /// dabs drag it forward.
    ///
    /// `color_rate` is how much of the brush's own color a dab on opaque paint has. Thinner
    /// paint has less to pick up: over nothing, the brush keeps its color. `smudge_rate` is how
    /// much a dab takes over the transparency under it.
    pub fn blend_dab(
        &mut self,
        dab: &mut DabInstance,
        smudge_rate: f32,
        color_rate: f32,
        alpha_lock: bool,
        selection: &SelectionMask,
    ) {
        let smudge = smudge_rate.clamp(0.0, 1.0);
        let [x, y] = dab.position;
        let paint = self.sample_color(x, y, dab.radius * 0.4);
        let coverage = paint[3].clamp(0.0, 1.0);

        let [r, g, b, a] = dab.color;
        let picked = (1.0 - color_rate.clamp(0.0, 1.0)) * coverage;
        let [r, g, b] = if picked > 0.0 {
            // Straight colors in the blend space
            let brush = self.blend_space.from_srgb([r, g, b]);
            let mixed = std::array::from_fn(|c| {
                brush[c] * (1.0 - picked) + paint[c] / paint[3] * picked
            });
            self.blend_space.to_srgb(mixed).map(|c| c.clamp(0.0, 1.0))
        } else {
            [r, g, b]
        };
        let a = a * (1.0 - smudge * (1.0 - coverage));
        dab.color = [r, g, b, a.clamp(0.0, 1.0)];

        self.stamp(dab, alpha_lock, selection);
    }

    /// Lays the dab over the loaded paint, as far as the layer takes it.
    fn stamp(&mut self, dab: &DabInstance, alpha_lock: bool, selection: &SelectionMask) {
        let [r, g, b, dab_alpha] = dab.color;
        if dab.radius <= 0.0 || dab_alpha <= 0.001 {
            return;
        }
        let paint = self.blend_space.enter([r, g, b, 1.0]);
        let [cx, cy] = dab.position;
        let rad = dab.radius;
        let edge = dab.hardness.clamp(0.0, 1.0) * 0.999;

        let coords = tiles_for_rect(
            cx - rad,
            cy - rad,
            cx + rad,
            cy + rad,
            self.width,
            self.height,
        );
        for coord in coords {
            let Some(pixels) = self.tiles.get_mut(&coord) else {
                continue;
            };
            let (ox, oy) = coord.pixel_origin();
            // The dab's box within this tile
            let span = |center: f32, origin: u32, size: u32| {
                let end = (size - origin).min(TILE_SIZE) as f32;
                let lo = (center - rad - origin as f32).floor().clamp(0.0, end);
                let hi = (center + rad - origin as f32).ceil().clamp(0.0, end);
                lo as u32..hi as u32
            };
            for ty in span(cy, oy, self.height) {
                let dy = ((oy + ty) as f32 + 0.5 - cy) / rad;
                for tx in span(cx, ox, self.width) {
                    let dx = ((ox + tx) as f32 + 0.5 - cx) / rad;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist > 1.0 {
                        continue;
                    }
                    let falloff = 1.0 - ((dist - edge) / (1.0 - edge)).clamp(0.0, 1.0);
                    let selected = f32::from(selection.value_at(ox + tx, oy + ty)) / 255.0;
                    let alpha = dab_alpha * falloff * selected;
                    let below = &mut pixels[(ty * TILE_SIZE + tx) as usize];
                    let kept = if alpha_lock { below[3] } else { 1.0 };
                    *below = over(paint.map(|c| c * alpha * kept), *below)
                        .map(|c| c.clamp(0.0, 1.0));
                    if alpha_lock {
                        below[3] = kept;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::TILE_PIXELS;

    const TILE: TileCoord = TileCoord { tx: 0, ty: 0 };

    fn engine(paint: [f32; 4]) -> ColorSmudgeEngine {
        let mut engine = ColorSmudgeEngine::new(100, 100, BlendSpace::Srgb);
        engine.load_tile(TILE, vec![paint; TILE_PIXELS]);
        engine
    }

    fn dab(color: [f32; 4]) -> DabInstance {
        DabInstance::new([50.0, 50.0], 10.0, 0.8, color, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    }

    fn blend(engine: &mut ColorSmudgeEngine, dab: &mut DabInstance, smudge: f32, color: f32) {
        engine.blend_dab(dab, smudge, color, false, &SelectionMask::new(100, 100));
    }

    fn assert_near(got: [f32; 4], want: [f32; 4]) {
        let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.01);
        assert!(near, "{got:?} is not {want:?}");
    }

    #[test]
    fn a_dab_mixes_with_the_paint_under_it() {
        let mut dab = dab([0.0, 0.0, 1.0, 1.0]);
        blend(&mut engine([1.0, 0.0, 0.0, 1.0]), &mut dab, 0.5, 0.5);
        assert_near(dab.color, [0.5, 0.0, 0.5, 1.0]);
    }

    #[test]
    fn a_blender_only_moves_the_paint() {
        let mut dab = dab([1.0, 1.0, 1.0, 1.0]);
        blend(&mut engine([0.0, 1.0, 0.0, 1.0]), &mut dab, 1.0, 0.0);
        assert_near(dab.color, [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn over_nothing_the_brush_keeps_its_color() {
        let mut dab = dab([0.0, 0.0, 1.0, 1.0]);
        blend(&mut engine([0.0; 4]), &mut dab, 0.0, 0.3);
        assert_near(dab.color, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn the_next_dab_picks_up_what_the_last_one_put_down() {
        let mut engine = engine([0.0; 4]);
        blend(&mut engine, &mut dab([1.0, 0.0, 0.0, 1.0]), 0.0, 1.0);
        let mut next = dab([0.0, 0.0, 1.0, 1.0]);
        blend(&mut engine, &mut next, 0.0, 0.0);
        assert_near(next.color, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn what_the_layer_does_not_take_is_not_picked_up() {
        let mut outside = SelectionMask::new(100, 100);
        outside.select_rect(
            glam::Vec2::new(0.0, 0.0),
            glam::Vec2::new(10.0, 10.0),
            crate::selection::SelectionMode::Replace,
        );
        let all = SelectionMask::new(100, 100);
        for (alpha_lock, selection) in [(true, &all), (false, &outside)] {
            let mut engine = engine([0.0; 4]);
            engine.blend_dab(&mut dab([1.0, 0.0, 0.0, 1.0]), 0.0, 1.0, alpha_lock, selection);
            assert_near(engine.sample_color(50.0, 50.0, 4.0), [0.0; 4]);
        }
    }
}
