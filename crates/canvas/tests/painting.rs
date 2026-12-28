//! Strokes on real layers, and undoing them and what was done to the layers.
//! Skipped without a GPU adapter.

use glam::{IVec2, Vec2};
use laminis_brush::{
    BrushEffect, BrushLibrary, BrushSettings, DabInstance, builtin_grain_textures,
    builtin_tip_textures,
};
use laminis_canvas::{
    BrushPreviewer, Canvas, Direction, FillReference, FillSettings, Gradient, GradientKind, LayerKind, LayerPart, PixelFormat, Placement, SelectionMask, SelectionMode, SetText, StrokeStyle, TILE_SIZE, Text, TileCoord, TileSlot, TransformParams, Writing, families,
};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const NOTHING: [f32; 4] = [0.0; 4];
/// On the corner of four tiles.
const AT: f32 = TILE_SIZE as f32;

struct Doc {
    device: wgpu::Device,
    queue: wgpu::Queue,
    canvas: Canvas,
}

impl Doc {
    fn all() -> Vec<Self> {
        PixelFormat::all().filter_map(Self::new).collect()
    }

    fn new(format: PixelFormat) -> Option<Self> {
        let instance = wgpu::Instance::default();
        let options = wgpu::RequestAdapterOptions::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            eprintln!("no GPU adapter: skipped");
            return None;
        };
        let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
        let (device, queue) = pollster::block_on(device).unwrap();
        let size = TILE_SIZE * 2;
        let display = wgpu::TextureFormat::Rgba8Unorm;
        let canvas = Canvas::new(&device, size, size, display, format);
        Some(Self {
            device,
            queue,
            canvas,
        })
    }

    fn submit(&mut self, record: impl FnOnce(&mut Self, &mut wgpu::CommandEncoder)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        record(self, &mut encoder);
        self.queue.submit([encoder.finish()]);
    }

    /// One stroke of dabs on the spot, mixing `color_rate` of its color.
    fn stroke(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color: [f32; 4],
        dabs: usize,
        color_rate: f32,
        opacity: f32,
    ) {
        let dab = DabInstance::new([AT, AT], 20.0, 1.0, color, 0.0, 0.0, 1.0, 1.0, 0.0);
        self.canvas.begin_stroke(StrokeStyle {
            opacity,
            ..Default::default()
        });
        for _ in 0..dabs {
            self.canvas.render_dabs_with_smudge(
                &self.device,
                &self.queue,
                encoder,
                &[dab],
                0.0,
                color_rate,
            );
        }
        self.canvas.commit_stroke(&self.device, encoder);
    }

    fn paint(&mut self, color: [f32; 4]) {
        self.submit(|doc, encoder| doc.stroke(encoder, color, 1, 1.0, 1.0));
    }

    /// The straight sRGB color of a layer where the strokes are.
    fn color(&self, layer: usize) -> [f32; 4] {
        let tile = TileCoord::new(1, 1);
        let Some(slot) = self.canvas.layers[layer].tiles.get_slot(tile) else {
            return NOTHING;
        };
        let raw = self.canvas.read_slot_raw(&self.device, &self.queue, slot);
        let format = self.canvas.pixel_format();
        let first = format.decode(&raw)[0];
        format.blend_space.leave_u8(first).map(|c| f32::from(c) / 255.0)
    }

    #[track_caller]
    fn assert_color(&self, layer: usize, want: [f32; 4]) {
        let got = self.color(layer);
        let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.02);
        assert!(near, "{:?}: {got:?} is not {want:?}", self.canvas.pixel_format());
    }

    /// The straight sRGB pixels of the first layer along the row through the strokes.
    fn row(&self) -> Vec<[f32; 4]> {
        let pixels = self.canvas.read_layer_pixels(0, &self.device, &self.queue);
        let width = (TILE_SIZE * 2 * 4) as usize;
        pixels[width * AT as usize..][..width]
            .chunks_exact(4)
            .map(|p| std::array::from_fn(|c| f32::from(p[c]) / 255.0))
            .collect()
    }

    /// Red on the left half, blue on the right one.
    fn halves(&mut self) {
        let size = TILE_SIZE * 2;
        let pixels: Vec<u8> = (0..size * size)
            .flat_map(|n| {
                if n % size < TILE_SIZE {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        self.canvas.write_layer_pixels(0, &self.device, &self.queue, &pixels);
    }

    /// A stroke of `brush` with a hard round tip from one x to another, in one or many batches.
    fn drag(&mut self, brush: &BrushSettings, from: f32, to: f32, batch: usize) {
        let steps = 40;
        let dabs: Vec<DabInstance> = (0..=steps)
            .map(|n| {
                let x = from + (to - from) * n as f32 / steps as f32;
                DabInstance::new([x, AT], 20.0, 1.0, RED, 0.0, 0.0, 1.0, 1.0, 0.0)
            })
            .collect();
        self.canvas.begin_stroke(StrokeStyle::of(brush, false));
        self.submit(|doc, encoder| {
            for dabs in dabs.chunks(batch) {
                doc.canvas.render_brush(&doc.device, &doc.queue, encoder, dabs, brush);
            }
            doc.canvas.commit_stroke(&doc.device, encoder);
        });
    }

    fn names(&self) -> Vec<&str> {
        self.canvas.layers.iter().map(|l| l.name.as_str()).collect()
    }

    /// Undoes the last step, checks `before`, and redoes it.
    #[track_caller]
    fn there_and_back(&mut self, before: impl Fn(&Self), after: impl Fn(&Self)) {
        after(self);
        for _ in 0..2 {
            assert!(self.canvas.undo(&self.device, &self.queue));
            before(self);
            assert!(self.canvas.redo(&self.device, &self.queue));
            after(self);
        }
    }
}

#[test]
fn a_mixing_brush_picks_up_what_is_on_the_layer() {
    for mut doc in Doc::all() {
        // Nothing there: not mixed with white
        doc.submit(|doc, encoder| doc.stroke(encoder, RED, 3, 0.3, 1.0));
        doc.assert_color(0, RED);

        // Another stroke, recorded together with the one that smears it
        doc.submit(|doc, encoder| {
            doc.stroke(encoder, GREEN, 1, 1.0, 1.0);
            doc.stroke(encoder, BLUE, 3, 0.0, 1.0);
        });
        doc.assert_color(0, GREEN);

        // What undo brought back
        assert!(doc.canvas.undo(&doc.device, &doc.queue) && doc.canvas.undo(&doc.device, &doc.queue));
        doc.submit(|doc, encoder| doc.stroke(encoder, BLUE, 1, 0.0, 1.0));
        doc.assert_color(0, RED);

        // What was filled
        let at = Vec2::splat(AT + 1.0);
        let fill = FillSettings::default();
        assert!(doc.canvas.flood_fill(&doc.device, &doc.queue, at, GREEN, &fill));
        doc.submit(|doc, encoder| doc.stroke(encoder, BLUE, 1, 0.0, 1.0));
        doc.assert_color(0, GREEN);

        // Tiles put away from the GPU
        doc.canvas.offload_layer(0, &doc.device, &doc.queue);
        doc.submit(|doc, encoder| doc.stroke(encoder, BLUE, 1, 0.0, 1.0));
        doc.assert_color(0, GREEN);

        // Another layer has nothing to pick up
        doc.canvas.add_layer(&doc.device, "above");
        doc.submit(|doc, encoder| doc.stroke(encoder, BLUE, 1, 0.0, 1.0));
        doc.assert_color(1, BLUE);
    }
}

#[test]
fn a_stroke_never_exceeds_its_opacity() {
    for mut doc in Doc::all() {
        let [r, g, b, _] = RED;
        doc.submit(|doc, encoder| doc.stroke(encoder, RED, 8, 1.0, 0.5));
        doc.assert_color(0, [r, g, b, 0.5]);
        // Dabs of less flow add up, strokes too
        doc.submit(|doc, encoder| doc.stroke(encoder, [r, g, b, 0.5], 8, 1.0, 0.5));
        doc.assert_color(0, [r, g, b, 0.75]);
    }
}

#[test]
fn the_live_stroke_looks_as_it_will_be() {
    for mut doc in Doc::all() {
        doc.paint(GREEN);
        let mut seen = Vec::new();
        for commit in [false, true] {
            if !commit {
                let dab = DabInstance::new([AT, AT], 20.0, 1.0, RED, 0.0, 0.0, 1.0, 1.0, 0.0);
                doc.canvas.begin_stroke(StrokeStyle {
                    opacity: 0.4,
                    wet_edge: 0.5,
                    ..Default::default()
                });
                doc.submit(|doc, encoder| {
                    let (device, queue) = (&doc.device, &doc.queue);
                    doc.canvas.render_dabs(device, queue, encoder, &[dab]);
                });
            } else {
                doc.submit(|doc, encoder| doc.canvas.commit_stroke(&doc.device, encoder));
            }
            let pixels = doc.canvas.export_preview_pixels(&doc.device, &doc.queue);
            let at = ((TILE_SIZE * TILE_SIZE * 2 + TILE_SIZE) * 4) as usize;
            seen.push([pixels[at], pixels[at + 1], pixels[at + 2]]);
        }
        let near = seen[0].iter().zip(seen[1]).all(|(&a, b)| a.abs_diff(b) <= 1);
        assert!(near, "{:?}: {seen:?}", doc.canvas.pixel_format());
    }
}

#[test]
fn layers_come_and_go_with_undo() {
    let Some(mut doc) = Doc::new(PixelFormat::default()) else {
        return;
    };
    doc.paint(RED);

    // Added, with a stroke on it
    doc.canvas.add_layer(&doc.device, "above");
    doc.paint(GREEN);
    doc.there_and_back(|d| d.assert_color(1, NOTHING), |d| d.assert_color(1, GREEN));

    // Removed: the strokes before are still there to undo
    assert!(doc.canvas.remove_layer(1));
    doc.there_and_back(
        |d| {
            assert_eq!((d.names(), d.canvas.active_layer_idx), (vec!["Layer 1", "above"], 1));
            d.assert_color(1, GREEN);
        },
        |d| assert_eq!((d.names(), d.canvas.active_layer_idx), (vec!["Layer 1"], 0)),
    );
    assert!(doc.canvas.undo(&doc.device, &doc.queue) && doc.canvas.undo(&doc.device, &doc.queue));
    doc.assert_color(1, NOTHING);
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    assert_eq!(doc.names(), ["Layer 1"]);
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    doc.assert_color(0, NOTHING);
    for _ in 0..4 {
        assert!(doc.canvas.redo(&doc.device, &doc.queue));
    }
    assert!(!doc.canvas.redo(&doc.device, &doc.queue));
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    doc.assert_color(1, GREEN);

    // Put away while removed
    assert!(doc.canvas.remove_layer(1));
    doc.canvas.offload_all_layers(&doc.device, &doc.queue);
    assert_eq!(doc.canvas.history.undo_gpu_tile_count(), 0);
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    let slot = doc.canvas.layers[1].tiles.get_slot(TileCoord::new(1, 1));
    assert!(matches!(slot, Some(TileSlot::Compressed(_))));
    doc.assert_color(1, GREEN);
}

#[test]
fn moving_copying_and_merging_layers_is_one_step_each() {
    let Some(mut doc) = Doc::new(PixelFormat::default()) else {
        return;
    };
    doc.paint(RED);
    doc.canvas.add_layer(&doc.device, "above");
    doc.submit(|doc, encoder| doc.stroke(encoder, GREEN, 1, 1.0, 1.0));

    // Moved, into a folder and by itself
    doc.canvas.add_folder("folder");
    let folder = Some(doc.canvas.layers[2].id);
    assert!(doc.canvas.reorder_layer(0, 1));
    doc.there_and_back(
        |d| assert_eq!(d.names(), ["Layer 1", "above", "folder"]),
        |d| assert_eq!(d.names(), ["above", "Layer 1", "folder"]),
    );
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    doc.canvas.layers[1].parent_id = folder;
    assert!(doc.canvas.reorder_layer(0, 1));
    doc.there_and_back(
        |d| assert_eq!(d.canvas.layers[0].parent_id, None),
        |d| assert_eq!(d.canvas.layers[1].parent_id, folder),
    );

    // A folder goes and comes back with what is in it
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    assert!(doc.canvas.remove_layer(2));
    doc.there_and_back(
        |d| {
            assert_eq!(d.names(), ["Layer 1", "above", "folder"]);
            assert_eq!(d.canvas.layers[1].parent_id, folder);
        },
        |d| assert_eq!(d.names(), ["Layer 1"]),
    );
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    assert!(doc.canvas.duplicate_layer(2));
    doc.there_and_back(
        |d| assert_eq!(d.canvas.layers.len(), 3),
        |d| assert_eq!(d.canvas.layers.len(), 5),
    );
    assert!(doc.canvas.undo(&doc.device, &doc.queue));

    // Merged down: both layers as they were
    assert!(doc.canvas.merge_down(&doc.device, &doc.queue, 1));
    doc.there_and_back(
        |d| {
            assert_eq!(d.names(), ["Layer 1", "above", "folder"]);
            d.assert_color(0, RED);
            d.assert_color(1, GREEN);
        },
        |d| {
            assert_eq!(d.names(), ["Layer 1", "folder"]);
            d.assert_color(0, GREEN);
        },
    );
    doc.canvas.merge_visible(&doc.device, &doc.queue);
    doc.there_and_back(
        |d| assert_eq!(d.names(), ["Layer 1", "folder"]),
        |d| {
            assert_eq!(d.names(), ["Layer 1", "folder", "Merged"]);
            d.assert_color(2, GREEN);
        },
    );
}

fn assert_near(got: [f32; 4], want: [f32; 4], what: &str) {
    let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.03);
    assert!(near, "{what}: {got:?} is not {want:?}");
}

#[test]
fn a_finger_drags_the_paint_across_tiles() {
    let smear = BrushSettings {
        effect: BrushEffect::Smear,
        ..Default::default()
    };
    for mut doc in Doc::all() {
        let mut rows = Vec::new();
        for batch in [1, 7, 100] {
            doc.halves();
            // On the edge of the tiles, from red into blue
            doc.drag(&smear, AT - 40.0, AT + 40.0, batch);
            rows.push(doc.row());
            let row = doc.row();
            assert_near(row[AT as usize + 40], RED, "dragged");
            assert_near(row[AT as usize + 70], BLUE, "beyond the stroke");
            assert!(doc.canvas.undo(&doc.device, &doc.queue));
            assert_near(doc.row()[AT as usize + 40], BLUE, "undone");
        }
        for row in &rows[1..] {
            for (got, want) in row.iter().zip(&rows[0]) {
                assert_near(*got, *want, "in batches");
            }
        }
    }
}

#[test]
fn a_blur_softens_an_edge_without_a_seam() {
    let blur = BrushSettings {
        effect: BrushEffect::Blur,
        ..Default::default()
    };
    for mut doc in Doc::all() {
        doc.halves();
        doc.drag(&blur, AT, AT, 100);
        let row = doc.row();
        let at = AT as usize;
        for x in at - 12..at + 12 {
            let (here, next) = (row[x], row[x + 1]);
            assert!(here[0] >= next[0] - 0.01 && here[2] <= next[2] + 0.01, "{x}: {here:?} {next:?}");
            assert!((here[0] - next[0]).abs() < 0.2, "a seam at {x}: {here:?} {next:?}");
            assert!((here[3] - 1.0).abs() < 0.01);
        }
    }
}

#[test]
fn an_alpha_locked_layer_keeps_its_outline() {
    for effect in [BrushEffect::Smear, BrushEffect::Blur] {
        for mut doc in Doc::all() {
            doc.paint(GREEN);
            let before = doc.row();
            doc.canvas.toggle_layer_alpha_lock(0);
            let brush = BrushSettings {
                effect,
                ..Default::default()
            };
            doc.drag(&brush, AT, AT + 30.0, 100);
            for (got, want) in doc.row().iter().zip(before) {
                assert!((got[3] - want[3]).abs() < 0.01);
            }
        }
    }
}

#[test]
fn watercolor_settles_at_the_rim_of_the_whole_stroke() {
    let wet = BrushSettings {
        wet_edge: 1.0,
        ..Default::default()
    };
    for mut doc in Doc::all() {
        // Soft dabs over each other
        let dabs: Vec<DabInstance> = (0..=60)
            .map(|n| {
                let x = AT - 90.0 + 3.0 * n as f32;
                DabInstance::new([x, AT], 30.0, 0.3, BLUE, 0.0, 0.0, 1.0, 1.0, 0.0)
            })
            .collect();
        doc.canvas.begin_stroke(StrokeStyle::of(&wet, false));
        doc.submit(|doc, encoder| {
            let (device, queue) = (&doc.device, &doc.queue);
            doc.canvas.render_brush(device, queue, encoder, &dabs, &wet);
            doc.canvas.commit_stroke(device, encoder);
        });
        let alpha: Vec<f32> = doc.row().iter().map(|p| p[3]).collect();
        let at = AT as usize;
        let inside = &alpha[at - 70..at + 70];
        assert!(inside.iter().all(|a| (a - 0.4).abs() < 0.03), "{inside:?}");
        let rim = alpha[at + 90..at + 122].iter().fold(0.0, |max: f32, a| max.max(*a));
        assert!(rim > 0.8, "{rim}");
    }
}

/// `LAMINIS_TEST_PICTURES` names a file to save every preview in, one below the other on white,
/// as a PPM.
#[test]
fn every_brush_has_a_preview() {
    let Some(doc) = Doc::new(PixelFormat::default()) else {
        return;
    };
    let (device, queue) = (&doc.device, &doc.queue);
    let (tips, grains) = (builtin_tip_textures(), builtin_grain_textures());
    let (width, height) = (360, 48);
    let mut previewer = BrushPreviewer::new(device, queue, width, height, &tips, &grains);
    let library = BrushLibrary::with_defaults();
    let mut picture = Vec::new();
    for brush in library.all() {
        let pixels = previewer.render(device, queue, brush, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(pixels.len(), (width * height * 4) as usize);
        let painted = pixels.chunks_exact(4).filter(|p| p[3] > 40).count();
        assert!(painted > 200, "{}: {painted}", brush.id);
        // The same again: nothing is left of the one before
        assert!(pixels == previewer.render(device, queue, brush, [0.0, 0.0, 0.0, 1.0]));
        for p in pixels.chunks_exact(4) {
            let a = u32::from(p[3]);
            picture.extend([p[0], p[1], p[2]].map(|c| ((u32::from(c) * a + 255 * (255 - a)) / 255) as u8));
        }
    }
    if let Ok(path) = std::env::var("LAMINIS_TEST_PICTURES") {
        let rows = height as usize * library.all().len();
        let mut ppm = format!("P6\n{width} {rows}\n255\n").into_bytes();
        ppm.extend(picture);
        std::fs::write(path, ppm).unwrap();
    }
}

#[test]
fn thumbnails_show_each_layer_and_follow_its_changes() {
    for mut doc in Doc::all() {
        doc.halves();
        doc.canvas.add_layer(&doc.device, "above");
        let versions = |doc: &Doc| {
            let layers = &doc.canvas.layers;
            (layers[0].tiles.version(), layers[1].tiles.version())
        };
        let empty = versions(&doc);
        doc.paint(GREEN);
        let painted = versions(&doc);
        assert_eq!(painted.0, empty.0);
        assert_ne!(painted.1, empty.1);

        // Storing tiles differently changes nothing
        doc.canvas.offload_layer(0, &doc.device, &doc.queue);
        assert_eq!(versions(&doc), painted);
        let pictures = doc.canvas.layer_thumbnails(&doc.device, &doc.queue, &[(0, LayerPart::Pixels), (1, LayerPart::Pixels)], 64);
        assert_eq!(versions(&doc), painted);

        let pixel = |n: usize, x: usize, y: usize| {
            let at = (y * 64 + x) * 4;
            std::array::from_fn(|c| f32::from(pictures[n].rgba[at + c]) / 255.0)
        };
        assert_eq!((pictures[0].width, pictures[0].height), (64, 64));
        for y in [0, 31, 32, 63] {
            assert_near(pixel(0, 31, y), RED, "left");
            assert_near(pixel(0, 32, y), BLUE, "right");
        }
        assert_near(pixel(1, 32, 32), GREEN, "the dab");
        assert_near(pixel(1, 4, 4), NOTHING, "around it");

        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_ne!(versions(&doc).1, painted.1);
    }
}

/// Nothing hidden, half hidden or all: what a red layer looks like then.
fn shown(amount: f32) -> [f32; 4] {
    [1.0, 0.0, 0.0, amount]
}

impl Doc {
    /// Straight sRGB of a pixel of a layer, as its mask leaves it.
    fn at(&self, layer: usize, x: u32, y: u32) -> [f32; 4] {
        let pixels = self.canvas.read_layer_pixels(layer, &self.device, &self.queue);
        let at = ((y * self.canvas.width + x) * 4) as usize;
        std::array::from_fn(|c| f32::from(pixels[at + c]) / 255.0)
    }

    /// A pixel of the whole picture.
    fn seen(&mut self, x: u32, y: u32) -> [f32; 4] {
        self.canvas.mark_all_occupied_dirty();
        let pixels = self.canvas.export_preview_pixels(&self.device, &self.queue);
        let at = ((y * self.canvas.width + x) * 4) as usize;
        std::array::from_fn(|c| f32::from(pixels[at + c]) / 255.0)
    }

    fn select(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        let (from, to) = (Vec2::new(x0, y0), Vec2::new(x1, y1));
        let mode = SelectionMode::Replace;
        self.canvas.select_rect(&self.device, &self.queue, from, to, mode);
    }

    fn fill_all(&mut self, color: [f32; 4]) {
        let size = (TILE_SIZE * 2) as f32;
        let corners = [(0.0, 0.0), (size, 0.0), (size, size), (0.0, size)];
        let corners = corners.map(|(x, y)| Vec2::new(x, y));
        assert!(self.canvas.fill_outline(&self.device, &self.queue, &corners, color, false));
    }
}

#[test]
fn an_outline_is_filled_within_the_selection() {
    for mut doc in Doc::all() {
        doc.select(0.0, 0.0, 300.0, 512.0);
        let outline = [(200.0, 200.0), (400.0, 200.0), (400.0, 300.0), (200.0, 300.0)];
        let outline = outline.map(|(x, y)| Vec2::new(x, y));
        let (device, queue) = (&doc.device, &doc.queue);
        assert!(doc.canvas.fill_outline(device, queue, &outline, RED, false));
        assert_near(doc.at(0, 250, 250), RED, "inside");
        assert_near(doc.at(0, 350, 250), NOTHING, "not selected");
        assert_near(doc.at(0, 250, 320), NOTHING, "outside");
        assert!(doc.canvas.fill_outline(&doc.device, &doc.queue, &outline, RED, true));
        assert_near(doc.at(0, 250, 250), NOTHING, "erased");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_near(doc.at(0, 250, 250), RED, "undone");
    }
}

#[test]
fn a_gradient_goes_from_one_color_to_the_other() {
    for mut doc in Doc::all() {
        let mut gradient = Gradient {
            kind: GradientKind::Linear,
            start: Vec2::new(100.0, 0.0),
            end: Vec2::new(400.0, 0.0),
            from: RED,
            to: [1.0, 0.0, 0.0, 0.0],
        };
        assert!(doc.canvas.draw_gradient(&doc.device, &doc.queue, &gradient, false));
        assert_near(doc.at(0, 50, 300), RED, "before the start");
        assert_near(doc.at(0, 250, 300), shown(0.5), "in the middle");
        assert_near(doc.at(0, 450, 300), NOTHING, "past the end");

        gradient.kind = GradientKind::Radial;
        (gradient.start, gradient.from, gradient.to) = (Vec2::splat(256.5), GREEN, BLUE);
        gradient.end = Vec2::new(256.0, 356.0);
        assert!(doc.canvas.draw_gradient(&doc.device, &doc.queue, &gradient, false));
        assert_near(doc.at(0, 256, 256), GREEN, "center");
        assert_near(doc.at(0, 500, 256), BLUE, "far from it");
    }
}

#[test]
fn a_mask_hides_without_changing_the_layer() {
    for mut doc in Doc::all() {
        doc.fill_all(RED);
        let untouched = doc.canvas.layers[0].tiles.version();

        // From a selection: what is outside is hidden
        doc.select(0.0, 0.0, 256.0, 512.0);
        assert!(doc.canvas.add_mask(&doc.device, &doc.queue));
        assert!(!doc.canvas.add_mask(&doc.device, &doc.queue));
        doc.canvas.deselect(&doc.device, &doc.queue);
        assert_near(doc.seen(100, 256), RED, "shown");
        assert_near(doc.seen(400, 256), NOTHING, "hidden");

        // Painting shows, erasing hides; live as when it is done
        for (erase, x, before, after) in [(false, 256.0, NOTHING, RED), (true, 100.0, RED, NOTHING)] {
            let brush = BrushSettings {
                color_rate: 0.3,
                ..Default::default()
            };
            let at = (x as u32 + 5, 256);
            assert_near(doc.seen(at.0, at.1), before, "before the stroke");
            doc.canvas.begin_stroke(StrokeStyle::of(&brush, erase));
            let dab = DabInstance::new([x, 256.0], 20.0, 1.0, BLUE, 0.0, 0.0, 1.0, 1.0, 0.0);
            doc.submit(|doc, encoder| {
                let (device, queue) = (&doc.device, &doc.queue);
                doc.canvas.render_brush(device, queue, encoder, &[dab], &brush);
            });
            assert_near(doc.seen(at.0, at.1), after, "live");
            doc.submit(|doc, encoder| doc.canvas.commit_stroke(&doc.device, encoder));
            assert_near(doc.seen(at.0, at.1), after, "done");
            assert_near(doc.at(0, at.0, at.1), after, "read back");
        }
        assert_eq!(doc.canvas.layers[0].tiles.version(), untouched);

        // A gradient from shown to hidden
        let gradient = Gradient {
            kind: GradientKind::Linear,
            start: Vec2::new(100.0, 0.0),
            end: Vec2::new(400.0, 0.0),
            from: RED,
            to: BLUE,
        };
        assert!(doc.canvas.draw_gradient(&doc.device, &doc.queue, &gradient, false));
        assert_near(doc.seen(250, 256), shown(0.5), "half");
        assert!(doc.canvas.toggle_mask_enabled(0));
        assert_near(doc.seen(400, 256), RED, "off");
        assert!(doc.canvas.toggle_mask_enabled(0));

        // Put away and brought back
        doc.canvas.offload_layer(0, &doc.device, &doc.queue);
        assert_near(doc.seen(250, 256), shown(0.5), "stored away");
        assert_eq!(doc.canvas.layers[0].tiles.version(), untouched);

        // Applied, removed and undone
        assert!(doc.canvas.apply_mask(&doc.device, &doc.queue));
        assert!(doc.canvas.layers[0].mask.is_none() && !doc.canvas.is_editing_mask());
        assert_near(doc.seen(250, 256), shown(0.5), "applied");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(doc.canvas.remove_mask());
        assert_near(doc.seen(450, 256), RED, "removed");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_near(doc.seen(450, 256), NOTHING, "back");

        // Nothing on the layer itself was painted
        doc.canvas.edit_part(LayerPart::Mask);
        assert!(doc.canvas.clear_layer(0));
        assert_near(doc.seen(100, 100), NOTHING, "all hidden");
        // Six steps: one of them deselected
        for _ in 0..6 {
            assert!(doc.canvas.undo(&doc.device, &doc.queue));
        }
        assert!(doc.canvas.layers[0].mask.is_none());
        assert_near(doc.seen(400, 256), RED, "without a mask");
    }
}

#[test]
fn merging_keeps_what_the_masks_show() {
    let Some(mut doc) = Doc::new(PixelFormat::default()) else {
        return;
    };
    doc.fill_all(RED);
    doc.select(0.0, 0.0, 400.0, 512.0);
    assert!(doc.canvas.add_mask(&doc.device, &doc.queue));
    doc.canvas.deselect(&doc.device, &doc.queue);
    doc.canvas.add_layer(&doc.device, "above");
    doc.fill_all(GREEN);
    doc.select(0.0, 0.0, 200.0, 512.0);
    assert!(doc.canvas.add_mask(&doc.device, &doc.queue));
    doc.canvas.deselect(&doc.device, &doc.queue);

    let check = |doc: &mut Doc, when: &str| {
        assert_near(doc.seen(100, 100), GREEN, when);
        assert_near(doc.seen(300, 100), RED, when);
        assert_near(doc.seen(450, 100), NOTHING, when);
    };
    check(&mut doc, "before");
    assert!(doc.canvas.merge_down(&doc.device, &doc.queue, 1));
    for _ in 0..2 {
        assert_eq!(doc.canvas.layers.len(), 1);
        assert!(doc.canvas.layers[0].mask.is_none());
        check(&mut doc, "merged");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(doc.canvas.layers.iter().all(|layer| layer.mask.is_some()));
        check(&mut doc, "undone");
        assert!(doc.canvas.redo(&doc.device, &doc.queue));
    }
}

#[test]
fn the_canvas_changes_its_size_and_back() {
    for mut doc in Doc::all() {
        doc.halves();
        doc.select(0.0, 0.0, 512.0, 100.0);
        assert!(doc.canvas.add_mask(&doc.device, &doc.queue));
        doc.canvas.edit_part(LayerPart::Pixels);
        let before = doc.canvas.read_layer_pixels(0, &doc.device, &doc.queue);
        let size = |doc: &Doc| (doc.canvas.width, doc.canvas.height);

        // Larger, with the old picture in the middle
        let offset = glam::IVec2::new(44, 30);
        assert!(doc.canvas.resize_canvas(&doc.device, &doc.queue, 600, 572, offset));
        assert_eq!(size(&doc), (600, 572));
        assert_near(doc.at(0, 44 + 255, 30 + 50), RED, "moved");
        assert_near(doc.at(0, 44 + 256, 30 + 50), BLUE, "moved");
        assert_near(doc.at(0, 20, 50), NOTHING, "new");
        assert_near(doc.at(0, 100, 30 + 150), NOTHING, "masked");
        doc.canvas.layers[0].mask.as_mut().unwrap().enabled = false;
        assert_near(doc.at(0, 100, 30 + 150), RED, "behind the mask");
        doc.canvas.layers[0].mask.as_mut().unwrap().enabled = true;

        // Cut to a part of it
        doc.select(200.0, 40.0, 400.0, 120.0);
        assert!(doc.canvas.crop_to_selection(&doc.device, &doc.queue));
        assert_eq!(size(&doc), (200, 80));
        assert_near(doc.at(0, 99, 40), RED, "cut");
        assert_near(doc.at(0, 100, 40), BLUE, "cut");
        assert!(!doc.canvas.selection.active);

        // Scaled, down and up
        for (width, height) in [(100, 40), (700, 280)] {
            let (device, queue) = (&doc.device, &doc.queue);
            assert!(doc.canvas.resize_image(device, queue, width, height, 144));
            assert_eq!((size(&doc), doc.canvas.dpi), ((width, height), 144));
            assert_near(doc.at(0, width / 4, height / 2), RED, "scaled");
            assert_near(doc.at(0, width * 3 / 4, height / 2), BLUE, "scaled");
        }

        // Four sizes, and what was cut to was selected
        for _ in 0..5 {
            assert!(doc.canvas.undo(&doc.device, &doc.queue));
        }
        assert_eq!((size(&doc), doc.canvas.dpi), ((512, 512), 350));
        assert!(before == doc.canvas.read_layer_pixels(0, &doc.device, &doc.queue));
        assert!(doc.canvas.redo(&doc.device, &doc.queue));
        assert_eq!(size(&doc), (600, 572));
        assert_near(doc.at(0, 44 + 255, 30 + 50), RED, "redone");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(before == doc.canvas.read_layer_pixels(0, &doc.device, &doc.queue));
    }
}

#[test]
fn a_transform_takes_the_selection_along_and_undo_brings_it_back() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    doc.paint(RED);
    let middle = Vec2::splat(AT);
    let (from, to) = (middle - 8.0, middle + 8.0);
    let (device, queue) = (&doc.device, &doc.queue);
    let canvas = &mut doc.canvas;
    canvas.select_rect(device, queue, from, to, SelectionMode::Replace);
    let was = canvas.selection.bounds();
    assert!(canvas.begin_transform(device, queue));
    // The box is around what was lifted, and the outline waits.
    let frame = canvas.transform_session.as_ref().unwrap().frame();
    assert_eq!(frame.transform_point2(Vec2::ZERO), from);
    assert_eq!(frame.transform_point2(Vec2::ONE), to);
    assert!(!canvas.shows_ants());

    let params = TransformParams { tx: 30.0, ty: -20.0, scale_x: 2.0, scale_y: -1.0, ..Default::default() };
    canvas.update_transform(device, queue, params);
    assert!(canvas.commit_transform(device, queue));
    let moved = middle + Vec2::new(30.0, -20.0);
    let reach = Vec2::new(16.0, 8.0);
    let (min, max) = (moved - reach, moved + reach);
    let now = Some((min.x as u32, min.y as u32, max.x as u32, max.y as u32));
    let solid = |canvas: &Canvas| {
        let mask = &canvas.selection;
        let at = |p: Vec2| mask.is_selected(p.x as u32, p.y as u32);
        at(min + 1.0) && at(max - 2.0) && !at(min - 2.0) && !at(from + 1.0)
    };
    assert!(solid(canvas), "{:?} is not {now:?}", canvas.selection.bounds());
    assert!(canvas.shows_ants());

    assert!(canvas.undo(device, queue));
    assert_eq!(canvas.selection.bounds(), was);
    assert!(canvas.redo(device, queue));
    assert!(solid(canvas));

    // Taken back before it is done, nothing of it is left.
    assert!(canvas.begin_transform(device, queue));
    canvas.update_transform(device, queue, params);
    assert!(canvas.cancel_transform());
    assert!(solid(canvas));
}

#[test]
fn a_transform_uses_its_tiles_again_and_leaves_none_behind() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    // On the corner of all four tiles.
    doc.paint(RED);
    let (device, queue) = (&doc.device, &doc.queue);
    let canvas = &mut doc.canvas;
    let coords = |canvas: &Canvas| {
        let mut coords: Vec<TileCoord> = canvas.layers[0].tiles.coords().collect();
        coords.sort();
        coords
    };
    let before = coords(canvas);
    assert_eq!(before.len(), 4);
    let by = |tx: f32, ty: f32| TransformParams { tx, ty, ..Default::default() };
    assert!(canvas.begin_transform(device, queue));
    for _ in 0..3 {
        // All into the first tile, then across the lower two.
        canvas.update_transform(device, queue, by(-100.0, -100.0));
        assert_eq!(coords(canvas), [TileCoord::new(0, 0)]);
        canvas.update_transform(device, queue, by(0.0, 100.0));
        assert_eq!(coords(canvas), [TileCoord::new(0, 1), TileCoord::new(1, 1)]);
    }
    // So small that nothing is left of it.
    let gone = TransformParams { scale_x: 0.0, ..Default::default() };
    canvas.update_transform(device, queue, gone);
    assert!(coords(canvas).is_empty());
    canvas.update_transform(device, queue, by(0.0, 100.0));
    assert!(canvas.commit_transform(device, queue));
    assert_eq!(coords(canvas), [TileCoord::new(0, 1), TileCoord::new(1, 1)]);
    assert!(canvas.undo(device, queue));
    assert_eq!(coords(canvas), before);
}

#[test]
fn what_is_selected_is_undone_step_by_step() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    doc.paint(RED);
    let (device, queue) = (&doc.device, &doc.queue);
    let canvas = &mut doc.canvas;
    let steps = canvas.history.undo_len();
    let bounds = |canvas: &Canvas| canvas.selection.bounds();
    let mut was = vec![bounds(canvas)];
    canvas.select_rect(device, queue, Vec2::splat(10.0), Vec2::splat(60.0), SelectionMode::Replace);
    was.push(bounds(canvas));
    canvas.move_selection(device, queue, IVec2::new(-30, 500));
    assert_eq!(bounds(canvas), Some((0, 510, 30, 512)), "what leaves the canvas is cut off");
    was.push(bounds(canvas));
    // Another size of the canvas begins without one.
    assert!(canvas.resize_canvas(device, queue, 300, 200, IVec2::ZERO));
    was.push(bounds(canvas));
    canvas.select_all(device, queue);
    was.push(bounds(canvas));
    canvas.deselect(device, queue);
    was.push(bounds(canvas));
    // Nothing changes, so there is no step.
    canvas.deselect(device, queue);
    canvas.move_selection(device, queue, IVec2::ONE);
    assert_eq!(canvas.history.undo_len(), steps + 5);

    for (step, before) in was.iter().enumerate().rev().skip(1) {
        assert_eq!(canvas.history.undoes_selection_only(), step != 2, "{step}");
        assert!(canvas.undo(device, queue));
        assert_eq!(bounds(canvas), *before, "undone to {step}");
    }
    for (step, after) in was.iter().enumerate().skip(1) {
        assert_eq!(canvas.history.redoes_selection_only(), step != 3, "{step}");
        assert!(canvas.redo(device, queue));
        assert_eq!(bounds(canvas), *after, "redone to {step}");
    }
}

#[test]
fn the_outline_is_found_near_it_only() {
    let mut mask = SelectionMask::new(200, 100);
    let near = |mask: &SelectionMask, x: f32, y: f32, radius| mask.has_outline_near(Vec2::new(x, y), radius);
    assert!(!near(&mask, 50.0, 50.0, 500.0), "nothing is selected");
    mask.select_rect(Vec2::new(50.0, 20.0), Vec2::new(150.0, 100.0), SelectionMode::Replace);
    for (x, y) in [(47.0, 50.0), (53.0, 50.0), (100.0, 16.0), (100.0, 99.0), (100.0, 104.0)] {
        assert!(near(&mask, x, y, 6.0), "{x} {y}");
    }
    for (x, y) in [(40.0, 50.0), (60.0, 50.0), (100.0, 50.0), (-20.0, -20.0)] {
        assert!(!near(&mask, x, y, 6.0), "{x} {y}");
    }
    // Zoomed out it reaches far, and not every pixel is looked at.
    assert!(near(&mask, 100.0, 60.0, 90.0));
}

/// Where nothing is painted in these tests, and another tile than the strokes are on.
const ASIDE: (u32, u32) = (10, 10);

#[test]
fn a_fill_layer_is_one_color_and_is_not_painted_on() {
    for mut doc in Doc::all() {
        doc.canvas.add_fill_layer("fill", GREEN);
        doc.assert_color(1, GREEN);
        assert_near(doc.seen(ASIDE.0, ASIDE.1), GREEN, "filled");
        assert!(!doc.canvas.can_paint_active_layer());
        doc.paint(RED);
        assert!(!doc.canvas.clear_layer(1));
        assert!(!doc.canvas.clear_selected_pixels(&doc.device, &doc.queue));
        assert!(!doc.canvas.begin_transform(&doc.device, &doc.queue));
        doc.assert_color(1, GREEN);

        assert!(!doc.canvas.set_fill_color(0, BLUE, false), "not a fill layer");
        assert!(!doc.canvas.set_fill_color(1, GREEN, false), "nothing to change");
        assert!(doc.canvas.set_fill_color(1, BLUE, false));
        assert_near(doc.seen(ASIDE.0, ASIDE.1), BLUE, "another color");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_near(doc.seen(ASIDE.0, ASIDE.1), GREEN, "undone");
        assert_eq!(doc.canvas.layers[1].kind, LayerKind::Fill { color: GREEN });
        assert!(doc.canvas.redo(&doc.device, &doc.queue));
        doc.assert_color(1, BLUE);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.layers.len(), 1);
        assert_near(doc.seen(ASIDE.0, ASIDE.1), NOTHING, "never added");
    }
}

#[test]
fn a_mask_of_a_fill_layer_is_painted_on() {
    for mut doc in Doc::all() {
        doc.canvas.add_fill_layer("fill", GREEN);
        doc.select(0.0, 0.0, 100.0, 100.0);
        assert!(doc.canvas.add_mask(&doc.device, &doc.queue));
        doc.canvas.deselect(&doc.device, &doc.queue);
        assert_near(doc.seen(50, 50), GREEN, "selected");
        assert_near(doc.seen(AT as u32, AT as u32), NOTHING, "not selected");
        doc.paint(RED);
        assert_near(doc.seen(AT as u32, AT as u32), GREEN, "shown by painting");
        // The mask can not become part of what has no pixels, until it has
        assert!(!doc.canvas.apply_mask(&doc.device, &doc.queue));
        assert!(doc.canvas.rasterize_layer(1));
        assert!(doc.canvas.apply_mask(&doc.device, &doc.queue));
        assert_near(doc.at(1, 50, 50), GREEN, "kept");
        assert_near(doc.at(1, 150, 50), NOTHING, "gone");
    }
}

#[test]
fn a_rasterized_layer_is_painted_on_and_undo_makes_it_a_fill_again() {
    for mut doc in Doc::all() {
        doc.canvas.add_fill_layer("fill", GREEN);
        assert!(doc.canvas.rasterize_layer(1));
        assert!(!doc.canvas.rasterize_layer(1));
        doc.paint(RED);
        doc.assert_color(1, RED);
        assert_near(doc.at(1, ASIDE.0, ASIDE.1), GREEN, "beside the stroke");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        doc.assert_color(1, GREEN);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.layers[1].kind, LayerKind::Fill { color: GREEN });
    }
}

#[test]
fn merging_onto_a_fill_layer_makes_it_pixels() {
    for mut doc in Doc::all() {
        let format = doc.canvas.pixel_format();
        let size = TILE_SIZE * 2;
        doc.canvas.reset_document(&doc.device, &doc.queue, size, size, 72, Some(GREEN), format);
        assert_eq!(doc.canvas.active_layer_idx, 1);
        doc.paint(RED);
        assert!(doc.canvas.merge_down(&doc.device, &doc.queue, 1));
        assert!(doc.canvas.layers[0].is_raster());
        doc.assert_color(0, RED);
        assert_near(doc.at(0, ASIDE.0, ASIDE.1), GREEN, "the fill");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.layers[0].kind, LayerKind::Fill { color: GREEN });
        doc.assert_color(0, GREEN);
        doc.assert_color(1, RED);
    }
}

#[test]
fn a_fill_layer_fills_a_canvas_of_another_size() {
    for mut doc in Doc::all() {
        doc.canvas.add_fill_layer("fill", GREEN);
        let (device, queue) = (&doc.device, &doc.queue);
        // Tiles that were cut off by the edge, and ones that were not there
        assert!(doc.canvas.resize_canvas(device, queue, 700, 600, IVec2::new(100, 50)));
        for (x, y) in [(0, 0), (120, 60), (699, 599)] {
            assert_near(doc.seen(x, y), GREEN, "resized");
        }
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.width, TILE_SIZE * 2);
        assert_eq!(doc.canvas.layers[1].tiles.len(), 4);
        assert_near(doc.seen(511, 511), GREEN, "undone");
    }
}

#[test]
fn a_fill_layer_is_no_edge_for_the_bucket() {
    for mut doc in Doc::all() {
        // Red lines on a red background: only without it are they found
        doc.canvas.add_fill_layer("fill", RED);
        assert!(doc.canvas.reorder_layer(1, 0));
        doc.canvas.select_layer(1);
        doc.select(100.0, 0.0, 110.0, 512.0);
        doc.fill_all(RED);
        doc.canvas.deselect(&doc.device, &doc.queue);
        doc.canvas.add_layer(&doc.device, "color");
        let settings = FillSettings {
            reference: FillReference::AllVisibleLayers,
            ..Default::default()
        };
        let at = Vec2::new(50.0, 50.0);
        assert!(doc.canvas.flood_fill(&doc.device, &doc.queue, at, BLUE, &settings));
        assert_near(doc.at(2, 50, 50), BLUE, "this side of the line");
        assert_near(doc.at(2, 300, 50), NOTHING, "the other side");
    }
}

#[test]
fn picking_a_color_is_one_step() {
    for mut doc in Doc::all() {
        doc.canvas.add_fill_layer("fill", GREEN);
        // From nothing: the first color is on tiles there were none of
        assert!(doc.canvas.set_fill_color(1, NOTHING, false));
        assert!(doc.canvas.set_fill_color(1, RED, false));
        assert!(doc.canvas.set_fill_color(1, NOTHING, true));
        assert!(doc.canvas.set_fill_color(1, BLUE, true));
        assert_eq!(doc.canvas.history.undo_len(), 3);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_near(doc.seen(ASIDE.0, ASIDE.1), NOTHING, "as before picking");
        // What was undone meanwhile is not continued
        assert!(doc.canvas.set_fill_color(1, RED, true));
        assert_eq!(doc.canvas.history.undo_len(), 3);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_near(doc.seen(ASIDE.0, ASIDE.1), GREEN, "the first color");
    }
}

impl Doc {
    /// A layer with an image of `width` by `height` pixels, red on its left half and blue on the
    /// other, in the middle of the canvas.
    fn add_image(&mut self, width: u32, height: u32) {
        let pixel = |n: u32| match n % width < width / 2 {
            true => [255, 0, 0, 255],
            false => [0, 0, 255, 255],
        };
        let rgba: Vec<u8> = (0..width * height).flat_map(pixel).collect();
        let file = format!("{width} {height}").into_bytes().into();
        let image = self.canvas.embed_image(&self.device, &self.queue, width, height, &rgba, file);
        self.canvas.add_image_layer(&self.device, &self.queue, "image", image.unwrap(), None);
    }

    fn placement(&self, layer: usize) -> Placement {
        *self.canvas.layers[layer].kind.placement().expect("an image or text")
    }
}

#[test]
fn an_image_layer_shows_its_image_exactly_and_is_not_painted_on() {
    for mut doc in Doc::all() {
        // An odd side too: still on whole pixels
        doc.add_image(100, 31);
        let (left, top) = (206, 241);
        assert_near(doc.at(1, left, top), RED, "the first pixel");
        assert_near(doc.at(1, left - 1, top), NOTHING, "beside it");
        assert_near(doc.at(1, left, top - 1), NOTHING, "above it");
        assert_near(doc.at(1, 255, 250), RED, "left of the middle");
        assert_near(doc.at(1, 256, 250), BLUE, "right of the middle");
        assert_near(doc.at(1, left + 99, top + 30), BLUE, "the last pixel");
        assert_near(doc.at(1, left + 100, top + 31), NOTHING, "beyond it");
        assert!(!doc.canvas.can_paint_active_layer());
        assert!(!doc.canvas.clear_layer(1));
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.layers.len(), 1);
    }
}

#[test]
fn an_image_larger_than_the_canvas_is_made_to_fit() {
    for mut doc in Doc::all() {
        doc.add_image(2048, 1024);
        assert_eq!(doc.placement(1).scale, Vec2::splat(0.25));
        assert_near(doc.at(1, 0, 256), RED, "the left edge");
        assert_near(doc.at(1, 511, 256), BLUE, "the right edge");
        assert_near(doc.at(1, 100, 128), RED, "the upper edge");
        assert_near(doc.at(1, 100, 127), NOTHING, "above it");
    }
}

#[test]
fn an_image_made_small_and_large_again_is_as_it_was() {
    for mut doc in Doc::all() {
        doc.add_image(200, 100);
        let was = doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue);
        let tiles = |doc: &Doc| doc.canvas.layers[1].tiles.len();
        for scale in [0.02, 1.0] {
            let (device, queue) = (&doc.device, &doc.queue);
            assert!(doc.canvas.begin_transform(device, queue));
            let start = doc.canvas.transform_session.as_ref().unwrap().params;
            let params = TransformParams { scale_x: scale, scale_y: scale, ..start };
            doc.canvas.update_transform(device, queue, params);
            assert!(doc.canvas.commit_transform(device, queue));
            assert_eq!(doc.placement(1).scale, Vec2::splat(scale));
        }
        assert_eq!(doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue), was);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.placement(1).scale, Vec2::splat(0.02));
        assert_near(doc.at(1, 200, 256), NOTHING, "small again");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue), was);

        // Off to one side nothing is left in the tiles it was in
        let (device, queue) = (&doc.device, &doc.queue);
        assert!(doc.canvas.begin_transform(device, queue));
        let start = doc.canvas.transform_session.as_ref().unwrap().params;
        let aside = TransformParams { tx: -150.0, ty: -150.0, ..start };
        doc.canvas.update_transform(device, queue, aside);
        assert_eq!(tiles(&doc), 1);
        assert!(doc.canvas.cancel_transform());
        assert_eq!(doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue), was);
        // Applied where it was, it is no step
        let steps = doc.canvas.history.undo_len();
        assert!(doc.canvas.begin_transform(&doc.device, &doc.queue));
        assert!(doc.canvas.commit_transform(&doc.device, &doc.queue));
        assert_eq!(doc.canvas.history.undo_len(), steps);
    }
}

#[test]
fn a_transform_of_an_image_leaves_the_selection() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    doc.add_image(200, 100);
    doc.select(0.0, 0.0, 30.0, 30.0);
    let selected = doc.canvas.selection.bounds();
    let (device, queue) = (&doc.device, &doc.queue);
    assert!(doc.canvas.begin_transform(device, queue));
    let start = doc.canvas.transform_session.as_ref().unwrap().params;
    let quarter = TransformParams { rotation: std::f32::consts::FRAC_PI_2, ..start };
    doc.canvas.update_transform(device, queue, quarter);
    assert!(doc.canvas.commit_transform(device, queue));
    assert_eq!(doc.canvas.selection.bounds(), selected);
    assert_near(doc.at(1, 256, 170), RED, "the left half is up");
    assert_near(doc.at(1, 256, 340), BLUE, "the right half is down");
}

#[test]
fn placing_an_image_is_one_step_and_a_rasterized_one_stays_as_it_looks() {
    for mut doc in Doc::all() {
        doc.add_image(200, 100);
        let was = doc.placement(1);
        for (n, turned) in [0.2, 0.4, 0.6].into_iter().enumerate() {
            let placement = Placement { rotation: turned, ..was };
            assert!(doc.canvas.place_layer(&doc.device, &doc.queue, 1, placement, n > 0));
        }
        let shown = doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue);
        assert!(doc.canvas.rasterize_layer(1));
        assert_eq!(doc.canvas.read_layer_pixels(1, &doc.device, &doc.queue), shown);
        doc.paint(GREEN);
        doc.assert_color(1, GREEN);
        for _ in 0..3 {
            assert!(doc.canvas.undo(&doc.device, &doc.queue));
        }
        assert_eq!(doc.placement(1), was);
        assert_near(doc.at(1, 157, 207), RED, "upright again");
    }
}

#[test]
fn an_image_goes_along_with_the_size_of_the_canvas() {
    for mut doc in Doc::all() {
        doc.add_image(200, 100);
        let was = doc.placement(1);
        let (device, queue) = (&doc.device, &doc.queue);
        assert!(doc.canvas.resize_canvas(device, queue, 700, 600, IVec2::new(100, 50)));
        assert_eq!(doc.placement(1).center, was.center + Vec2::new(100.0, 50.0));
        assert_near(doc.at(1, 256, 256), RED, "moved along");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(doc.placement(1), was);
        assert_near(doc.at(1, 256, 256), BLUE, "undone");

        let (device, queue) = (&doc.device, &doc.queue);
        assert!(doc.canvas.resize_image(device, queue, 1024, 512, 72));
        assert_eq!(doc.placement(1).scale, Vec2::new(2.0, 1.0));
        assert_near(doc.at(1, 313, 256), RED, "twice as wide");
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert!(doc.canvas.redo(&doc.device, &doc.queue));
        assert_eq!(doc.placement(1).scale, Vec2::new(2.0, 1.0));
    }
}

#[test]
fn the_same_image_is_there_once() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    doc.add_image(20, 20);
    doc.add_image(20, 20);
    assert!(doc.canvas.duplicate_layer(2));
    let images: Vec<_> = doc.canvas.layers[1..]
        .iter()
        .map(|layer| match &layer.kind {
            LayerKind::Image { image, .. } => image.clone(),
            _ => panic!("not an image layer"),
        })
        .collect();
    assert_eq!(images.len(), 3);
    assert!(images.iter().all(|image| std::sync::Arc::ptr_eq(image, &images[0])));
}

/// Text that needs no particular font: skipped without any.
fn written(content: &str) -> Option<Text> {
    let text = Text { content: content.into(), size: 40.0, color: RED, ..Text::default() };
    (!families().is_empty()).then_some(text)
}

fn text_of(kind: &LayerKind) -> &Text {
    match kind {
        LayerKind::Text { text, .. } => text.text(),
        _ => panic!("not a text layer"),
    }
}

#[test]
fn text_is_typed_as_one_step_and_begins_where_it_did() {
    for mut doc in Doc::all() {
        let Some(text) = written("■") else { return };
        // How wide a character is depends on the font
        let wide = |content: &str| SetText::new(Text { content: content.into(), ..text.clone() }).size().x;
        let step = wide("■■") - wide("■");
        let nth = |n: f32| (100.0 + (n - 0.5) * step) as u32;
        let (device, queue) = (&doc.device, &doc.queue);
        doc.canvas.add_text_layer(device, queue, "text", text.clone(), Vec2::new(100.0, 100.0));
        assert_near(doc.at(1, nth(1.0), 102), RED, "the first character");
        assert!(!doc.canvas.can_paint_active_layer());
        for (n, content) in ["■■", "■■■", "■■■■"].into_iter().enumerate() {
            let text = Text { content: content.into(), ..text.clone() };
            assert!(doc.canvas.set_text(&doc.device, &doc.queue, 1, text, n > 0));
        }
        assert_near(doc.at(1, nth(1.0), 102), RED, "still there");
        assert_near(doc.at(1, nth(4.0), 102), RED, "the last character");
        assert_eq!(doc.canvas.text_layer_at(Vec2::new(nth(3.0) as f32, 100.0)), Some(1));
        assert_eq!(doc.canvas.text_layer_at(Vec2::new(200.0, 200.0)), None);
        assert!(doc.canvas.undo(&doc.device, &doc.queue));
        assert_eq!(text_of(&doc.canvas.layers[1].kind).content, "■");
        assert_near(doc.at(1, nth(4.0), 102), NOTHING, "not written");

        // Down the page it goes on below, from the same corner
        let down = Text { content: "■■■".into(), direction: Direction::Down, ..text };
        assert!(doc.canvas.set_text(&doc.device, &doc.queue, 1, down, false));
        assert_near(doc.at(1, 80, 180), RED, "the third below");
        assert_near(doc.at(1, nth(1.0) + 5, 102), NOTHING, "left of the corner");
    }
}

#[test]
fn text_is_drawn_anew_for_its_size() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    let Some(text) = written("■") else { return };
    let (device, queue) = (&doc.device, &doc.queue);
    doc.canvas.add_text_layer(device, queue, "text", Text { size: 10.0, ..text }, Vec2::new(250.0, 256.0));
    assert!(doc.canvas.begin_transform(device, queue));
    let start = doc.canvas.transform_session.as_ref().unwrap().params;
    let large = TransformParams { scale_x: 20.0, scale_y: 20.0, ..start };
    doc.canvas.update_transform(device, queue, large);
    assert!(doc.canvas.commit_transform(device, queue));
    // From nothing to all of it within two pixels: not blurred
    let soft = (0..512).filter(|&x| {
        let alpha = doc.canvas.read_layer_pixels(1, device, queue)[(256 * 512 + x) * 4 + 3];
        alpha > 5 && alpha < 250
    });
    assert!(soft.count() <= 4);
    // It is in larger characters, not a larger picture of them
    assert_eq!(doc.placement(1).scale, Vec2::ONE);
    assert_eq!(text_of(&doc.canvas.layers[1].kind).size, 200.0);
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    assert_eq!(text_of(&doc.canvas.layers[1].kind).size, 10.0);
    assert!(doc.canvas.rasterize_layer(1));
}

#[test]
fn a_box_of_text_is_made_wider_from_the_side_that_is_held() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    let Some(text) = written("■ ■ ■ ■") else { return };
    let (device, queue) = (&doc.device, &doc.queue);
    doc.canvas.add_text_layer(device, queue, "text", text, Vec2::new(100.0, 100.0));
    // By its left side: the right one stays
    let held = Vec2::new(1.0, 0.0);
    let corner = doc.canvas.object_frame(1).unwrap().transform_point2(held);
    for (n, length) in [150.0, 90.0].into_iter().enumerate() {
        assert!(doc.canvas.set_line_length(device, queue, 1, length, (held, corner), n > 0));
        let frame = doc.canvas.object_frame(1).unwrap();
        assert!(frame.transform_point2(held).distance(corner) < 0.01);
        assert!((frame.matrix2.x_axis.x - length).abs() <= 3.0);
    }
    assert_eq!(doc.canvas.object_at(corner + Vec2::new(-10.0, 10.0)), Some(1));
    assert_eq!(doc.canvas.object_at(corner + Vec2::new(10.0, 10.0)), None);
    assert!(doc.canvas.undo(&doc.device, &doc.queue));
    assert_eq!(text_of(&doc.canvas.layers[1].kind).line_length, None, "one step");
    doc.canvas.toggle_layer_locked(1);
    assert_eq!(doc.canvas.object_frame(1), None);
}

#[test]
fn what_is_composed_is_shown_but_not_part_of_the_text() {
    let Some(mut doc) = Doc::all().into_iter().next() else {
        return;
    };
    let Some(text) = written("■■") else { return };
    let (device, queue) = (&doc.device, &doc.queue);
    doc.canvas.add_text_layer(device, queue, "text", text, Vec2::new(100.0, 100.0));
    let was = doc.canvas.read_layer_pixels(1, device, queue);
    let kind = doc.canvas.layers[1].kind.clone();
    let steps = doc.canvas.history.undo_len();
    let origin = |doc: &Doc| match &doc.canvas.layers[1].kind {
        LayerKind::Text { text, placement } => text.origin(placement),
        _ => panic!("not text"),
    };
    let before = origin(&doc);
    assert!(!doc.canvas.show_writing(device, queue, 1, Some(Writing { byte: 3, composed: "" })), "the same");
    assert!(doc.canvas.show_writing(device, queue, 1, Some(Writing { byte: 3, composed: "■■" })));
    assert_ne!(doc.canvas.read_layer_pixels(1, device, queue), was);
    assert_eq!(text_of(&doc.canvas.layers[1].kind).content, "■■");
    assert!(origin(&doc).distance(before) < 1e-3);
    assert!(doc.canvas.show_writing(device, queue, 1, None));
    assert_eq!(doc.canvas.read_layer_pixels(1, device, queue), was);
    assert_eq!(doc.canvas.layers[1].kind, kind);
    assert_eq!(doc.canvas.history.undo_len(), steps);
}
