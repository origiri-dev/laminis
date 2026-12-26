//! Strokes on real layers, and undoing them and what was done to the layers.
//! Skipped without a GPU adapter.

use glam::Vec2;
use laminis_brush::{
    BrushEffect, BrushLibrary, BrushSettings, DabInstance, builtin_grain_textures,
    builtin_tip_textures,
};
use laminis_canvas::{
    BrushPreviewer, Canvas, FillSettings, PixelFormat, StrokeStyle, TILE_SIZE, TileCoord, TileSlot,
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
            assert!(self.canvas.undo());
            before(self);
            assert!(self.canvas.redo());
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
        assert!(doc.canvas.undo() && doc.canvas.undo());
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
    assert!(doc.canvas.undo() && doc.canvas.undo());
    doc.assert_color(1, NOTHING);
    assert!(doc.canvas.undo());
    assert_eq!(doc.names(), ["Layer 1"]);
    assert!(doc.canvas.undo());
    doc.assert_color(0, NOTHING);
    for _ in 0..4 {
        assert!(doc.canvas.redo());
    }
    assert!(!doc.canvas.redo());
    assert!(doc.canvas.undo());
    doc.assert_color(1, GREEN);

    // Put away while removed
    assert!(doc.canvas.remove_layer(1));
    doc.canvas.offload_all_layers(&doc.device, &doc.queue);
    assert_eq!(doc.canvas.history.undo_gpu_tile_count(), 0);
    assert!(doc.canvas.undo());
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
    assert!(doc.canvas.undo());
    doc.canvas.layers[1].parent_id = folder;
    assert!(doc.canvas.reorder_layer(0, 1));
    doc.there_and_back(
        |d| assert_eq!(d.canvas.layers[0].parent_id, None),
        |d| assert_eq!(d.canvas.layers[1].parent_id, folder),
    );

    // A folder goes and comes back with what is in it
    assert!(doc.canvas.undo());
    assert!(doc.canvas.remove_layer(2));
    doc.there_and_back(
        |d| {
            assert_eq!(d.names(), ["Layer 1", "above", "folder"]);
            assert_eq!(d.canvas.layers[1].parent_id, folder);
        },
        |d| assert_eq!(d.names(), ["Layer 1"]),
    );
    assert!(doc.canvas.undo());
    assert!(doc.canvas.duplicate_layer(2));
    doc.there_and_back(
        |d| assert_eq!(d.canvas.layers.len(), 3),
        |d| assert_eq!(d.canvas.layers.len(), 5),
    );
    assert!(doc.canvas.undo());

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
            assert!(doc.canvas.undo());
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
        let pictures = doc.canvas.layer_thumbnails(&doc.device, &doc.queue, &[0, 1], 64);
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

        assert!(doc.canvas.undo());
        assert_ne!(versions(&doc).1, painted.1);
    }
}
