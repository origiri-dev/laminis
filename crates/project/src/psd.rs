//! Photoshop documents on a canvas.

use std::path::Path;

use laminis_canvas::tile::{TILE_PIXELS, tiles_for_rect};
use laminis_canvas::{Canvas, CanvasBackground, Layer, LayerMask, LayerPart, SparseTileGrid, TILE_SIZE, TileCoord};
use laminis_color::PixelFormat;
use laminis_psd::{Area, Content, Document, Mask, Pixels};

use crate::error::{ProjectError, Result};

/// The longest side of a canvas.
const LONGEST: u32 = 8192;

/// The layers of a canvas as they are, with folders and masks. The paper
/// under them is no layer.
pub fn canvas_to_psd_document(canvas: &Canvas, device: &wgpu::Device, queue: &wgpu::Queue) -> Document {
    // A folder comes after what is in it, so its layers wait for it here.
    let mut waiting: Vec<(Option<u32>, laminis_psd::Layer)> = Vec::new();
    for layer in &canvas.layers {
        let mut out = if layer.is_folder() {
            let inside = waiting.extract_if(.., |(parent, _)| *parent == Some(layer.id));
            let mut folder = laminis_psd::Layer::folder(&layer.name, inside.map(|(_, l)| l).collect());
            if let Content::Folder { expanded, .. } = &mut folder.content {
                *expanded = layer.is_expanded();
            }
            folder
        } else {
            let space = canvas.pixel_format().blend_space;
            let (area, pixels) = tile_values(canvas, device, queue, &layer.tiles, |p| space.leave_u8(p));
            laminis_psd::Layer::pixels(&layer.name, Pixels { area, rgba: pixels.concat() }.trimmed())
        };
        out.visible = layer.visible;
        out.opacity = layer.opacity;
        out.blend_mode = layer.blend_mode;
        out.clipped = layer.clip_to_below;
        out.alpha_locked = layer.alpha_lock;
        out.locked = layer.locked;
        out.mask = layer.mask.as_ref().map(|mask| {
            // A canvas stores what is hidden, a file what shows.
            let shows = |p: [f32; 4]| 255 - (p[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            let (area, values) = tile_values(canvas, device, queue, &mask.tiles, shows);
            // No tile hides nothing.
            Mask { enabled: mask.enabled, area, values, outside: 255 }
        });
        waiting.push((layer.parent_id, out));
    }
    Document {
        width: canvas.width,
        height: canvas.height,
        dpi: canvas.dpi as f32,
        layers: waiting.into_iter().map(|(_, layer)| layer).collect(),
    }
}

/// The pixels of a grid, each by `value`, over all of its tiles; places
/// without a tile are transparent.
fn tile_values<T: Clone>(
    canvas: &Canvas,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    grid: &SparseTileGrid,
    value: impl Fn([f32; 4]) -> T,
) -> (Area, Vec<T>) {
    let coords: Vec<TileCoord> = grid.coords().collect();
    let edges = |along: fn(&TileCoord) -> u32, side: u32| {
        let from = coords.iter().map(along).min().unwrap_or(0) * TILE_SIZE;
        let to = coords.iter().map(|c| (along(c) + 1) * TILE_SIZE).max().unwrap_or(0).min(side);
        (from, to.saturating_sub(from))
    };
    let ((left, width), (top, height)) = (edges(|c| c.tx, canvas.width), edges(|c| c.ty, canvas.height));
    let area = Area { left: left as i32, top: top as i32, width, height };
    let mut out = vec![value([0.0; 4]); width as usize * height as usize];
    for (coord, slot) in grid.iter_slots() {
        let pixels = canvas.pixel_format().decode(&canvas.read_slot_raw(device, queue, slot));
        for (pixel, (x, y)) in pixels.into_iter().zip(places(coord)) {
            if let Some(index) = area.index(x, y) {
                out[index] = value(pixel);
            }
        }
    }
    (area, out)
}

/// Where the pixels of a tile are on the canvas.
fn places(coord: TileCoord) -> impl Iterator<Item = (i32, i32)> {
    let (left, top) = coord.pixel_origin();
    (0..TILE_PIXELS as u32).map(move |n| ((left + n % TILE_SIZE) as i32, (top + n / TILE_SIZE) as i32))
}

/// Saves a canvas as a Photoshop document, over an old one only once all of
/// it is written.
pub fn save_canvas_as_psd(canvas: &mut Canvas, device: &wgpu::Device, queue: &wgpu::Queue, path: &Path) -> Result<()> {
    let flat = canvas.export_preview_pixels(device, queue);
    let bytes = laminis_psd::write(&canvas_to_psd_document(canvas, device, queue), &flat)?;
    let partial = path.with_extension("psd.tmp");
    std::fs::write(&partial, bytes)?;
    std::fs::rename(&partial, path)?;
    Ok(())
}

pub fn load_psd(path: &Path) -> Result<Document> {
    Ok(laminis_psd::read(&std::fs::read(path)?)?)
}

/// Makes the canvas this document. What a canvas has no layers for is put
/// into the pixels: the masks of folders, and what is past the edges is cut.
pub fn load_psd_into_canvas(
    canvas: &mut Canvas,
    document: &Document,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<()> {
    let (width, height) = (document.width, document.height);
    if width.max(height) > LONGEST {
        let message = format!("{width} x {height} is larger than a canvas can be ({LONGEST})");
        return Err(ProjectError::InvalidProject(message));
    }
    let (dpi, format) = (document.dpi.round() as u32, PixelFormat::default());
    canvas.reset_document(device, queue, width, height, dpi, CanvasBackground::White, format);
    // The blank layer it begins with has no tiles to give back.
    canvas.layers.clear();
    canvas.next_layer_id = 1;
    put_layers(canvas, &document.layers, None, &mut Vec::new(), (device, queue));
    canvas.active_layer_idx = canvas.layers.iter().rposition(|l| !l.is_folder()).unwrap_or(0);
    canvas.mark_all_occupied_dirty();
    Ok(())
}

fn put_layers<'a>(
    canvas: &mut Canvas,
    layers: &'a [laminis_psd::Layer],
    parent: Option<u32>,
    folder_masks: &mut Vec<&'a Mask>,
    gpu: (&wgpu::Device, &wgpu::Queue),
) {
    for from in layers {
        let id = canvas.next_layer_id;
        canvas.next_layer_id += 1;
        let mut layer = match &from.content {
            Content::Folder { expanded, layers } => {
                let hides = folder_masks.len();
                folder_masks.extend(&from.mask);
                put_layers(canvas, layers, Some(id), folder_masks, gpu);
                folder_masks.truncate(hides);
                let mut folder = Layer::new_folder(id, from.name.clone());
                folder.set_expanded(*expanded);
                folder
            }
            Content::Pixels(_) => Layer::new(id, from.name.clone()),
        };
        layer.parent_id = parent;
        layer.visible = from.visible;
        layer.opacity = from.opacity;
        layer.blend_mode = from.blend_mode;
        layer.clip_to_below = from.clipped;
        layer.alpha_lock = from.alpha_locked;
        layer.locked = from.locked;
        canvas.layers.push(layer);
        let Content::Pixels(pixels) = &from.content else {
            continue;
        };

        let index = canvas.layers.len() - 1;
        let mut pixels = pixels.clone();
        folder_masks.iter().for_each(|mask| pixels.apply(mask));
        let space = canvas.pixel_format().blend_space;
        put_tiles(canvas, index, LayerPart::Pixels, pixels.area, gpu, |x, y| {
            let at = pixels.area.index(x, y).map(|index| index * 4);
            at.map_or([0.0; 4], |at| space.enter_u8(std::array::from_fn(|c| pixels.rgba[at + c])))
        });
        if let Some(mask) = &from.mask {
            canvas.layers[index].mask = Some(LayerMask { tiles: SparseTileGrid::new(), enabled: mask.enabled });
            let whole = Area { left: 0, top: 0, width: canvas.width, height: canvas.height };
            let area = if mask.outside == 255 { mask.area } else { whole };
            put_tiles(canvas, index, LayerPart::Mask, area, gpu, |x, y| {
                let shows = mask.area.index(x, y).map_or(mask.outside, |index| mask.values[index]);
                [0.0, 0.0, 0.0, 1.0 - f32::from(shows) / 255.0]
            });
        }
    }
}

/// Fills the tiles an area touches, but for those that stay transparent.
fn put_tiles(
    canvas: &mut Canvas,
    layer: usize,
    part: LayerPart,
    area: Area,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    pixel: impl Fn(i32, i32) -> [f32; 4],
) {
    if area.is_empty() {
        return;
    }
    let (left, top) = (area.left as f32, area.top as f32);
    let (right, bottom) = (left + area.width as f32, top + area.height as f32);
    let (width, height) = (canvas.width as i32, canvas.height as i32);
    for coord in tiles_for_rect(left, top, right, bottom, canvas.width, canvas.height) {
        let inside = |(x, y)| if x < width && y < height { pixel(x, y) } else { [0.0; 4] };
        let pixels: Vec<[f32; 4]> = places(coord).map(inside).collect();
        if pixels.iter().any(|p| p[3] > 0.0) {
            let bytes = canvas.pixel_format().encode(&pixels);
            canvas.write_tile_raw(device, queue, layer, part, coord, &bytes);
        }
    }
}
