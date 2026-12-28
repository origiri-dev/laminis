use laminis_color::BlendMode;
use laminis_psd::{Area, Content, Document, Layer, Mask, Pixels, PsdError, read, write};

fn block(left: i32, top: i32, width: u32, height: u32, color: [u8; 4]) -> Pixels {
    let area = Area { left, top, width, height };
    Pixels { area, rgba: color.repeat((width * height) as usize) }
}

/// Everything a layer can be, in folders in folders.
fn picture() -> Document {
    let mut shade = Layer::pixels("影", block(12, 10, 20, 9, [80, 40, 120, 200]));
    shade.clipped = true;
    shade.blend_mode = BlendMode::Multiply;
    shade.opacity = 128.0 / 255.0;
    let mut eye = Layer::pixels("右目", block(20, 14, 5, 5, [10, 20, 30, 255]));
    eye.mask = Some(Mask {
        enabled: true,
        area: Area { left: 20, top: 14, width: 5, height: 2 },
        values: vec![0, 64, 128, 192, 255, 1, 2, 3, 4, 5],
        outside: 255,
    });
    let mut eyes = Layer::folder("目", vec![eye]);
    eyes.content = match eyes.content {
        Content::Folder { layers, .. } => Content::Folder { expanded: false, layers },
        content => content,
    };
    let mut face = Layer::folder("顔", vec![Layer::pixels("肌", block(8, 6, 40, 30, [250, 210, 180, 255])), shade, eyes]);
    face.opacity = 204.0 / 255.0;
    let mut sketch = Layer::pixels("下描き 🖊", block(-3, -2, 9, 9, [255, 0, 0, 255]));
    sketch.visible = false;
    sketch.alpha_locked = true;
    sketch.locked = true;
    let empty = Layer::pixels("empty", Pixels::default());
    Document { width: 64, height: 48, dpi: 350.0, layers: vec![Layer::folder("空", vec![]), face, empty, sketch] }
}

fn flat(document: &Document) -> Vec<u8> {
    vec![128; (document.width * document.height * 4) as usize]
}

#[test]
fn a_picture_comes_back_as_it_was() {
    let picture = picture();
    let bytes = write(&picture, &flat(&picture)).unwrap();
    assert_eq!(read(&bytes).unwrap(), picture);
}

#[test]
fn every_blend_mode_comes_back() {
    let layers = BlendMode::ALL.map(|mode| {
        let mut layer = Layer::pixels(mode.name(), block(0, 0, 2, 2, [1, 2, 3, 4]));
        layer.blend_mode = mode;
        layer
    });
    let picture = Document { width: 2, height: 2, dpi: 72.0, layers: layers.into() };
    assert_eq!(read(&write(&picture, &flat(&picture)).unwrap()).unwrap(), picture);
}

#[test]
fn what_is_transparent_around_a_layer_is_left_out() {
    let mut wide = block(0, 0, 10, 10, [0; 4]);
    for (x, y) in [(3, 4), (6, 5)] {
        wide.rgba[(y * 10 + x) * 4 + 3] = 255;
    }
    let trimmed = wide.trimmed();
    assert_eq!(trimmed.area, Area { left: 3, top: 4, width: 4, height: 2 });
    assert_eq!(trimmed.rgba.chunks(4).filter(|p| p[3] == 255).count(), 2);
    assert!(block(0, 0, 4, 4, [9, 9, 9, 0]).trimmed().area.is_empty());
}

#[test]
fn a_mask_hides_pixels() {
    let mut pixels = block(0, 0, 3, 1, [7, 7, 7, 200]);
    let area = Area { left: 1, top: 0, width: 1, height: 1 };
    let mut mask = Mask { enabled: true, area, values: vec![128], outside: 0 };
    pixels.apply(&mask);
    assert_eq!([pixels.rgba[3], pixels.rgba[7], pixels.rgba[11]], [0, 100, 0]);
    mask.enabled = false;
    assert_eq!(mask.at(0, 0), 255);
}

#[test]
fn a_document_without_layers_is_one_layer() {
    let picture = Document { width: 3, height: 2, dpi: 72.0, layers: vec![] };
    let read = read(&write(&picture, &[10, 20, 30, 255].repeat(6)).unwrap()).unwrap();
    let Content::Pixels(pixels) = &read.layers[0].content else { panic!("a folder") };
    assert_eq!(pixels.rgba, [10, 20, 30, 255].repeat(6));
}

#[test]
fn damaged_files_are_errors_and_nothing_worse() {
    assert!(matches!(read(b"\x89PNG and so on"), Err(PsdError::NotPsd)));
    let picture = picture();
    let bytes = write(&picture, &flat(&picture)).unwrap();
    let end = bytes.len();
    for cut in 0..end {
        let _ = read(&bytes[..cut]);
    }
    for at in 0..end {
        for value in [0, 1, 127, 255] {
            let mut damaged = bytes.clone();
            damaged[at] = value;
            let _ = read(&damaged);
        }
    }
}
