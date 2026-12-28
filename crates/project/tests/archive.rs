//! A document saved and opened again is the same document, in every pixel
//! format. Skipped without a GPU adapter.

use std::io::{Cursor, Write};
use std::sync::Arc;

use glam::Vec2;
use laminis_canvas::{Canvas, Direction, Text, LayerKind, LayerMask, LayerPart, TILE_SIZE, TileCoord};
use laminis_color::{BlendMode, PixelFormat, Precision};
use laminis_project::{
    Archive, FORMAT_VERSION, ImageExportOptions, LayerContent, export_canvas_to_png,
};

#[test]
fn every_pixel_format_is_saved_exactly() {
    let options = wgpu::RequestAdapterOptions::default();
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
    let (device, queue) = pollster::block_on(device).unwrap();
    let blank = |format| {
        let display = wgpu::TextureFormat::Rgba8Unorm;
        Canvas::new(&device, 300, 40, display, format)
    };
    for format in PixelFormat::all() {
        let mut canvas = blank(format);
        canvas.add_layer(&device, "shade");
        canvas.layers[1].blend_mode = BlendMode::SoftLight;
        canvas.layers[1].opacity = 0.4;
        let teal = LayerKind::Fill { color: [0.1, 0.5, 0.6, 1.0] };
        let layer = canvas.new_layer(&device, &queue, 7, teal.clone(), "teal");
        canvas.layers.push(layer);
        let picture: Vec<u8> = (0..30 * 20).flat_map(|n: u32| [n as u8, 90, 200, 255]).collect();
        let options = ImageExportOptions::new(format.blend_space);
        let picture_file: Arc<[u8]> = export_canvas_to_png(&picture, 30, 20, &options).unwrap().into();
        for _ in 0..2 {
            let file = picture_file.clone();
            let image = canvas.embed_image(&device, &queue, 30, 20, &picture, file).unwrap();
            canvas.select_layer(canvas.layers.len() - 1);
            canvas.add_image_layer(&device, &queue, "picture", image, Some(Vec2::new(40.0, 20.0)));
        }
        let LayerKind::Image { mut placement, .. } = canvas.layers[4].kind.clone() else {
            panic!("no image layer");
        };
        placement.rotation = 0.3;
        placement.scale = Vec2::new(-2.0, 1.5);
        assert!(canvas.place_layer(&device, &queue, 4, placement, false));
        let shown = canvas.read_layer_pixels(4, &device, &queue);
        let text = Text { content: "漢字《かんじ》".into(), direction: Direction::Down, ..Text::default() };
        canvas.add_text_layer(&device, &queue, "text", text, Vec2::new(200.5, 3.0));
        let bytes: Vec<u8> = (0..(TILE_SIZE * TILE_SIZE) as usize)
            .flat_map(|n| {
                let [a, b] = [(n % 251) as u8, (n / 256) as u8];
                match format.precision {
                    Precision::U8 => vec![a, b, a ^ b, 255],
                    // Any half floats below 1.0 (0x3c00).
                    Precision::F16 => vec![a, b % 0x3c, b, a % 0x3c, a, 0x20, 0, 0x3c],
                }
            })
            .collect();
        let at = TileCoord::new(1, 0);
        canvas.write_tile_raw(&device, &queue, 1, LayerPart::Pixels, at, &bytes);
        canvas.layers[1].mask = Some(LayerMask {
            tiles: Default::default(),
            enabled: false,
        });
        let mask_at = TileCoord::new(1, 0);
        canvas.write_tile_raw(&device, &queue, 1, LayerPart::Mask, mask_at, &bytes);

        let mut file = Vec::new();
        let archive = Archive::from_canvas(&mut canvas, &device, &queue);
        archive.save_to_writer(Cursor::new(&mut file)).unwrap();
        let opened = Archive::load_from_reader(Cursor::new(file)).unwrap();
        // Into a canvas of the default format, as the editor does.
        let mut other = blank(PixelFormat::default());
        opened
            .restore_into_canvas(&mut other, &device, &queue)
            .unwrap();

        assert_eq!(other.pixel_format(), format);
        assert_eq!((other.width, other.height), (300, 40));
        assert_eq!(other.layers[2].kind, teal);
        assert_eq!(other.layers[2].tiles.len(), 2);
        assert!(!opened.tiles.keys().any(|&(id, ..)| id >= 7), "only what makes them is stored");
        assert_eq!(opened.images, [picture_file], "stored once, as it was");
        for n in [3, 4] {
            assert_eq!(other.layers[n].kind, canvas.layers[n].kind);
        }
        let (saved, read) = (&canvas.layers[5].kind, &other.layers[5].kind);
        let (LayerKind::Text { text: a, .. }, LayerKind::Text { text: b, .. }) = (saved, read) else {
            panic!("no text layer");
        };
        assert_eq!(a, b);
        let centers = [saved, read].map(|kind| kind.placement().unwrap().center);
        assert!(centers[0].distance(centers[1]) < 1e-3);
        assert_eq!(other.read_layer_pixels(4, &device, &queue), shown);
        assert!(other.next_layer_id > 7);
        assert_eq!(other.layers[1].blend_mode, BlendMode::SoftLight);
        assert_eq!(other.layers[1].opacity, 0.4);
        let slot = other.layers[1].tiles.get_slot(at).unwrap();
        assert_eq!(
            other.read_slot_raw(&device, &queue, slot),
            bytes,
            "{format:?}"
        );
        let mask = other.layers[1].mask.as_ref().unwrap();
        assert!(!mask.enabled);
        assert_eq!(mask.tiles.coords().collect::<Vec<_>>(), [mask_at]);
        let slot = mask.tiles.get_slot(mask_at).unwrap();
        assert_eq!(other.read_slot_raw(&device, &queue, slot), bytes);
        assert!(other.layers[0].mask.is_none());
    }
}

#[test]
fn another_format_version_is_refused() {
    let mut file = Vec::new();
    let mut zip = zip::ZipWriter::new(Cursor::new(&mut file));
    zip.start_file("manifest.json", zip::write::SimpleFileOptions::default())
        .unwrap();
    write!(zip, r#"{{ "format_version": {} }}"#, FORMAT_VERSION + 1).unwrap();
    zip.finish().unwrap();
    let error = Archive::load_from_reader(Cursor::new(file)).unwrap_err();
    assert!(
        error.to_string().contains("unsupported .laminis format 6"),
        "{error}"
    );
}

/// A document of format 4 with a folder and a layer in it, on paper.
fn on_paper(paper: &str) -> Archive {
    let layer = |id: u32, parent: &str, folder: bool| {
        format!(
            r#"{{ "id": {id}, "name": "{id}", "is_folder": {folder}, "expanded": {folder},
                "parent_id": {parent}, "visible": true, "opacity": 1.0, "blend_mode": "Normal",
                "alpha_lock": false, "clip_to_below": false, "reference": false,
                "locked": false, "tile_coords": [] }}"#
        )
    };
    let mut file = Vec::new();
    let mut zip = zip::ZipWriter::new(Cursor::new(&mut file));
    zip.start_file("manifest.json", zip::write::SimpleFileOptions::default())
        .unwrap();
    write!(
        zip,
        r#"{{ "format_version": 4, "app_version": "0.1.0", "width": 300, "height": 40, "dpi": 72,
            "blend_space": "srgb", "precision": "u8", "background": "{paper}",
            "active_layer_idx": 0, "next_layer_id": 3, "layers": [{}, {}] }}"#,
        layer(1, "2", false),
        layer(2, "null", true),
    )
    .unwrap();
    zip.finish().unwrap();
    Archive::load_from_reader(Cursor::new(file)).unwrap()
}

#[test]
fn the_paper_of_an_older_format_becomes_a_fill_layer() {
    for (paper, color) in [("white", [1.0; 4]), ("dark", [0.16, 0.16, 0.18, 1.0])] {
        let manifest = on_paper(paper).manifest;
        let contents: Vec<_> = manifest.layers.iter().map(|layer| layer.content.clone()).collect();
        let expected = [
            LayerContent::Fill { color },
            LayerContent::Raster { tile_coords: vec![] },
            LayerContent::Folder { expanded: true },
        ];
        assert_eq!(contents, expected);
        assert_eq!(manifest.layers[0].id, 3);
        assert_eq!((manifest.active_layer_idx, manifest.next_layer_id), (1, 4));
    }
    let manifest = on_paper("checker").manifest;
    assert_eq!(manifest.layers.len(), 2);
    assert_eq!((manifest.active_layer_idx, manifest.next_layer_id), (0, 3));
}
