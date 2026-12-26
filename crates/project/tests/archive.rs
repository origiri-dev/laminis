//! A document saved and opened again is the same document, in every pixel
//! format. Skipped without a GPU adapter.

use std::io::{Cursor, Write};

use laminis_canvas::{Canvas, CanvasBackground, LayerMask, LayerPart, TILE_SIZE, TileCoord};
use laminis_color::{BlendMode, PixelFormat, Precision};
use laminis_project::{Archive, FORMAT_VERSION};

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
        canvas.background = CanvasBackground::Checkerboard;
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
        assert_eq!(other.background, CanvasBackground::Checkerboard);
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
        error.to_string().contains("unsupported .laminis format 5"),
        "{error}"
    );
}
