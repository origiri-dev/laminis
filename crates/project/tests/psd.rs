//! A canvas saved as a PSD and opened again. Skipped without a GPU adapter.

use laminis_canvas::Canvas;
use laminis_color::{BlendMode, PixelFormat};
use laminis_project::{canvas_to_psd_document, load_psd, load_psd_into_canvas, save_canvas_as_psd};
use laminis_psd::{Area, Content, Document, Layer, Mask, Pixels};

fn block(left: i32, top: i32, width: u32, height: u32, color: [u8; 4]) -> Pixels {
    let area = Area { left, top, width, height };
    Pixels { area, rgba: color.repeat((width * height) as usize) }
}

#[test]
fn a_canvas_keeps_what_a_psd_has() {
    let options = wgpu::RequestAdapterOptions::default();
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
    let (device, queue) = pollster::block_on(device).unwrap();
    let blank = |format| Canvas::new(&device, 64, 64, wgpu::TextureFormat::Rgba8Unorm, format);

    // Over the edge between two tiles.
    let mut shade = Layer::pixels("影", block(240, 20, 40, 30, [0, 0, 255, 128]));
    shade.clipped = true;
    shade.blend_mode = BlendMode::Multiply;
    shade.opacity = 0.5;
    shade.mask = Some(Mask {
        enabled: true,
        area: Area { left: 0, top: 0, width: 256, height: 200 },
        values: vec![0; 256 * 200],
        outside: 255,
    });
    let skin = Layer::pixels("肌", block(230, 10, 60, 60, [255, 200, 100, 255]));
    let mut face = Layer::folder("顔", vec![skin, shade]);
    face.opacity = 0.8;
    let mut hidden = Layer::pixels("下描き", block(0, 0, 5, 5, [255, 0, 0, 255]));
    hidden.visible = false;
    let document = Document { width: 300, height: 200, dpi: 350.0, layers: vec![face, hidden] };

    let mut canvas = blank(PixelFormat::default());
    load_psd_into_canvas(&mut canvas, &document, &device, &queue).unwrap();
    assert_eq!((canvas.width, canvas.height, canvas.dpi), (300, 200, 350));
    let names: Vec<_> = canvas.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["肌", "影", "顔", "下描き"]);
    assert_eq!(canvas.layers[0].parent_id, Some(canvas.layers[2].id));

    let path = std::env::temp_dir().join(format!("laminis-{}.psd", std::process::id()));
    save_canvas_as_psd(&mut canvas, &device, &queue, &path).unwrap();
    let saved = load_psd(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut expected = document.clone();
    let Content::Folder { layers, .. } = &mut expected.layers[0].content else { unreachable!() };
    // Opacity is saved in 255 steps.
    layers[1].opacity = 128.0 / 255.0;
    assert_eq!(saved, expected);

    // A folder's mask goes into its layers, for a canvas has none there.
    let mut masked = document;
    let area = Area { left: 230, top: 10, width: 10, height: 60 };
    masked.layers[0].mask = Some(Mask { enabled: true, area, values: vec![255; 600], outside: 0 });
    load_psd_into_canvas(&mut canvas, &masked, &device, &queue).unwrap();
    let read = canvas_to_psd_document(&canvas, &device, &queue);
    let Content::Folder { layers, .. } = &read.layers[0].content else { panic!("no folder") };
    let Content::Pixels(skin) = &layers[0].content else { panic!("a folder") };
    assert_eq!(skin.area, area);
}
