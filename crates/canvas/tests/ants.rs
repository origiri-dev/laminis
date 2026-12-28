//! The outline of the selection and the box of a transform, on the screen. Skipped without a GPU adapter.

use std::collections::BTreeSet;

use glam::{Affine2, IVec2, Vec2};
use laminis_canvas::{
    AntsStyle, Canvas, HandleBox, HandleStyle, PixelFormat, SelectionDraft, SelectionMode,
};

const CANVAS: u32 = 64;
/// A row of the picture must be a multiple of 256 bytes.
const SCREEN: u32 = 256;
/// Neither is a color of the canvas or of what is around it.
const LIGHT: [u8; 4] = [255, 0, 0, 255];
const DARK: [u8; 4] = [0, 0, 255, 255];

type Pixels = BTreeSet<(u32, u32)>;

struct Screen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    canvas: Canvas,
}

impl Screen {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let options = wgpu::RequestAdapterOptions::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            eprintln!("no GPU adapter: skipped");
            return None;
        };
        let device = adapter.request_device(&wgpu::DeviceDescriptor::default());
        let (device, queue) = pollster::block_on(device).unwrap();
        let format = PixelFormat::all().next().unwrap();
        let display = wgpu::TextureFormat::Rgba8Unorm;
        let mut canvas = Canvas::new(&device, CANVAS, CANVAS, display, format);
        canvas.transform.viewport_size = Vec2::splat(SCREEN as f32);
        canvas.ants_style = AntsStyle {
            light: LIGHT.map(|c| f32::from(c) / 255.0),
            dark: DARK.map(|c| f32::from(c) / 255.0),
            ..AntsStyle::default()
        };
        Some(Self {
            device,
            queue,
            canvas,
        })
    }

    fn show(&mut self) -> Vec<[u8; 4]> {
        let size = wgpu::Extent3d {
            width: SCREEN,
            height: SCREEN,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(SCREEN * SCREEN * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let view = texture.create_view(&Default::default());
        self.canvas
            .composite(&self.device, &self.queue, &mut encoder, &view);
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SCREEN * 4),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = buffer.slice(..).get_mapped_range().unwrap();
        bytes.as_chunks::<4>().0.to_vec()
    }

    /// Where the outline is, light or dark.
    fn outline(&mut self) -> Pixels {
        self.pixels(&[LIGHT, DARK])
    }

    fn pixels(&mut self, colors: &[[u8; 4]]) -> Pixels {
        let shown = self.show();
        let at = |i: usize| (i as u32 % SCREEN, i as u32 / SCREEN);
        let of_them = shown.iter().enumerate().filter(|(_, p)| colors.contains(p));
        of_them.map(|(i, _)| at(i)).collect()
    }

    fn select(&mut self, from: Vec2, to: Vec2) {
        self.canvas
            .select_rect(&self.device, &self.queue, from, to, SelectionMode::Replace);
    }
}

/// How many pixels of the outline are in each row and column through the
/// middle of the screen, which it crosses twice.
fn thickness(outline: &Pixels) -> [usize; 2] {
    let middle = SCREEN / 2;
    [
        outline.iter().filter(|(_, y)| *y == middle).count(),
        outline.iter().filter(|(x, _)| *x == middle).count(),
    ]
}

#[test]
fn the_outline_is_as_wide_at_every_zoom() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    screen.select(Vec2::splat(20.0), Vec2::splat(44.0));
    for zoom in [0.3, 0.5, 1.0, 2.7, 8.0] {
        screen.canvas.transform.zoom = zoom;
        assert_eq!(thickness(&screen.outline()), [2, 2], "at {zoom}");
    }
    screen.canvas.ants_style.width_px = 3.0;
    screen.canvas.transform.zoom = 4.0;
    assert_eq!(thickness(&screen.outline()), [6, 6]);
}

#[test]
fn a_dragged_rectangle_looks_as_it_will_once_selected() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    // Not on whole pixels, and from the lower right corner.
    let (from, to) = (Vec2::new(43.3, 40.6), Vec2::new(12.2, 9.8));
    for (zoom, flip) in [(0.5, false), (1.0, false), (3.0, true), (5.5, false)] {
        screen.canvas.transform.zoom = zoom;
        screen.canvas.transform.flip_x = flip;
        screen.canvas.deselect(&screen.device, &screen.queue);
        assert!(!screen.canvas.shows_ants());
        assert!(screen.outline().is_empty());

        screen.canvas.selection_draft = Some(SelectionDraft::Rect(from, to));
        assert!(screen.canvas.shows_ants());
        let (light, dark) = (screen.pixels(&[LIGHT]), screen.pixels(&[DARK]));
        screen.canvas.selection_draft = None;
        screen.select(from, to);
        // The mask's corners are open where only their tip is a pixel.
        let apart = |a: &Pixels, b: &Pixels| a.symmetric_difference(b).count();
        let off = apart(&light, &screen.pixels(&[LIGHT])) + apart(&dark, &screen.pixels(&[DARK]));
        assert!(off <= 4, "{off} pixels at {zoom}");
        assert!(light.len() > 10 && dark.len() > 10);
    }
}

#[test]
fn a_dragged_ellipse_is_one_not_a_rounded_rectangle() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    let (from, to) = (Vec2::new(4.0, 24.0), Vec2::new(60.0, 40.0));
    screen.canvas.transform.zoom = 4.0;
    screen.canvas.selection_draft = Some(SelectionDraft::Ellipse(from, to));
    let outline = screen.outline();
    let radius = (to - from) * 0.5;
    for &(x, y) in &outline {
        let at = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        let at = screen.canvas.transform.screen_to_canvas(at) - (from + to) * 0.5;
        let share = (at / radius).length();
        assert!((share - 1.0).abs() < 0.06, "{share} at {x} {y}");
    }
    assert!(outline.len() > 300);
}

#[test]
fn the_dashes_move_and_a_lasso_is_drawn_where_it_went() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    let went = vec![
        Vec2::new(10.0, 10.0),
        Vec2::new(50.0, 10.0),
        Vec2::new(50.0, 40.0),
    ];
    screen.canvas.selection_draft = Some(SelectionDraft::Lasso(went));
    let (all, light) = (screen.outline(), screen.pixels(&[LIGHT]));
    // It is open: nothing goes back to where it began.
    assert_eq!(all.len(), 41 + 30);
    let style = screen.canvas.ants_style;
    screen.canvas.ants_time = style.dash_px / style.speed_px;
    let moved = screen.pixels(&[LIGHT]);
    assert_eq!(moved.len() + light.len(), all.len());
    assert!(moved.is_disjoint(&light));
}

#[test]
fn the_outline_of_everything_is_around_the_canvas() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    screen.canvas.select_all(&screen.device, &screen.queue);
    screen.canvas.transform.zoom = 2.0;
    assert_eq!(thickness(&screen.outline()), [2, 2]);
    screen.canvas.transform.rotation = 0.6;
    assert!(screen.outline().len() > 4 * 90);
}

#[test]
fn a_dragged_selection_is_outlined_where_it_will_be() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    screen.canvas.transform.zoom = 3.0;
    screen.select(Vec2::splat(20.0), Vec2::splat(30.0));
    screen.canvas.selection_offset = Some(Vec2::new(12.0, -7.0));
    let dragged = screen.outline();
    screen.canvas.selection_offset = None;
    let before = screen.outline();
    let by = IVec2::new(12, -7);
    screen.canvas.move_selection(&screen.device, &screen.queue, by);
    let moved = screen.outline();
    assert_eq!(dragged, moved);
    assert_ne!(before, moved);
    assert!(screen.canvas.undo(&screen.device, &screen.queue));
    assert_eq!(screen.outline(), before);
}

#[test]
fn an_upright_box_has_sharp_lines_and_its_handles_are_filled() {
    let Some(mut screen) = Screen::new() else {
        return;
    };
    let color = |c: [u8; 4]| c.map(|v| f32::from(v) / 255.0);
    const FILL: [u8; 4] = [0, 255, 0, 255];
    let style = HandleStyle {
        fill: color(FILL),
        line: color(LIGHT),
        edge: color(DARK),
        line_width_px: 1.0,
        edge_width_px: 1.0,
        handle_line_width_px: 1.0,
        size_px: 9.0,
    };
    // Not on whole pixels.
    let frame = Affine2::from_cols(Vec2::X * 100.0, Vec2::Y * 60.0, Vec2::new(50.3, 90.6));
    let corner = frame.transform_point2(Vec2::ZERO);
    screen.canvas.handles = Some(HandleBox {
        frame,
        squares: vec![corner],
        turn: Some((Vec2::new(100.3, 60.6), Vec2::new(100.3, 90.6))),
        style,
    });
    let (line, edge) = (screen.pixels(&[LIGHT]), screen.pixels(&[DARK]));
    // Across its left and right side: one of the line, one of the edge.
    let across = |pixels: &Pixels, y: u32| pixels.iter().filter(|p| p.1 == y).count();
    assert_eq!((across(&line, 120), across(&edge, 120)), (2, 2));
    // The line to the round handle, with an edge on both sides.
    assert_eq!((across(&line, 78), across(&edge, 78)), (1, 2));
    let filled = screen.pixels(&[FILL]);
    assert!(filled.contains(&(50, 90)) && filled.contains(&(100, 60)));
    // The square one is 9 across with its line, the round one less at its corners.
    assert_eq!(across(&filled, 90), 7);
    let square = filled.iter().filter(|p| p.0 < 70).count();
    assert_eq!(square, 49);
    let round = filled.len() - square;
    assert!((25..45).contains(&round), "{round}");
}
