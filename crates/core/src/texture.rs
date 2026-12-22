/// CPU-side RGBA8 pixel data for a texture, loaded from an image file or
/// generated procedurally (checkerboard placeholder, etc.). GPU upload
/// lives in `rafgra-viewport`; this is just the data.
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pixels", &format_args!("[{} bytes]", self.pixels.len()))
            .finish()
    }
}

impl Texture {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Self {
        assert_eq!(
            pixels.len(),
            (width * height * 4) as usize,
            "Texture pixels must be exactly width*height*4 (RGBA8) bytes"
        );
        Self { width, height, pixels }
    }

    /// Loads an image file (PNG, JPEG, ...) from disk, decoding it to
    /// RGBA8 regardless of its source format/bit-depth/color-type.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let image = image::open(path)?.into_rgba8();
        let (width, height) = image.dimensions();
        Ok(Self::new(width, height, image.into_raw()))
    }

    /// A `size`x`size` two-color checkerboard -- the renderer's default
    /// placeholder texture, and a handy pattern for anything else that
    /// wants an obviously-not-blank test texture.
    pub fn checkerboard(size: u32, a: [u8; 4], b: [u8; 4]) -> Self {
        let mut pixels = vec![0u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let color = if (x + y) % 2 == 0 { a } else { b };
                let i = ((y * size + x) * 4) as usize;
                pixels[i..i + 4].copy_from_slice(&color);
            }
        }
        Self::new(size, size, pixels)
    }
}
