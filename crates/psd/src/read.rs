use laminis_color::BlendMode;

use crate::pack::{Rows, unpack};
use crate::{Area, BLEND_KEYS, Content, Document, Layer, Mask, PASS_THROUGH, Pixels, PsdError, Result};

/// Reads a document. One without layers has its picture as a single one.
pub fn read(bytes: &[u8]) -> Result<Document> {
    let mut file = Bytes(bytes);
    if file.take(4).ok() != Some(b"8BPS") {
        return Err(PsdError::NotPsd);
    }
    let large = match file.u16()? {
        1 => false,
        2 => true,
        _ => return Err(PsdError::NotPsd),
    };
    file.take(6)?;
    let channels = file.u16()?;
    let (height, width) = (file.u32()?, file.u32()?);
    let depth = file.u16()?;
    let gray = match file.u16()? {
        1 => true,
        3 => false,
        mode => {
            let name = match mode {
                0 => "Bitmap",
                2 => "Indexed",
                4 => "CMYK",
                7 => "Multichannel",
                8 => "Duotone",
                9 => "Lab",
                _ => "Unknown color mode",
            };
            return Err(PsdError::Unsupported(name.into()));
        }
    };
    if !matches!(depth, 8 | 16) {
        return Err(PsdError::Unsupported(format!("{depth} bit")));
    }
    let kind = Kind { large, depth, gray };
    file.block(false)?;
    let dpi = resolution(file.block(false)?).unwrap_or(72.0);

    let mut section = file.block(large)?;
    let mut layers = Vec::new();
    if !section.0.is_empty() {
        layers = kind.layers(section.block(large)?)?;
        // The layers of finer documents are in a block of their own.
        if layers.is_empty() && section.block(false).is_ok() {
            section.each_tag(large, 4, |key, data| {
                if matches!(key, b"Lr16" | b"Layr") && layers.is_empty() {
                    layers = kind.layers(data)?;
                }
                Ok(())
            })?;
        }
    }
    if layers.is_empty() {
        let area = Area { left: 0, top: 0, width, height };
        let rgba = kind.flat(file, channels, area)?;
        layers.push(Layer::pixels("Background", Pixels { area, rgba }));
    }
    Ok(Document { width, height, dpi, layers })
}

/// Pixels per inch, from the image resources.
fn resolution(mut resources: Bytes) -> Option<f32> {
    while resources.take(4).ok()? == b"8BIM" {
        let id = resources.u16().ok()?;
        let name = usize::from(resources.u8().ok()?);
        resources.take(name + (name + 1) % 2).ok()?;
        let size = resources.u32().ok()? as usize;
        let mut data = Bytes(resources.take(size).ok()?);
        resources.take((size % 2).min(resources.0.len())).ok()?;
        if id == 1005 {
            let dpi = data.u32().ok()? as f32 / 65536.0;
            return (dpi > 0.0).then_some(dpi);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or(PsdError::Damaged("it ends early"))?;
        self.0 = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("as many as taken"))
    }

    fn u8(&mut self) -> Result<u8> {
        self.array().map(|[b]| b)
    }

    fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_be_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_be_bytes)
    }

    fn i32(&mut self) -> Result<i32> {
        self.array().map(i32::from_be_bytes)
    }

    fn size(&mut self, wide: bool) -> Result<usize> {
        let size = if wide { u64::from_be_bytes(self.array()?) } else { self.u32()?.into() };
        usize::try_from(size).map_err(|_| PsdError::Damaged("a wrong length"))
    }

    /// What is after its own length.
    fn block(&mut self, wide: bool) -> Result<Bytes<'a>> {
        let size = self.size(wide)?;
        self.take(size).map(Bytes)
    }

    /// Top, left, bottom, right.
    fn area(&mut self) -> Result<Area> {
        const WRONG: PsdError = PsdError::Damaged("a layer has a wrong size");
        let [top, left, bottom, right] = [self.i32()?, self.i32()?, self.i32()?, self.i32()?];
        let side = |from: i32, to: i32| {
            let side = i64::from(to) - i64::from(from);
            u32::try_from(side).ok().filter(|side| *side <= 300_000).ok_or(WRONG)
        };
        Ok(Area { left, top, width: side(left, right)?, height: side(top, bottom)? })
    }

    /// The blocks with a key each that are left, padded to `align` bytes.
    fn each_tag(&mut self, large: bool, align: usize, mut each: impl FnMut(&[u8], Bytes<'a>) -> Result<()>) -> Result<()> {
        const WIDE: [&[u8]; 13] = [
            b"LMsk", b"Lr16", b"Lr32", b"Layr", b"Mt16", b"Mt32", b"Mtrn", b"Alph", b"FMsk", b"lnk2", b"FEid",
            b"FXid", b"PxSD",
        ];
        while self.0.len() >= 12 {
            if !matches!(self.take(4)?, b"8BIM" | b"8B64") {
                // Padding that is not as said, or something unknown: what was
                // read before it stands.
                break;
            }
            let key = self.take(4)?;
            let data = self.block(large && WIDE.contains(&key))?;
            self.take((data.0.len().next_multiple_of(align) - data.0.len()).min(self.0.len()))?;
            each(key, data)?;
        }
        Ok(())
    }
}

/// What all channels of a file are like.
#[derive(Clone, Copy)]
struct Kind {
    large: bool,
    depth: u16,
    gray: bool,
}

/// What stands for a layer before the pixels of all of them.
struct Record {
    layer: Layer,
    area: Area,
    /// (which, how many bytes)
    channels: Vec<(i16, usize)>,
    section: Section,
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    Layer,
    Folder { expanded: bool },
    /// Below the lowest layer of a folder.
    FolderEnd,
}

impl Kind {
    /// The values of a channel with the number of its compression before it.
    fn channel(self, mut data: Bytes, area: Area) -> Result<Vec<u8>> {
        let method = data.u16()?;
        let (width, rows) = (area.width as usize, area.height as usize);
        unpack(method, data.0, Rows { width, rows, depth: self.depth, large: self.large })
    }

    /// The picture of all layers together.
    fn flat(self, mut data: Bytes, channels: u16, area: Area) -> Result<Vec<u8>> {
        let method = data.u16()?;
        let (width, height) = (area.width as usize, area.height as usize);
        let rows = height * usize::from(channels);
        let all = unpack(method, data.0, Rows { width, rows, depth: self.depth, large: self.large })?;
        let colors = if self.gray { [0, 0, 0] } else { [0, 1, 2] };
        if colors[2] >= channels {
            return Err(PsdError::Damaged("a color is missing"));
        }
        let mut rgba = vec![255; area.len() * 4];
        for (to, from) in colors.into_iter().enumerate() {
            let values = all.chunks_exact(area.len().max(1)).nth(from.into()).unwrap_or_default();
            rgba.chunks_exact_mut(4).zip(values).for_each(|(pixel, value)| pixel[to] = *value);
        }
        Ok(rgba)
    }

    fn layers(self, mut data: Bytes) -> Result<Vec<Layer>> {
        if data.0.len() < 2 {
            return Ok(Vec::new());
        }
        // Less than none says that the flat picture is transparent.
        let count = i16::from_be_bytes(data.array()?).unsigned_abs();
        let records = (0..count).map(|_| self.record(&mut data)).collect::<Result<Vec<_>>>()?;
        // The folders that are open, the layers in each.
        let mut open: Vec<Vec<Layer>> = vec![Vec::new()];
        for mut record in records {
            let (rgba, mask) = self.pixels(&record, &mut data)?;
            if let (Some(mask), Some(values)) = (&mut record.layer.mask, mask) {
                mask.values = values;
            } else {
                record.layer.mask = None;
            }
            match record.section {
                Section::FolderEnd => {
                    open.push(Vec::new());
                    continue;
                }
                Section::Folder { expanded } => {
                    // Without its end, a folder has what is under it in it.
                    let layers = open.pop().unwrap_or_default();
                    record.layer.content = Content::Folder { expanded, layers };
                }
                Section::Layer => {
                    record.layer.content = Content::Pixels(Pixels { area: record.area, rgba });
                }
            }
            match open.last_mut() {
                Some(folder) => folder.push(record.layer),
                None => open.push(vec![record.layer]),
            }
        }
        // Folders that never close are none.
        Ok(open.into_iter().flatten().collect())
    }

    /// The colors of a layer and the values of its mask.
    fn pixels(self, record: &Record, data: &mut Bytes) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        let mut rgba = [0, 0, 0, 255].repeat(record.area.len().min(data.0.len().saturating_mul(1100)));
        let mut mask = None;
        for &(id, size) in &record.channels {
            let channel = Bytes(data.take(size)?);
            if id == -2 {
                if let Some(at) = &record.layer.mask {
                    mask = Some(if at.area.is_empty() { Vec::new() } else { self.channel(channel, at.area)? });
                }
                continue;
            }
            let to: &[usize] = match id {
                -1 => &[3],
                0 if self.gray => &[0, 1, 2],
                0 => &[0],
                1 if !self.gray => &[1],
                2 if !self.gray => &[2],
                _ => continue,
            };
            if record.area.is_empty() {
                continue;
            }
            let values = self.channel(channel, record.area)?;
            for (pixel, value) in rgba.chunks_exact_mut(4).zip(values) {
                to.iter().for_each(|to| pixel[*to] = value);
            }
        }
        if rgba.len() != record.area.len() * 4 {
            return Err(PsdError::Damaged("a layer without its pixels"));
        }
        Ok((rgba, mask))
    }

    fn record(self, data: &mut Bytes) -> Result<Record> {
        let area = data.area()?;
        let count = data.u16()?;
        let channel = |data: &mut Bytes| Ok((i16::from_be_bytes(data.array()?), data.size(self.large)?));
        let channels = (0..count).map(|_| channel(data)).collect::<Result<Vec<_>>>()?;
        if data.take(4)? != b"8BIM" {
            return Err(PsdError::Damaged("a layer does not begin as one"));
        }
        let mut blend: [u8; 4] = data.array()?;
        let [opacity, clipping, flags, _] = data.array()?;
        let mut extra = data.block(false)?;
        let mask = mask(extra.block(false)?)?;
        extra.block(false)?;
        let length = usize::from(extra.u8()?);
        let short = extra.take(length)?;
        extra.take((length + 1).next_multiple_of(4) - length - 1)?;
        let mut name = String::from_utf8(short.to_vec())
            .unwrap_or_else(|_| short.iter().map(|b| if b.is_ascii() { char::from(*b) } else { '_' }).collect());

        let mut section = Section::Layer;
        let (mut fill, mut locked) = (255, false);
        extra.each_tag(self.large, 2, |key, mut data| {
            match key {
                b"luni" => {
                    let count = data.u32()? as usize;
                    let units = data.0.chunks_exact(2).take(count).map(|b| u16::from_be_bytes([b[0], b[1]]));
                    name = String::from_utf16_lossy(&units.collect::<Vec<_>>());
                    name.truncate(name.trim_end_matches('\0').len());
                }
                b"lsct" | b"lsdk" => {
                    section = match data.u32()? {
                        1 => Section::Folder { expanded: true },
                        2 => Section::Folder { expanded: false },
                        3 => Section::FolderEnd,
                        _ => Section::Layer,
                    };
                    if data.0.len() >= 8 {
                        data.take(4)?;
                        blend = data.array()?;
                    }
                }
                b"iOpa" => fill = data.u8()?,
                // Pixels and place, or all at once.
                b"lspf" => locked = data.u32()? & 0x8000_0002 != 0,
                _ => {}
            }
            Ok(())
        })?;
        let known = BLEND_KEYS.iter().find(|(_, key)| **key == blend);
        let layer = Layer {
            name,
            visible: flags & 2 == 0,
            opacity: f32::from(opacity) / 255.0 * (f32::from(fill) / 255.0),
            blend_mode: known.map_or(BlendMode::Normal, |(mode, _)| *mode),
            other_blend: (known.is_none() && blend != *PASS_THROUGH)
                .then(|| String::from_utf8_lossy(&blend).trim_end().to_string()),
            clipped: clipping != 0,
            alpha_locked: flags & 1 != 0,
            locked,
            mask,
            content: Content::Pixels(Pixels::default()),
        };
        Ok(Record { layer, area, channels, section })
    }
}

/// A mask without its values yet.
fn mask(mut data: Bytes) -> Result<Option<Mask>> {
    if data.0.is_empty() {
        return Ok(None);
    }
    let area = data.area()?;
    let [outside, flags] = data.array()?;
    Ok(Some(Mask { enabled: flags & 2 == 0, area, values: Vec::new(), outside }))
}
