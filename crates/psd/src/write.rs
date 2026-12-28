use laminis_color::BlendMode;

use crate::pack::pack_row;
use crate::{Area, BLEND_KEYS, Content, Document, Layer, PASS_THROUGH, Pixels, PsdError, Result};

/// The longest side a PSD can have.
const LONGEST: u32 = 30_000;

/// Writes a document. `flat` is all layers together, straight sRGB RGBA of
/// the document's size: programs that know no layers show it.
pub fn write(document: &Document, flat: &[u8]) -> Result<Vec<u8>> {
    let whole = Area { left: 0, top: 0, width: document.width, height: document.height };
    if document.width.max(document.height) > LONGEST {
        return Err(PsdError::TooLarge("a side is longer than 30000 pixels"));
    }
    assert_eq!(flat.len(), whole.len() * 4, "the flat picture has the document's size");

    let mut out = Vec::new();
    out.extend(b"8BPS");
    out.extend(1u16.to_be_bytes());
    out.extend([0; 6]);
    out.extend(4u16.to_be_bytes());
    out.extend(document.height.to_be_bytes());
    out.extend(document.width.to_be_bytes());
    // 8 bits of RGB, with no table of colors.
    out.extend(8u16.to_be_bytes());
    out.extend(3u16.to_be_bytes());
    out.extend(0u32.to_be_bytes());

    block(&mut out, 1, |out| {
        out.extend(b"8BIM");
        out.extend(1005u16.to_be_bytes());
        out.extend([0; 2]);
        out.extend(16u32.to_be_bytes());
        let dpi = ((document.dpi * 65536.0) as u32).to_be_bytes();
        for _ in 0..2 {
            out.extend(dpi);
            // Per inch, and sizes shown in inches.
            out.extend([0, 1, 0, 1]);
        }
        Ok(())
    })?;

    let mut records = Vec::new();
    list(&document.layers, &mut records);
    block(&mut out, 1, |out| {
        if !records.is_empty() {
            block(out, 2, |out| layers(&records, out))?;
            // No mask over all of it.
            out.extend(0u32.to_be_bytes());
        }
        Ok(())
    })?;

    out.extend(1u16.to_be_bytes());
    let channels = [0, 1, 2, 3].map(|c| pack(flat.iter().skip(c).step_by(4).copied(), whole.width));
    channels.iter().for_each(|(lengths, _)| out.extend(lengths));
    channels.iter().for_each(|(_, rows)| out.extend(rows));
    Ok(out)
}

/// Writes something after its length, padded to `align` bytes.
fn block(out: &mut Vec<u8>, align: usize, write: impl FnOnce(&mut Vec<u8>) -> Result<()>) -> Result<()> {
    let start = out.len();
    out.extend([0; 4]);
    write(out)?;
    let size = (out.len() - start - 4).next_multiple_of(align);
    out.resize(start + 4 + size, 0);
    let size = u32::try_from(size).map_err(|_| PsdError::TooLarge("more than 4 GB of layers"))?;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
    Ok(())
}

enum Record<'a> {
    Layer(&'a Layer, Pixels),
    Folder(&'a Layer, bool),
    FolderEnd,
}

/// The layers in the order of the file: a folder after what is in it.
fn list<'a>(layers: &'a [Layer], out: &mut Vec<Record<'a>>) {
    for layer in layers {
        match &layer.content {
            Content::Pixels(pixels) => out.push(Record::Layer(layer, pixels.trimmed())),
            Content::Folder { expanded, layers } => {
                out.push(Record::FolderEnd);
                list(layers, out);
                out.push(Record::Folder(layer, *expanded));
            }
        }
    }
}

/// A channel by rows: how long each is packed, and all of them.
fn pack(values: impl Iterator<Item = u8>, width: u32) -> (Vec<u8>, Vec<u8>) {
    let values: Vec<u8> = values.collect();
    let (mut lengths, mut rows) = (Vec::new(), Vec::new());
    for row in values.chunks_exact(width.max(1) as usize) {
        let before = rows.len();
        pack_row(row, &mut rows);
        // At most 30000 values, and a byte more for each 128 of them.
        lengths.extend(((rows.len() - before) as u16).to_be_bytes());
    }
    (lengths, rows)
}

fn channel(values: impl Iterator<Item = u8>, width: u32) -> Vec<u8> {
    let (lengths, rows) = pack(values, width);
    [&1u16.to_be_bytes()[..], &lengths, &rows].concat()
}

fn layers(records: &[Record], out: &mut Vec<u8>) -> Result<()> {
    let count = i16::try_from(records.len()).map_err(|_| PsdError::TooLarge("more than 32767 layers"))?;
    // Less than none: the flat picture has transparency.
    out.extend((-count).to_be_bytes());
    let mut data = Vec::new();
    for record in records {
        let nothing = Pixels::default();
        let (layer, pixels) = match record {
            Record::Layer(layer, pixels) => (Some(*layer), pixels),
            Record::Folder(layer, _) => (Some(*layer), &nothing),
            Record::FolderEnd => (None, &nothing),
        };
        let mask = layer.and_then(|l| l.mask.as_ref());
        let mut channels: Vec<(i16, Vec<u8>)> = [(-1, 3), (0, 0), (1, 1), (2, 2)]
            .map(|(id, at)| (id, channel(pixels.rgba.iter().skip(at).step_by(4).copied(), pixels.area.width)))
            .into();
        if let Some(mask) = mask {
            channels.push((-2, channel(mask.values.iter().copied(), mask.area.width)));
        }

        area(pixels.area, out);
        out.extend((channels.len() as u16).to_be_bytes());
        for (id, bytes) in channels {
            let size = u32::try_from(bytes.len()).map_err(|_| PsdError::TooLarge("more than 4 GB of layers"))?;
            out.extend(id.to_be_bytes());
            out.extend(size.to_be_bytes());
            data.extend(bytes);
        }
        let mode = layer.map_or(BlendMode::Normal, |l| l.blend_mode);
        let key = BLEND_KEYS.iter().find(|(m, _)| *m == mode).expect("every mode has a key").1;
        out.extend(b"8BIM");
        out.extend(key);
        out.push(layer.map_or(255, |l| (l.opacity.clamp(0.0, 1.0) * 255.0).round() as u8));
        out.push(layer.is_some_and(|l| l.clipped).into());
        let flag = |on: bool, bit: u8| if on { bit } else { 0 };
        let is_layer = matches!(record, Record::Layer(..));
        // The two highest say that the pixels of a folder mean nothing.
        out.push(
            flag(layer.is_some_and(|l| l.alpha_locked), 1)
                | flag(layer.is_some_and(|l| !l.visible), 2)
                | flag(!is_layer, 8 | 16),
        );
        out.push(0);

        block(out, 2, |out| {
            block(out, 1, |out| {
                if let Some(mask) = mask {
                    area(mask.area, out);
                    out.extend([mask.outside, flag(!mask.enabled, 2), 0, 0]);
                }
                Ok(())
            })?;
            // Nothing is hidden by how bright it is.
            out.extend(0u32.to_be_bytes());
            let name = layer.map_or("</Layer group>", |l| &l.name);
            short_name(name, out);
            tag(b"luni", out, |out| {
                let units: Vec<u16> = name.encode_utf16().collect();
                out.extend((units.len() as u32).to_be_bytes());
                units.iter().for_each(|unit| out.extend(unit.to_be_bytes()));
            })?;
            let section = match record {
                Record::Layer(..) => None,
                Record::Folder(_, true) => Some(1u32),
                Record::Folder(_, false) => Some(2),
                Record::FolderEnd => Some(3),
            };
            if let Some(section) = section {
                tag(b"lsct", out, |out| {
                    out.extend(section.to_be_bytes());
                    if section != 3 {
                        out.extend(b"8BIM");
                        out.extend(if mode == BlendMode::Normal { PASS_THROUGH } else { key });
                    }
                })?;
            }
            if layer.is_some_and(|l| l.locked) {
                // Transparency, pixels and place.
                tag(b"lspf", out, |out| out.extend(7u32.to_be_bytes()))?;
            }
            Ok(())
        })?;
    }
    out.extend(data);
    Ok(())
}

fn tag(key: &[u8; 4], out: &mut Vec<u8>, write: impl FnOnce(&mut Vec<u8>)) -> Result<()> {
    out.extend(b"8BIM");
    out.extend(key);
    block(out, 4, |out| {
        write(out);
        Ok(())
    })
}

fn area(area: Area, out: &mut Vec<u8>) {
    let (bottom, right) = (area.top + area.height as i32, area.left + area.width as i32);
    [area.top, area.left, bottom, right].iter().for_each(|side| out.extend(side.to_be_bytes()));
}

/// The name for programs that do not know Unicode, padded to 4 bytes.
fn short_name(name: &str, out: &mut Vec<u8>) {
    let short: Vec<u8> = name.chars().take(255).map(|c| if c.is_ascii() { c as u8 } else { b'_' }).collect();
    out.push(short.len() as u8);
    out.extend(&short);
    out.resize(out.len() + (short.len() + 1).next_multiple_of(4) - short.len() - 1, 0);
}
