//! How rows of a channel are packed.

use std::io::Read;

use crate::{PsdError, Result};

/// One row, by PackBits: a count and what is repeated or copied.
pub fn pack_row(row: &[u8], out: &mut Vec<u8>) {
    let run = |at: usize| row[at..].iter().take(128).take_while(|v| **v == row[at]).count();
    let mut at = 0;
    while at < row.len() {
        let same = run(at);
        if same >= 3 {
            out.extend([(257 - same) as u8, row[at]]);
            at += same;
            continue;
        }
        let start = at;
        while at < row.len() && at - start < 128 && run(at) < 3 {
            at += 1;
        }
        out.push((at - start - 1) as u8);
        out.extend(&row[start..at]);
    }
}

fn unpack_row(mut data: &[u8], row: &mut [u8]) -> Result<()> {
    const BAD: PsdError = PsdError::Damaged("a packed row");
    let mut at = 0;
    while at < row.len() {
        let (&count, rest) = data.split_first().ok_or(BAD)?;
        data = rest;
        match count {
            128 => {}
            0..128 => {
                let count = usize::from(count) + 1;
                let (from, rest) = data.split_at_checked(count).ok_or(BAD)?;
                row.get_mut(at..at + count).ok_or(BAD)?.copy_from_slice(from);
                (data, at) = (rest, at + count);
            }
            _ => {
                let count = 257 - usize::from(count);
                let (&value, rest) = data.split_first().ok_or(BAD)?;
                row.get_mut(at..at + count).ok_or(BAD)?.fill(value);
                (data, at) = (rest, at + count);
            }
        }
    }
    Ok(())
}

/// What the rows of `data` are like.
#[derive(Clone, Copy)]
pub struct Rows {
    /// Values in a row.
    pub width: usize,
    pub rows: usize,
    /// Bits of a value: 8 or 16.
    pub depth: u16,
    /// Lengths of packed rows take four bytes, not two.
    pub large: bool,
}

/// The values of a channel, 8 bits each. `data` begins after the number that
/// says how it is packed.
pub fn unpack(method: u16, data: &[u8], rows: Rows) -> Result<Vec<u8>> {
    const SHORT: PsdError = PsdError::Damaged("a channel is too short");
    let stride = rows.width * usize::from(rows.depth / 8);
    let size = stride.checked_mul(rows.rows).ok_or(SHORT)?;
    // Nothing packs tighter than this: a wrong size does not take all memory.
    let most = match method {
        0 => 1,
        1 => 128,
        _ => 1100,
    };
    if size > data.len().saturating_mul(most) {
        return Err(SHORT);
    }
    let mut bytes = vec![0; size];
    match method {
        _ if size == 0 => {}
        0 => bytes.copy_from_slice(&data[..size]),
        1 => {
            let wide = if rows.large { 4 } else { 2 };
            let (lengths, mut packed) = data.split_at_checked(rows.rows * wide).ok_or(SHORT)?;
            for (length, row) in lengths.chunks_exact(wide).zip(bytes.chunks_exact_mut(stride)) {
                let length = length.iter().fold(0, |sum, b| sum << 8 | usize::from(*b));
                let (from, rest) = packed.split_at_checked(length).ok_or(SHORT)?;
                unpack_row(from, row)?;
                packed = rest;
            }
        }
        2 | 3 => {
            let mut from = flate2::read::ZlibDecoder::new(data);
            from.read_exact(&mut bytes).map_err(|_| PsdError::Damaged("a compressed channel"))?;
            if method == 3 {
                bytes.chunks_exact_mut(stride).for_each(|row| undo_differences(row, rows.depth));
            }
        }
        _ => return Err(PsdError::Damaged("an unknown compression")),
    }
    if rows.depth == 16 {
        let value = |b: &[u8]| (u32::from(b[0]) << 8 | u32::from(b[1])) * 255;
        bytes = bytes.chunks_exact(2).map(|b| ((value(b) + 32767) / 65535) as u8).collect();
    }
    Ok(bytes)
}

/// Rows of values that each say how much they differ from the one before.
fn undo_differences(row: &mut [u8], depth: u16) {
    if depth == 16 {
        let mut sum = 0u16;
        for value in row.chunks_exact_mut(2) {
            sum = sum.wrapping_add(u16::from_be_bytes([value[0], value[1]]));
            value.copy_from_slice(&sum.to_be_bytes());
        }
    } else {
        let mut sum = 0u8;
        for value in row {
            sum = sum.wrapping_add(*value);
            *value = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn rows_come_back() {
        let mixed: Vec<u8> = (0..700).map(|n| if n % 7 < 4 { 9 } else { n as u8 }).collect();
        for row in [vec![], vec![1], vec![5; 129], vec![5; 1000], (0..=255).collect(), mixed] {
            let mut packed = Vec::new();
            pack_row(&row, &mut packed);
            let mut out = vec![0; row.len()];
            unpack_row(&packed, &mut out).unwrap();
            assert_eq!(out, row);
        }
    }

    #[test]
    fn compressed_differences_of_16_bits() {
        let row: [u16; 3] = [65535, 0, 32768];
        let mut last = 0u16;
        let stored: Vec<u8> = (row.iter())
            .flat_map(|v| v.wrapping_sub(std::mem::replace(&mut last, *v)).to_be_bytes())
            .collect();
        let mut zip = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        zip.write_all(&stored).unwrap();
        let rows = Rows { width: 3, rows: 1, depth: 16, large: false };
        assert_eq!(unpack(3, &zip.finish().unwrap(), rows).unwrap(), [255, 0, 128]);
    }

    #[test]
    fn a_wrong_size_is_an_error() {
        let rows = Rows { width: 1 << 30, rows: 1 << 20, depth: 8, large: false };
        for method in 0..5 {
            assert!(unpack(method, &[0; 64], rows).is_err());
        }
    }
}
