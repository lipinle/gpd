use std::io::{Read, Write};

use rayon::prelude::*;

use crate::codecs::png::{decode_png, decode_png_with_limit};
use crate::codecs::{max_image_bytes, validate_rgba_buffer};
use crate::format::{GpdError, HEX_UPPER};

/// Decode any PNG image (RGB, RGBA, Grayscale, GrayscaleAlpha, Indexed+tRNS, 1/2/4/8/16-bit)
/// into a normalized tightly-packed RGBA8 buffer (`width * height * 4` bytes).
pub fn decode_png_to_rgba8<R: Read>(reader: R) -> Result<(u32, u32, Vec<u8>), GpdError> {
    let img = decode_png(reader)?;
    Ok((img.width, img.height, img.rgba))
}

/// Decode any PNG image into RGBA8 enforcing an explicit `max_bytes` RGBA8 memory budget.
pub fn decode_png_to_rgba8_with_limit<R: Read>(
    reader: R,
    max_bytes: usize,
) -> Result<(u32, u32, Vec<u8>), GpdError> {
    let img = decode_png_with_limit(reader, max_bytes)?;
    Ok((img.width, img.height, img.rgba))
}

#[inline(always)]
fn load_pixel(chunk: &[u8; 4], zero_transparent: bool) -> u32 {
    let px = u32::from_be_bytes(*chunk);
    if zero_transparent && (px & 0xFF) == 0 {
        0
    } else {
        px
    }
}

#[inline(always)]
fn write_pixel_token(out: &mut Vec<u8>, px: u32) {
    if px == 0 {
        out.push(b'_');
    } else if (px & 0xFF) == 0xFF {
        let bytes = [
            b'#',
            HEX_UPPER[((px >> 28) & 0xF) as usize],
            HEX_UPPER[((px >> 24) & 0xF) as usize],
            HEX_UPPER[((px >> 20) & 0xF) as usize],
            HEX_UPPER[((px >> 16) & 0xF) as usize],
            HEX_UPPER[((px >> 12) & 0xF) as usize],
            HEX_UPPER[((px >> 8) & 0xF) as usize],
        ];
        out.extend_from_slice(&bytes);
    } else {
        let bytes = [
            b'#',
            HEX_UPPER[((px >> 28) & 0xF) as usize],
            HEX_UPPER[((px >> 24) & 0xF) as usize],
            HEX_UPPER[((px >> 20) & 0xF) as usize],
            HEX_UPPER[((px >> 16) & 0xF) as usize],
            HEX_UPPER[((px >> 12) & 0xF) as usize],
            HEX_UPPER[((px >> 8) & 0xF) as usize],
            HEX_UPPER[((px >> 4) & 0xF) as usize],
            HEX_UPPER[(px & 0xF) as usize],
        ];
        out.extend_from_slice(&bytes);
    }
}

#[inline]
fn write_run(
    out: &mut Vec<u8>,
    itoa_buf: &mut itoa::Buffer,
    first: &mut bool,
    run_len: u32,
    px: u32,
) {
    if !*first {
        out.push(b' ');
    }
    *first = false;
    if run_len > 1 {
        out.extend_from_slice(itoa_buf.format(run_len).as_bytes());
        out.push(b'*');
    }
    write_pixel_token(out, px);
}

/// Encode a single RGBA8 scanline (`width * 4` bytes) into `out` without trailing `\n`.
#[inline]
pub fn encode_scanline_into(row: &[u8], zero_transparent: bool, out: &mut Vec<u8>) {
    let mut chunks = row.as_chunks::<4>().0.iter();
    let Some(first_chunk) = chunks.next() else {
        return;
    };

    let mut itoa_buf = itoa::Buffer::new();
    let mut run_px = load_pixel(first_chunk, zero_transparent);
    let mut run_len: u32 = 1;
    let mut first_group = true;

    for chunk in chunks {
        let px = load_pixel(chunk, zero_transparent);
        if px == run_px {
            run_len += 1;
        } else {
            write_run(out, &mut itoa_buf, &mut first_group, run_len, run_px);
            run_px = px;
            run_len = 1;
        }
    }

    write_run(out, &mut itoa_buf, &mut first_group, run_len, run_px);
}

fn build_gpd_header(width: u32, height: u32) -> Vec<u8> {
    let mut header_buf = Vec::with_capacity(64);
    let mut itoa_buf = itoa::Buffer::new();
    header_buf.extend_from_slice(b"GPD 1.0\nSIZE ");
    header_buf.extend_from_slice(itoa_buf.format(width).as_bytes());
    header_buf.push(b' ');
    header_buf.extend_from_slice(itoa_buf.format(height).as_bytes());
    header_buf.extend_from_slice(b"\nCOLOR RGBA8\n---\n");
    header_buf
}

fn validate_rgba_dims(width: u32, height: u32, rgba: &[u8]) -> Result<(), GpdError> {
    validate_rgba_buffer(width, height, rgba, max_image_bytes())?;
    Ok(())
}

fn encode_rgba_parallel_batches(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
) -> Vec<Vec<u8>> {
    let row_bytes = (width as usize) * 4;
    let num_threads = rayon::current_num_threads().max(1);
    let batch_rows = ((height as usize) / (num_threads * 4)).clamp(1, 32);
    let batch_bytes = row_bytes * batch_rows;

    rgba.par_chunks(batch_bytes)
        .map(|batch| {
            let rows_in_batch = batch.len() / row_bytes;
            let mut buf = Vec::with_capacity(rows_in_batch * ((width as usize).min(512) * 2 + 16));
            for row in batch.chunks_exact(row_bytes) {
                encode_scanline_into(row, zero_transparent, &mut buf);
                buf.push(b'\n');
            }
            buf
        })
        .collect()
}

/// Encode an RGBA8 buffer (`width * height * 4` bytes) into GPD format and write to `writer`.
pub fn encode_rgba_to_gpd_writer<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
    mut writer: W,
) -> Result<(), GpdError> {
    validate_rgba_dims(width, height, rgba)?;

    let header = build_gpd_header(width, height);
    writer.write_all(&header)?;

    let row_bytes = (width as usize) * 4;
    let total_pixels = (width as usize) * (height as usize);

    if total_pixels < 16_384 || height < 4 {
        let mut row_buf = Vec::with_capacity((width as usize).min(4096) * 4);
        for row in rgba.chunks_exact(row_bytes) {
            row_buf.clear();
            encode_scanline_into(row, zero_transparent, &mut row_buf);
            row_buf.push(b'\n');
            writer.write_all(&row_buf)?;
        }
        return Ok(());
    }

    for batch in encode_rgba_parallel_batches(width, height, rgba, zero_transparent) {
        writer.write_all(&batch)?;
    }

    Ok(())
}

/// Encode an RGBA8 buffer directly into an in-memory GPD byte vector with a single
/// final buffer allocation.
pub fn encode_rgba_to_gpd(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
) -> Result<Vec<u8>, GpdError> {
    validate_rgba_dims(width, height, rgba)?;

    let total_pixels = (width as usize) * (height as usize);
    if total_pixels < 16_384 || height < 4 {
        let mut out = Vec::with_capacity(64 + total_pixels * 4);
        encode_rgba_to_gpd_writer(width, height, rgba, zero_transparent, &mut out)?;
        return Ok(out);
    }

    let header = build_gpd_header(width, height);
    let batches = encode_rgba_parallel_batches(width, height, rgba, zero_transparent);
    let total_len = header.len() + batches.iter().map(Vec::len).sum::<usize>();

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header);
    for batch in batches {
        out.extend_from_slice(&batch);
    }
    Ok(out)
}

/// Encode PNG bytes from `reader` into GPD format and write to `writer`.
pub fn encode_png_to_gpd<R: Read, W: Write>(
    reader: R,
    writer: W,
    zero_transparent: bool,
) -> Result<(), GpdError> {
    let (width, height, rgba) = decode_png_to_rgba8(reader)?;
    encode_rgba_to_gpd_writer(width, height, &rgba, zero_transparent, writer)
}
