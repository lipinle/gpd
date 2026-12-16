use std::io::Write;

use rayon::prelude::*;

use crate::codecs::png::encode_png;
use crate::format::{
    CompressionMode, GpdError, GpdHeader, parse_gpd_header_and_scanlines, parse_scanline,
    parse_scanline_with_mode,
};

fn verify_gpd_with_mode(gpd_bytes: &[u8], strict: bool) -> Result<GpdHeader, GpdError> {
    let (header, scanlines) = parse_gpd_header_and_scanlines(gpd_bytes)?;
    let total_pixels = (header.width as usize) * (header.height as usize);

    if total_pixels < 16_384 || header.height < 4 {
        for (row_idx, line) in scanlines.iter().enumerate() {
            parse_scanline_with_mode(row_idx + 5, line, header.width, strict, None)?;
        }
    } else {
        scanlines
            .par_iter()
            .enumerate()
            .try_for_each(|(row_idx, line)| {
                parse_scanline_with_mode(row_idx + 5, line, header.width, strict, None)
            })?;
    }

    Ok(header)
}

/// Verify the structural and syntactic validity of a GPD byte stream in permissive mode
/// (accepting manual merge-conflict edits such as lowercase hex or unmerged RLE runs)
/// without allocating the full RGBA pixel buffer.
pub fn verify_gpd(gpd_bytes: &[u8]) -> Result<GpdHeader, GpdError> {
    verify_gpd_with_mode(gpd_bytes, false)
}

/// Verify the structural, syntactic, and strict canonical validity of a GPD byte stream
/// (rejecting lowercase hex, `1*`, `#00000000`, `#RRGGBBFF`, and unmerged identical runs).
pub fn verify_gpd_strict(gpd_bytes: &[u8]) -> Result<GpdHeader, GpdError> {
    verify_gpd_with_mode(gpd_bytes, true)
}

/// Decode a GPD byte slice into `(width, height, rgba8)` in parallel.
pub fn decode_gpd_to_rgba8(gpd_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), GpdError> {
    let (header, scanlines) = parse_gpd_header_and_scanlines(gpd_bytes)?;
    let rgba_len = header.rgba_byte_len()?;
    let mut rgba = vec![0u8; rgba_len];

    let row_bytes = (header.width as usize) * 4;
    let total_pixels = (header.width as usize) * (header.height as usize);

    if total_pixels < 16_384 || header.height < 4 {
        for (row_idx, (out_row, line)) in rgba
            .chunks_exact_mut(row_bytes)
            .zip(scanlines.iter())
            .enumerate()
        {
            parse_scanline(row_idx + 5, line, header.width, Some(out_row))?;
        }
    } else {
        rgba.par_chunks_exact_mut(row_bytes)
            .zip(scanlines.par_iter())
            .enumerate()
            .try_for_each(|(row_idx, (out_row, line))| {
                parse_scanline(row_idx + 5, line, header.width, Some(out_row))
            })?;
    }

    Ok((header.width, header.height, rgba))
}

/// Encode an RGBA8 buffer (`width * height * 4` bytes) as a deterministic PNG
/// without non-deterministic metadata chunks (such as `tIME`).
pub fn encode_rgba8_to_png<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    compression: CompressionMode,
    writer: W,
) -> Result<(), GpdError> {
    encode_png(width, height, rgba, compression, writer)
}

/// Decode GPD bytes and write a deterministic RGBA8 PNG to `writer`.
pub fn decode_gpd_to_png<W: Write>(
    gpd_bytes: &[u8],
    compression: CompressionMode,
    writer: W,
) -> Result<(), GpdError> {
    let (width, height, rgba) = decode_gpd_to_rgba8(gpd_bytes)?;
    encode_rgba8_to_png(width, height, &rgba, compression, writer)
}
