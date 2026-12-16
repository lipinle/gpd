use std::io::{Read, Write};

use rayon::prelude::*;

use crate::codecs::{
    CompressionLevel, RgbaImage, checked_rgba_len, max_image_bytes, validate_rgba_buffer,
};
use crate::format::GpdError;

/// Decode any PNG image (RGB, RGBA, Grayscale, GrayscaleAlpha, Indexed+tRNS, 1/2/4/8/16-bit)
/// into a normalized tightly-packed [`RgbaImage`].
pub fn decode_png<R: Read>(reader: R) -> Result<RgbaImage, GpdError> {
    decode_png_with_limit(reader, max_image_bytes())
}

/// Decode a PNG image enforcing an explicit RGBA8 memory budget (`max_bytes`).
///
/// Gives `png::Limits` headroom (`2 * max_bytes + 4 MiB`) to accommodate internal decoder
/// buffers and 16-bit source rows prior to `STRIP_16`, while strictly enforcing `max_bytes`
/// on the final RGBA8 pixel dimensions immediately after `read_info()`.
pub fn decode_png_with_limit<R: Read>(reader: R, max_bytes: usize) -> Result<RgbaImage, GpdError> {
    let limits = png::Limits {
        bytes: max_bytes
            .saturating_mul(2)
            .saturating_add(4 * 1024 * 1024),
    };
    let mut decoder = png::Decoder::new_with_limits(reader, limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut png_reader = decoder.read_info()?;
    let info = png_reader.info();
    let width = info.width;
    let height = info.height;

    let rgba_len = checked_rgba_len(width, height, max_bytes)?;
    let pixel_count = (width as usize) * (height as usize);

    let mut raw = vec![0u8; png_reader.output_buffer_size()];
    let out_info = png_reader.next_frame(&mut raw)?;
    raw.truncate(out_info.buffer_size());

    let rgba = match out_info.color_type {
        png::ColorType::Rgba => {
            if raw.len() != rgba_len {
                return Err(GpdError::BufferLengthMismatch {
                    expected: rgba_len,
                    actual: raw.len(),
                });
            }
            raw
        }
        png::ColorType::Rgb => rgb_to_rgba(&raw, pixel_count, rgba_len)?,
        png::ColorType::Grayscale => gray_to_rgba(&raw, pixel_count, rgba_len)?,
        png::ColorType::GrayscaleAlpha => gray_alpha_to_rgba(&raw, pixel_count, rgba_len)?,
        png::ColorType::Indexed => {
            return Err(GpdError::UnsupportedPngColorType(out_info.color_type));
        }
    };

    Ok(RgbaImage {
        width,
        height,
        rgba,
    })
}

/// Encode an RGBA8 buffer (`width * height * 4` bytes) as a deterministic PNG
/// without non-deterministic metadata chunks (such as `tIME`).
pub fn encode_png<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    compression: CompressionLevel,
    writer: W,
) -> Result<(), GpdError> {
    validate_rgba_buffer(width, height, rgba, max_image_bytes())?;

    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);

    match compression {
        CompressionLevel::Fast => {
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::FilterType::Sub);
        }
        CompressionLevel::Default => {
            encoder.set_compression(png::Compression::Default);
            encoder.set_filter(png::FilterType::Sub);
        }
        CompressionLevel::Best => {
            encoder.set_compression(png::Compression::Best);
            encoder.set_filter(png::FilterType::Paeth);
        }
    }

    let mut png_writer = encoder.write_header()?;
    png_writer.write_image_data(rgba)?;
    png_writer.finish()?;

    Ok(())
}

fn rgb_to_rgba(rgb: &[u8], pixel_count: usize, rgba_len: usize) -> Result<Vec<u8>, GpdError> {
    let expected = pixel_count * 3;
    if rgb.len() != expected {
        return Err(GpdError::BufferLengthMismatch {
            expected,
            actual: rgb.len(),
        });
    }
    let mut rgba = vec![0u8; rgba_len];
    if pixel_count >= 16_384 {
        rgba.par_chunks_exact_mut(4096 * 4)
            .zip(rgb.par_chunks_exact(4096 * 3))
            .for_each(|(dst, src)| copy_rgb_slice(dst, src));
        let done_px = (pixel_count / 4096) * 4096;
        if done_px < pixel_count {
            copy_rgb_slice(&mut rgba[done_px * 4..], &rgb[done_px * 3..]);
        }
    } else {
        copy_rgb_slice(&mut rgba, rgb);
    }
    Ok(rgba)
}

#[inline]
fn copy_rgb_slice(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<3>().0.iter())
    {
        *d = [s[0], s[1], s[2], 255];
    }
}

fn gray_to_rgba(gray: &[u8], pixel_count: usize, rgba_len: usize) -> Result<Vec<u8>, GpdError> {
    if gray.len() != pixel_count {
        return Err(GpdError::BufferLengthMismatch {
            expected: pixel_count,
            actual: gray.len(),
        });
    }
    let mut rgba = vec![0u8; rgba_len];
    if pixel_count >= 16_384 {
        rgba.par_chunks_exact_mut(4096 * 4)
            .zip(gray.par_chunks_exact(4096))
            .for_each(|(dst, src)| copy_gray_slice(dst, src));
        let done_px = (pixel_count / 4096) * 4096;
        if done_px < pixel_count {
            copy_gray_slice(&mut rgba[done_px * 4..], &gray[done_px..]);
        }
    } else {
        copy_gray_slice(&mut rgba, gray);
    }
    Ok(rgba)
}

#[inline]
fn copy_gray_slice(dst: &mut [u8], src: &[u8]) {
    for (d, &g) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
        *d = [g, g, g, 255];
    }
}

fn gray_alpha_to_rgba(ga: &[u8], pixel_count: usize, rgba_len: usize) -> Result<Vec<u8>, GpdError> {
    let expected = pixel_count * 2;
    if ga.len() != expected {
        return Err(GpdError::BufferLengthMismatch {
            expected,
            actual: ga.len(),
        });
    }
    let mut rgba = vec![0u8; rgba_len];
    if pixel_count >= 16_384 {
        rgba.par_chunks_exact_mut(4096 * 4)
            .zip(ga.par_chunks_exact(4096 * 2))
            .for_each(|(dst, src)| copy_ga_slice(dst, src));
        let done_px = (pixel_count / 4096) * 4096;
        if done_px < pixel_count {
            copy_ga_slice(&mut rgba[done_px * 4..], &ga[done_px * 2..]);
        }
    } else {
        copy_ga_slice(&mut rgba, ga);
    }
    Ok(rgba)
}

#[inline]
fn copy_ga_slice(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<2>().0.iter())
    {
        *d = [s[0], s[0], s[0], s[1]];
    }
}
