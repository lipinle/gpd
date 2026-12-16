use std::io::Write;

use rayon::prelude::*;

use crate::codecs::{checked_rgba_len, max_image_bytes, validate_rgba_buffer};
use crate::format::{GpdError, GpdHeader};

pub const GPD2_MAGIC: &[u8; 4] = b"GPD2";
pub const GPD2_VERSION: u8 = 2;
pub const GPD2_DEFAULT_TILE_SIZE: u8 = 64;
pub const GPD2_HEADER_SIZE: usize = 16;

const TAG_SOLID: u8 = 0x00;
const TAG_OPAQUE_RGB: u8 = 0x01;
const TAG_FULL_RGBA: u8 = 0x02;
const TAG_RLE_OPAQUE_RGB: u8 = 0x03;
const TAG_RLE_FULL_RGBA: u8 = 0x04;

fn gpd2_err(msg: impl Into<String>) -> GpdError {
    GpdError::InvalidGpd2 {
        message: msg.into(),
    }
}

#[derive(Debug, Clone, Copy)]
struct ParsedGpd2Header {
    width: u32,
    height: u32,
    tile_size: u8,
    rgba_len: usize,
    tiles_x: usize,
    tiles_y: usize,
}

fn parse_gpd2_header(bytes: &[u8]) -> Result<ParsedGpd2Header, GpdError> {
    if bytes.len() < GPD2_HEADER_SIZE {
        return Err(gpd2_err("input shorter than 16-byte GPD2 header"));
    }
    if &bytes[0..4] != GPD2_MAGIC {
        return Err(gpd2_err("invalid GPD2 magic (expected `GPD2`)"));
    }
    let version = bytes[4];
    if version != GPD2_VERSION {
        return Err(gpd2_err(format!(
            "unsupported GPD2 version {version} (expected {GPD2_VERSION})"
        )));
    }
    let tile_size = bytes[5];
    if tile_size == 0 {
        return Err(gpd2_err("GPD2 tile_size must be in 1..=255 (got 0)"));
    }
    let flags = bytes[6];
    if flags != 0 {
        return Err(gpd2_err(format!("non-zero GPD2 flags {flags:#04x}")));
    }
    let reserved = bytes[7];
    if reserved != 0 {
        return Err(gpd2_err(format!(
            "non-zero GPD2 reserved byte {reserved:#04x}"
        )));
    }

    let width = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let height = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let rgba_len = checked_rgba_len(width, height, max_image_bytes())?;

    let ts = tile_size as u32;
    let tiles_x = width.div_ceil(ts) as usize;
    let tiles_y = height.div_ceil(ts) as usize;
    let total_tiles = tiles_x
        .checked_mul(tiles_y)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;

    let remaining_bytes = bytes.len() - GPD2_HEADER_SIZE;
    let min_bytes = total_tiles
        .checked_mul(4)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;
    if remaining_bytes < min_bytes {
        return Err(gpd2_err(format!(
            "truncated GPD2 payload: {total_tiles} tiles require at least {min_bytes} bytes, found {remaining_bytes}"
        )));
    }

    Ok(ParsedGpd2Header {
        width,
        height,
        tile_size,
        rgba_len,
        tiles_x,
        tiles_y,
    })
}

/// PackBits RLE encoder with an early-abort upper bound (`dst.len() < max_len`).
/// - Control `0..=127`: copy `c + 1` literal bytes (`1..=128`)
/// - Control `128..=255`: repeat next byte `257 - c` times (`2..=129`)
///
/// Only encodes runs of `>= 3` identical consecutive bytes to preserve literal sequences
/// that Git `diff-delta` can match cleanly. Returns `false` immediately once the output
/// cannot fit strictly below `max_len`, saving work on incompressible high-entropy tiles.
fn packbits_encode_bounded(src: &[u8], dst: &mut Vec<u8>, max_len: usize) -> bool {
    dst.clear();
    let len = src.len();
    let mut i = 0usize;

    while i < len {
        // Check for a run of >= 3 identical bytes
        if i + 2 < len && src[i] == src[i + 1] && src[i] == src[i + 2] {
            let val = src[i];
            let mut run = 3usize;
            while run < 129 && i + run < len && src[i + run] == val {
                run += 1;
            }
            if dst.len() + 2 >= max_len {
                return false;
            }
            dst.push((257 - run) as u8);
            dst.push(val);
            i += run;
        } else {
            // Accumulate literal run up to 128 bytes using single-load prev-byte scan,
            // stopping before any 3+ byte repeat.
            let start = i;
            let end = (start + 128).min(len);
            let mut prev = src[start];
            let mut cur = start + 1;
            let mut lit = end - start;

            while cur < end {
                let b = src[cur];
                if b == prev && cur + 1 < len && src[cur + 1] == b {
                    lit = cur - 1 - start;
                    break;
                }
                prev = b;
                cur += 1;
            }
            if lit == 128
                && start + 129 < len
                && src[start + 127] == src[start + 128]
                && src[start + 127] == src[start + 129]
            {
                lit = 127;
            }

            if dst.len() + 1 + lit >= max_len {
                return false;
            }
            dst.push((lit - 1) as u8);
            dst.extend_from_slice(&src[start..start + lit]);
            i += lit;
        }

        // Exact lower bound for remaining bytes: each <=129-byte run requires at least 2 bytes.
        let min_rem = (len - i).div_ceil(129) * 2;
        if dst.len() + min_rem >= max_len {
            return false;
        }
    }

    dst.len() < max_len
}

#[cfg(test)]
fn packbits_encode(src: &[u8], dst: &mut Vec<u8>) {
    let ok = packbits_encode_bounded(src, dst, usize::MAX);
    debug_assert!(ok);
}

/// Validate a PackBits stream against exact `expected_len` without allocating output bytes.
fn packbits_verify(src: &[u8], expected_len: usize) -> Result<(), GpdError> {
    let mut pos = 0usize;
    let mut out_len = 0usize;

    while pos < src.len() {
        let ctrl = src[pos];
        pos += 1;

        if ctrl <= 127 {
            let count = (ctrl as usize) + 1;
            let next_pos = pos
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits literal length overflow"))?;
            if next_pos > src.len() {
                return Err(gpd2_err("truncated PackBits literal payload"));
            }
            let next_out = out_len
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits output length overflow"))?;
            if next_out > expected_len {
                return Err(gpd2_err("PackBits literal exceeds expected tile byte count"));
            }
            pos = next_pos;
            out_len = next_out;
        } else {
            let count = 257 - (ctrl as usize);
            if pos >= src.len() {
                return Err(gpd2_err("truncated PackBits repeat byte"));
            }
            let next_out = out_len
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits output length overflow"))?;
            if next_out > expected_len {
                return Err(gpd2_err("PackBits repeat exceeds expected tile byte count"));
            }
            pos += 1;
            out_len = next_out;
        }
    }

    if out_len != expected_len {
        return Err(gpd2_err(format!(
            "PackBits decoded byte count mismatch: expected {expected_len}, got {out_len}"
        )));
    }
    Ok(())
}

/// Decode a PackBits stream directly into `dst` (which must have exact length `plane_count * n`).
fn packbits_decode_into(src: &[u8], dst: &mut [u8]) -> Result<(), GpdError> {
    let expected_len = dst.len();
    let mut pos = 0usize;
    let mut out_pos = 0usize;

    while pos < src.len() {
        let ctrl = src[pos];
        pos += 1;

        if ctrl <= 127 {
            let count = (ctrl as usize) + 1;
            let next_pos = pos
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits literal length overflow"))?;
            if next_pos > src.len() {
                return Err(gpd2_err("truncated PackBits literal payload"));
            }
            let next_out = out_pos
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits output length overflow"))?;
            if next_out > expected_len {
                return Err(gpd2_err("PackBits literal exceeds expected tile byte count"));
            }
            dst[out_pos..next_out].copy_from_slice(&src[pos..next_pos]);
            pos = next_pos;
            out_pos = next_out;
        } else {
            let count = 257 - (ctrl as usize);
            let &val = src
                .get(pos)
                .ok_or_else(|| gpd2_err("truncated PackBits repeat byte"))?;
            pos += 1;
            let next_out = out_pos
                .checked_add(count)
                .ok_or_else(|| gpd2_err("PackBits output length overflow"))?;
            if next_out > expected_len {
                return Err(gpd2_err("PackBits repeat exceeds expected tile byte count"));
            }
            dst[out_pos..next_out].fill(val);
            out_pos = next_out;
        }
    }

    if out_pos != expected_len {
        return Err(gpd2_err(format!(
            "PackBits decoded byte count mismatch: expected {expected_len}, got {out_pos}"
        )));
    }
    Ok(())
}

/// Pass 1: O(num_tiles) index scan validating header, tile tags, payload lengths, and strict EOF.
/// Also reports whether any RLE tiles (`0x03`/`0x04`) are present.
fn index_gpd2_strips(bytes: &[u8]) -> Result<(ParsedGpd2Header, Vec<&[u8]>, bool), GpdError> {
    let hdr = parse_gpd2_header(bytes)?;
    let ts = hdr.tile_size as u32;
    let mut strips = Vec::with_capacity(hdr.tiles_y);
    let mut pos = GPD2_HEADER_SIZE;
    let mut has_rle = false;

    for ty in 0..hdr.tiles_y {
        let strip_start = pos;
        let th = (hdr.height - (ty as u32) * ts).min(ts) as usize;

        for tx in 0..hdr.tiles_x {
            let tw = (hdr.width - (tx as u32) * ts).min(ts) as usize;
            let n = tw * th;

            let &tag = bytes.get(pos).ok_or_else(|| {
                gpd2_err(format!("unexpected EOF reading tag for tile ({tx}, {ty})"))
            })?;
            pos += 1;

            let payload_len = match tag {
                TAG_SOLID => 4usize,
                TAG_OPAQUE_RGB => 3 * n,
                TAG_FULL_RGBA => 4 * n,
                TAG_RLE_OPAQUE_RGB | TAG_RLE_FULL_RGBA => {
                    has_rle = true;
                    if pos + 4 > bytes.len() {
                        return Err(gpd2_err(format!(
                            "truncated RLE payload_len for tile ({tx}, {ty})"
                        )));
                    }
                    let len = u32::from_le_bytes([
                        bytes[pos],
                        bytes[pos + 1],
                        bytes[pos + 2],
                        bytes[pos + 3],
                    ]) as usize;
                    pos += 4;
                    len
                }
                other => {
                    return Err(gpd2_err(format!(
                        "invalid GPD2 tile tag {other:#04x} at tile ({tx}, {ty})"
                    )));
                }
            };

            let next_pos = pos
                .checked_add(payload_len)
                .ok_or_else(|| gpd2_err(format!("tile ({tx}, {ty}) offset overflow")))?;
            if next_pos > bytes.len() {
                return Err(gpd2_err(format!(
                    "truncated GPD2 tile ({tx}, {ty}): need {payload_len} payload bytes"
                )));
            }
            pos = next_pos;
        }

        strips.push(&bytes[strip_start..pos]);
    }

    if pos != bytes.len() {
        return Err(gpd2_err(format!(
            "trailing bytes after final GPD2 tile: {} unexpected bytes",
            bytes.len() - pos
        )));
    }

    Ok((hdr, strips, has_rle))
}

fn verify_strip_rle(
    strip_bytes: &[u8],
    width: u32,
    th: usize,
    tiles_x: usize,
    ts: u32,
) -> Result<(), GpdError> {
    let mut pos = 0usize;
    for tx in 0..tiles_x {
        let tw = (width - (tx as u32) * ts).min(ts) as usize;
        let n = tw * th;
        let tag = strip_bytes[pos];
        pos += 1;
        match tag {
            TAG_SOLID => pos += 4,
            TAG_OPAQUE_RGB => pos += 3 * n,
            TAG_FULL_RGBA => pos += 4 * n,
            TAG_RLE_OPAQUE_RGB | TAG_RLE_FULL_RGBA => {
                let len = u32::from_le_bytes([
                    strip_bytes[pos],
                    strip_bytes[pos + 1],
                    strip_bytes[pos + 2],
                    strip_bytes[pos + 3],
                ]) as usize;
                pos += 4;
                let expected = if tag == TAG_RLE_OPAQUE_RGB {
                    3 * n
                } else {
                    4 * n
                };
                packbits_verify(&strip_bytes[pos..pos + len], expected)?;
                pos += len;
            }
            _ => unreachable!("Pass 1 validated all GPD2 tile tags"),
        }
    }
    Ok(())
}

#[inline(always)]
fn normalize_px(px: [u8; 4], zero_transparent: bool) -> [u8; 4] {
    if zero_transparent && px[3] == 0 {
        [0, 0, 0, 0]
    } else {
        px
    }
}

fn encode_tile_strip(
    rgba: &[u8],
    width: u32,
    height: u32,
    ty: usize,
    tiles_x: usize,
    ts: u32,
    zero_transparent: bool,
) -> Vec<u8> {
    let w = width as usize;
    let y0 = ty * (ts as usize);
    let th = (height - (ty as u32) * ts).min(ts) as usize;

    let mut out = Vec::with_capacity(tiles_x * 64);
    let max_tile_bytes = (ts as usize) * (ts as usize) * 4;
    let mut raw_scratch = Vec::with_capacity(max_tile_bytes);
    let mut rle_scratch = Vec::with_capacity(max_tile_bytes + max_tile_bytes / 64 + 16);

    for tx in 0..tiles_x {
        let x0 = tx * (ts as usize);
        let tw = (width - (tx as u32) * ts).min(ts) as usize;
        let n = tw * th;

        let first_off = (y0 * w + x0) * 4;
        let first_px = normalize_px(
            [
                rgba[first_off],
                rgba[first_off + 1],
                rgba[first_off + 2],
                rgba[first_off + 3],
            ],
            zero_transparent,
        );

        let mut is_solid = true;
        let mut is_opaque = first_px[3] == 255;

        'scan: for ly in 0..th {
            let row_off = ((y0 + ly) * w + x0) * 4;
            let row_pixels = rgba[row_off..row_off + tw * 4].as_chunks::<4>().0;
            for &raw_px in row_pixels {
                let px = normalize_px(raw_px, zero_transparent);
                if px != first_px {
                    is_solid = false;
                }
                if px[3] != 255 {
                    is_opaque = false;
                }
                if !is_solid && !is_opaque {
                    break 'scan;
                }
            }
        }

        if is_solid {
            out.push(TAG_SOLID);
            out.extend_from_slice(&first_px);
            continue;
        }

        // Single-Anchor 2D Sub-Filter into reusable `raw_scratch`:
        // - (0, 0): P[0][0]
        // - (y > 0, 0): P[y][0] - P[y - 1][0]
        // - (y, x > 0): P[y][x] - P[y][x - 1]
        if is_opaque {
            raw_scratch.resize(3 * n, 0);
            let (r_plane, gb) = raw_scratch.split_at_mut(n);
            let (g_plane, b_plane) = gb.split_at_mut(n);

            let (mut col0_r, mut col0_g, mut col0_b) = (0u8, 0u8, 0u8);
            for ly in 0..th {
                let row_off = ((y0 + ly) * w + x0) * 4;
                let row_pixels = rgba[row_off..row_off + tw * 4].as_chunks::<4>().0;
                let r_row = &mut r_plane[ly * tw..(ly + 1) * tw];
                let g_row = &mut g_plane[ly * tw..(ly + 1) * tw];
                let b_row = &mut b_plane[ly * tw..(ly + 1) * tw];

                let p0 = row_pixels[0];
                r_row[0] = p0[0].wrapping_sub(col0_r);
                g_row[0] = p0[1].wrapping_sub(col0_g);
                b_row[0] = p0[2].wrapping_sub(col0_b);
                col0_r = p0[0];
                col0_g = p0[1];
                col0_b = p0[2];

                let (mut pr, mut pg, mut pb) = (p0[0], p0[1], p0[2]);
                for x in 1..tw {
                    let px = row_pixels[x];
                    r_row[x] = px[0].wrapping_sub(pr);
                    g_row[x] = px[1].wrapping_sub(pg);
                    b_row[x] = px[2].wrapping_sub(pb);
                    pr = px[0];
                    pg = px[1];
                    pb = px[2];
                }
            }
        } else {
            raw_scratch.resize(4 * n, 0);
            let (r_plane, rest) = raw_scratch.split_at_mut(n);
            let (g_plane, rest) = rest.split_at_mut(n);
            let (b_plane, a_plane) = rest.split_at_mut(n);

            let (mut col0_r, mut col0_g, mut col0_b, mut col0_a) = (0u8, 0u8, 0u8, 0u8);
            for ly in 0..th {
                let row_off = ((y0 + ly) * w + x0) * 4;
                let row_pixels = rgba[row_off..row_off + tw * 4].as_chunks::<4>().0;
                let r_row = &mut r_plane[ly * tw..(ly + 1) * tw];
                let g_row = &mut g_plane[ly * tw..(ly + 1) * tw];
                let b_row = &mut b_plane[ly * tw..(ly + 1) * tw];
                let a_row = &mut a_plane[ly * tw..(ly + 1) * tw];

                let p0 = normalize_px(row_pixels[0], zero_transparent);
                r_row[0] = p0[0].wrapping_sub(col0_r);
                g_row[0] = p0[1].wrapping_sub(col0_g);
                b_row[0] = p0[2].wrapping_sub(col0_b);
                a_row[0] = p0[3].wrapping_sub(col0_a);
                col0_r = p0[0];
                col0_g = p0[1];
                col0_b = p0[2];
                col0_a = p0[3];

                let (mut pr, mut pg, mut pb, mut pa) = (p0[0], p0[1], p0[2], p0[3]);
                for x in 1..tw {
                    let px = normalize_px(row_pixels[x], zero_transparent);
                    r_row[x] = px[0].wrapping_sub(pr);
                    g_row[x] = px[1].wrapping_sub(pg);
                    b_row[x] = px[2].wrapping_sub(pb);
                    a_row[x] = px[3].wrapping_sub(pa);
                    pr = px[0];
                    pg = px[1];
                    pb = px[2];
                    pa = px[3];
                }
            }
        }

        // Adaptive PackBits selection with early-abort: emit RLE only when it saves > 12.5%
        // including the 4-byte payload_len (`rle.len() + 4 < raw_len - raw_len / 8`).
        let raw_len = raw_scratch.len();
        let rle_limit = raw_len.saturating_sub(raw_len / 8).saturating_sub(4);
        if rle_limit > 0 && packbits_encode_bounded(&raw_scratch, &mut rle_scratch, rle_limit) {
            out.push(if is_opaque {
                TAG_RLE_OPAQUE_RGB
            } else {
                TAG_RLE_FULL_RGBA
            });
            out.extend_from_slice(&(rle_scratch.len() as u32).to_le_bytes());
            out.extend_from_slice(&rle_scratch);
        } else {
            out.push(if is_opaque {
                TAG_OPAQUE_RGB
            } else {
                TAG_FULL_RGBA
            });
            out.extend_from_slice(&raw_scratch);
        }
    }

    out
}

fn reconstruct_opaque_rgb_tile(
    planes: &[u8],
    dst_strip: &mut [u8],
    w: usize,
    x0: usize,
    tw: usize,
    th: usize,
) {
    let n = tw * th;
    let r_plane = &planes[0..n];
    let g_plane = &planes[n..2 * n];
    let b_plane = &planes[2 * n..3 * n];

    let (mut col0_r, mut col0_g, mut col0_b) = (0u8, 0u8, 0u8);
    for ly in 0..th {
        let off = (ly * w + x0) * 4;
        let dst_row = dst_strip[off..off + tw * 4].as_chunks_mut::<4>().0;
        let r_row = &r_plane[ly * tw..(ly + 1) * tw];
        let g_row = &g_plane[ly * tw..(ly + 1) * tw];
        let b_row = &b_plane[ly * tw..(ly + 1) * tw];

        col0_r = col0_r.wrapping_add(r_row[0]);
        col0_g = col0_g.wrapping_add(g_row[0]);
        col0_b = col0_b.wrapping_add(b_row[0]);
        dst_row[0] = [col0_r, col0_g, col0_b, 255];

        let (mut r, mut g, mut b) = (col0_r, col0_g, col0_b);
        for x in 1..tw {
            r = r.wrapping_add(r_row[x]);
            g = g.wrapping_add(g_row[x]);
            b = b.wrapping_add(b_row[x]);
            dst_row[x] = [r, g, b, 255];
        }
    }
}

fn reconstruct_full_rgba_tile(
    planes: &[u8],
    dst_strip: &mut [u8],
    w: usize,
    x0: usize,
    tw: usize,
    th: usize,
) {
    let n = tw * th;
    let r_plane = &planes[0..n];
    let g_plane = &planes[n..2 * n];
    let b_plane = &planes[2 * n..3 * n];
    let a_plane = &planes[3 * n..4 * n];

    let (mut col0_r, mut col0_g, mut col0_b, mut col0_a) = (0u8, 0u8, 0u8, 0u8);
    for ly in 0..th {
        let off = (ly * w + x0) * 4;
        let dst_row = dst_strip[off..off + tw * 4].as_chunks_mut::<4>().0;
        let r_row = &r_plane[ly * tw..(ly + 1) * tw];
        let g_row = &g_plane[ly * tw..(ly + 1) * tw];
        let b_row = &b_plane[ly * tw..(ly + 1) * tw];
        let a_row = &a_plane[ly * tw..(ly + 1) * tw];

        col0_r = col0_r.wrapping_add(r_row[0]);
        col0_g = col0_g.wrapping_add(g_row[0]);
        col0_b = col0_b.wrapping_add(b_row[0]);
        col0_a = col0_a.wrapping_add(a_row[0]);
        dst_row[0] = [col0_r, col0_g, col0_b, col0_a];

        let (mut r, mut g, mut b, mut a) = (col0_r, col0_g, col0_b, col0_a);
        for x in 1..tw {
            r = r.wrapping_add(r_row[x]);
            g = g.wrapping_add(g_row[x]);
            b = b.wrapping_add(b_row[x]);
            a = a.wrapping_add(a_row[x]);
            dst_row[x] = [r, g, b, a];
        }
    }
}

fn decode_tile_strip(
    strip_bytes: &[u8],
    dst_strip: &mut [u8],
    width: u32,
    th: usize,
    tiles_x: usize,
    ts: u32,
) -> Result<(), GpdError> {
    let w = width as usize;
    let mut pos = 0usize;
    let mut rle_scratch = Vec::new();

    for tx in 0..tiles_x {
        let x0 = tx * (ts as usize);
        let tw = (width - (tx as u32) * ts).min(ts) as usize;
        let n = tw * th;

        let tag = strip_bytes[pos];
        pos += 1;

        match tag {
            TAG_SOLID => {
                let px = [
                    strip_bytes[pos],
                    strip_bytes[pos + 1],
                    strip_bytes[pos + 2],
                    strip_bytes[pos + 3],
                ];
                pos += 4;
                for ly in 0..th {
                    let off = (ly * w + x0) * 4;
                    dst_strip[off..off + tw * 4].as_chunks_mut::<4>().0.fill(px);
                }
            }
            TAG_OPAQUE_RGB => {
                let planes = &strip_bytes[pos..pos + 3 * n];
                pos += 3 * n;
                reconstruct_opaque_rgb_tile(planes, dst_strip, w, x0, tw, th);
            }
            TAG_FULL_RGBA => {
                let planes = &strip_bytes[pos..pos + 4 * n];
                pos += 4 * n;
                reconstruct_full_rgba_tile(planes, dst_strip, w, x0, tw, th);
            }
            TAG_RLE_OPAQUE_RGB => {
                let len = u32::from_le_bytes([
                    strip_bytes[pos],
                    strip_bytes[pos + 1],
                    strip_bytes[pos + 2],
                    strip_bytes[pos + 3],
                ]) as usize;
                pos += 4;
                rle_scratch.resize(3 * n, 0);
                packbits_decode_into(&strip_bytes[pos..pos + len], &mut rle_scratch)?;
                pos += len;
                reconstruct_opaque_rgb_tile(&rle_scratch, dst_strip, w, x0, tw, th);
            }
            TAG_RLE_FULL_RGBA => {
                let len = u32::from_le_bytes([
                    strip_bytes[pos],
                    strip_bytes[pos + 1],
                    strip_bytes[pos + 2],
                    strip_bytes[pos + 3],
                ]) as usize;
                pos += 4;
                rle_scratch.resize(4 * n, 0);
                packbits_decode_into(&strip_bytes[pos..pos + len], &mut rle_scratch)?;
                pos += len;
                reconstruct_full_rgba_tile(&rle_scratch, dst_strip, w, x0, tw, th);
            }
            _ => unreachable!("Pass 1 validated all GPD2 tile tags"),
        }
    }

    Ok(())
}

fn validate_encode_inputs(width: u32, height: u32, rgba: &[u8]) -> Result<(), GpdError> {
    validate_rgba_buffer(width, height, rgba, max_image_bytes())?;
    Ok(())
}

fn build_gpd2_header(width: u32, height: u32, tile_size: u8) -> [u8; GPD2_HEADER_SIZE] {
    let mut header = [0u8; GPD2_HEADER_SIZE];
    header[0..4].copy_from_slice(GPD2_MAGIC);
    header[4] = GPD2_VERSION;
    header[5] = tile_size;
    header[6] = 0; // flags
    header[7] = 0; // reserved
    header[8..12].copy_from_slice(&width.to_le_bytes());
    header[12..16].copy_from_slice(&height.to_le_bytes());
    header
}

/// Encode an RGBA8 buffer into GPD2 binary tiled format (64x64 tiles, single-anchor 2D planar
/// sub-filter, and adaptive PackBits RLE) and stream strips directly to `writer`.
pub fn encode_rgba_to_gpd2_writer<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
    mut writer: W,
) -> Result<(), GpdError> {
    validate_encode_inputs(width, height, rgba)?;

    let ts = GPD2_DEFAULT_TILE_SIZE as u32;
    let tiles_x = width.div_ceil(ts) as usize;
    let tiles_y = height.div_ceil(ts) as usize;

    let header = build_gpd2_header(width, height, GPD2_DEFAULT_TILE_SIZE);
    writer.write_all(&header)?;

    let total_pixels = (width as usize) * (height as usize);
    if total_pixels < 16_384 || tiles_y < 2 {
        for ty in 0..tiles_y {
            let strip = encode_tile_strip(rgba, width, height, ty, tiles_x, ts, zero_transparent);
            writer.write_all(&strip)?;
        }
        return Ok(());
    }

    let strips: Vec<Vec<u8>> = (0..tiles_y)
        .into_par_iter()
        .map(|ty| encode_tile_strip(rgba, width, height, ty, tiles_x, ts, zero_transparent))
        .collect();

    for strip in strips {
        writer.write_all(&strip)?;
    }

    Ok(())
}

/// Encode an RGBA8 buffer directly into an in-memory GPD2 byte vector with a single final allocation.
pub fn encode_rgba_to_gpd2(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
) -> Result<Vec<u8>, GpdError> {
    validate_encode_inputs(width, height, rgba)?;

    let ts = GPD2_DEFAULT_TILE_SIZE as u32;
    let tiles_x = width.div_ceil(ts) as usize;
    let tiles_y = height.div_ceil(ts) as usize;
    let header = build_gpd2_header(width, height, GPD2_DEFAULT_TILE_SIZE);

    let total_pixels = (width as usize) * (height as usize);
    let strips: Vec<Vec<u8>> = if total_pixels < 16_384 || tiles_y < 2 {
        (0..tiles_y)
            .map(|ty| encode_tile_strip(rgba, width, height, ty, tiles_x, ts, zero_transparent))
            .collect()
    } else {
        (0..tiles_y)
            .into_par_iter()
            .map(|ty| encode_tile_strip(rgba, width, height, ty, tiles_x, ts, zero_transparent))
            .collect()
    };

    let total_len = GPD2_HEADER_SIZE + strips.iter().map(Vec::len).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header);
    for strip in strips {
        out.extend_from_slice(&strip);
    }
    Ok(out)
}

/// Verify a GPD2 binary stream: O(num_tiles) index/header/EOF scan plus parallel PackBits
/// validation for any `0x03`/`0x04` RLE tiles (without allocating the full pixel buffer).
pub fn verify_gpd2(bytes: &[u8]) -> Result<GpdHeader, GpdError> {
    let (hdr, strips, has_rle) = index_gpd2_strips(bytes)?;

    if has_rle {
        let ts = hdr.tile_size as u32;
        if strips.len() < 2 {
            for (ty, strip_bytes) in strips.iter().enumerate() {
                let th = (hdr.height - (ty as u32) * ts).min(ts) as usize;
                verify_strip_rle(strip_bytes, hdr.width, th, hdr.tiles_x, ts)?;
            }
        } else {
            strips
                .par_iter()
                .enumerate()
                .try_for_each(|(ty, strip_bytes)| {
                    let th = (hdr.height - (ty as u32) * ts).min(ts) as usize;
                    verify_strip_rle(strip_bytes, hdr.width, th, hdr.tiles_x, ts)
                })?;
        }
    }

    Ok(GpdHeader {
        width: hdr.width,
        height: hdr.height,
    })
}

/// Decode a GPD2 binary stream into `(width, height, rgba8)` in parallel across tile strips.
pub fn decode_gpd2_to_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), GpdError> {
    let (hdr, strips, _) = index_gpd2_strips(bytes)?;
    let mut rgba = vec![0u8; hdr.rgba_len];

    let ts = hdr.tile_size as u32;
    let strip_stride_bytes = (ts as usize) * (hdr.width as usize) * 4;
    let total_pixels = (hdr.width as usize) * (hdr.height as usize);

    if total_pixels < 16_384 || hdr.tiles_y < 2 {
        for (ty, (dst_strip, strip_bytes)) in rgba
            .chunks_mut(strip_stride_bytes)
            .zip(strips.iter())
            .enumerate()
        {
            let th = (hdr.height - (ty as u32) * ts).min(ts) as usize;
            decode_tile_strip(strip_bytes, dst_strip, hdr.width, th, hdr.tiles_x, ts)?;
        }
    } else {
        rgba.par_chunks_mut(strip_stride_bytes)
            .zip(strips.par_iter())
            .enumerate()
            .try_for_each(|(ty, (dst_strip, strip_bytes))| {
                let th = (hdr.height - (ty as u32) * ts).min(ts) as usize;
                decode_tile_strip(strip_bytes, dst_strip, hdr.width, th, hdr.tiles_x, ts)
            })?;
    }

    Ok((hdr.width, hdr.height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpd2_tile_tags_all_five_modes() {
        // 320 x 64 -> 5 tiles horizontally:
        // tile 0: Solid (0x00)
        // tile 1: High-entropy Opaque RGB -> Raw (0x01)
        // tile 2: High-entropy Full RGBA -> Raw (0x02)
        // tile 3: Smooth Opaque RGB gradient -> RLE (0x03)
        // tile 4: Smooth Semi-transparent RGBA gradient + #12345600 -> RLE (0x04)
        let w = 320u32;
        let h = 64u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut state: u64 = 0x1357_9BDF_2468_ACE0;

        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                match x / 64 {
                    0 => rgba[off..off + 4].copy_from_slice(&[0, 0, 0, 0]),
                    1 => {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        rgba[off..off + 4].copy_from_slice(&[
                            (state & 0xFF) as u8,
                            ((state >> 8) & 0xFF) as u8,
                            ((state >> 16) & 0xFF) as u8,
                            255,
                        ]);
                    }
                    2 => {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        rgba[off..off + 4].copy_from_slice(&[
                            (state & 0xFF) as u8,
                            ((state >> 8) & 0xFF) as u8,
                            ((state >> 16) & 0xFF) as u8,
                            ((state >> 24) & 0xFF) as u8,
                        ]);
                    }
                    3 => {
                        let lx = x - 192;
                        rgba[off..off + 4].copy_from_slice(&[
                            ((lx * 2 + y) & 0xFF) as u8,
                            ((lx + y * 2) & 0xFF) as u8,
                            180,
                            255,
                        ]);
                    }
                    _ => {
                        let lx = x - 256;
                        if lx == 5 && y == 5 {
                            rgba[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]);
                        } else {
                            rgba[off..off + 4].copy_from_slice(&[
                                (lx & 0xFF) as u8,
                                (y & 0xFF) as u8,
                                90,
                                ((lx + y) & 0xFF) as u8,
                            ]);
                        }
                    }
                }
            }
        }

        let gpd2 = encode_rgba_to_gpd2(w, h, &rgba, false).unwrap();
        let hdr = verify_gpd2(&gpd2).unwrap();
        assert_eq!(hdr, GpdHeader { width: w, height: h });

        // Inspect all 5 tile tags in order
        let mut pos = GPD2_HEADER_SIZE;
        assert_eq!(gpd2[pos], TAG_SOLID);
        pos += 5;
        assert_eq!(gpd2[pos], TAG_OPAQUE_RGB);
        pos += 1 + 3 * 4096;
        assert_eq!(gpd2[pos], TAG_FULL_RGBA);
        pos += 1 + 4 * 4096;
        assert_eq!(gpd2[pos], TAG_RLE_OPAQUE_RGB);
        let len3 = u32::from_le_bytes(gpd2[pos + 1..pos + 5].try_into().unwrap()) as usize;
        pos += 5 + len3;
        assert_eq!(gpd2[pos], TAG_RLE_FULL_RGBA);

        let (dw, dh, decoded) = decode_gpd2_to_rgba8(&gpd2).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgba);
    }

    #[test]
    fn single_anchor_2d_sub_filter_brightness_shift_changes_only_anchor() {
        // Build a 64x64 opaque gradient where adding +4 never clamps (> 0 and <= 251)
        let w = 64u32;
        let h = 64u32;
        let mut a = vec![0u8; (w * h * 4) as usize];
        let mut b = vec![0u8; (w * h * 4) as usize];
        let mut state: u64 = 0x55AA_33CC_7711_99EE;

        for y in 0..h as usize {
            for x in 0..w as usize {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // High-entropy values in [10..240] so raw TAG_OPAQUE_RGB (0x01) is selected
                let r = 10 + ((state & 0xFF) as u8 % 230);
                let g = 10 + (((state >> 8) & 0xFF) as u8 % 230);
                let bl = 10 + (((state >> 16) & 0xFF) as u8 % 230);
                let off = (y * w as usize + x) * 4;
                a[off..off + 4].copy_from_slice(&[r, g, bl, 255]);
                b[off..off + 4].copy_from_slice(&[r + 4, g + 4, bl + 4, 255]);
            }
        }

        let enc_a = encode_rgba_to_gpd2(w, h, &a, false).unwrap();
        let enc_b = encode_rgba_to_gpd2(w, h, &b, false).unwrap();
        assert_eq!(enc_a[GPD2_HEADER_SIZE], TAG_OPAQUE_RGB);
        assert_eq!(enc_b[GPD2_HEADER_SIZE], TAG_OPAQUE_RGB);
        assert_eq!(enc_a.len(), enc_b.len());

        // Exactly 3 bytes should differ: the (0,0) anchor of R, G, and B planes!
        let diff_offsets: Vec<usize> = enc_a
            .iter()
            .zip(enc_b.iter())
            .enumerate()
            .filter_map(|(idx, (x, y))| if x != y { Some(idx) } else { None })
            .collect();
        let base = GPD2_HEADER_SIZE + 1;
        assert_eq!(diff_offsets, vec![base, base + 4096, base + 2 * 4096]);

        assert_eq!(decode_gpd2_to_rgba8(&enc_a).unwrap().2, a);
        assert_eq!(decode_gpd2_to_rgba8(&enc_b).unwrap().2, b);
    }

    #[test]
    fn packbits_edge_cases_long_runs_literals_and_corruption() {
        // 1. Run > 129 bytes (300 identical bytes) + literal > 128 bytes (260 distinct bytes) + 2-byte repeat
        let mut src = Vec::new();
        src.resize(300, 0x7A); // splits into 129 + 129 + 42
        for i in 0..260usize {
            src.push(((i * 37 + 13) & 0xFF) as u8);
        }
        src.extend_from_slice(&[0xAA, 0xAA, 0xBB, 0xCC, 0xCC, 0xCC]); // 2-repeat stays literal, 3-repeat compresses

        let mut encoded = Vec::new();
        packbits_encode(&src, &mut encoded);
        packbits_verify(&encoded, src.len()).unwrap();

        let mut decoded = vec![0u8; src.len()];
        packbits_decode_into(&encoded, &mut decoded).unwrap();
        assert_eq!(decoded, src);

        // 2. Truncated literal payload
        assert!(matches!(
            packbits_verify(&[5, 1, 2], 6),
            Err(GpdError::InvalidGpd2 { .. })
        ));
        // 3. Truncated repeat byte
        assert!(matches!(
            packbits_verify(&[254], 3),
            Err(GpdError::InvalidGpd2 { .. })
        ));
        // 4. Output overflow (repeat produces 5 bytes when 4 expected)
        assert!(matches!(
            packbits_verify(&[252, 0xFF], 4),
            Err(GpdError::InvalidGpd2 { .. })
        ));
        assert!(matches!(
            packbits_decode_into(&[252, 0xFF], &mut [0u8; 4]),
            Err(GpdError::InvalidGpd2 { .. })
        ));
        // 5. Output underflow (produces 3 bytes when 4 expected)
        assert!(matches!(
            packbits_verify(&[254, 0xFF], 4),
            Err(GpdError::InvalidGpd2 { .. })
        ));
        assert!(matches!(
            packbits_decode_into(&[254, 0xFF], &mut [0u8; 4]),
            Err(GpdError::InvalidGpd2 { .. })
        ));

        // 6. Corrupt RLE tile inside full GPD2 stream must fail verify_gpd2 AND decode_gpd2_to_rgba8
        let mut bad_gpd2 = build_gpd2_header(2, 2, 64).to_vec();
        bad_gpd2.push(TAG_RLE_OPAQUE_RGB);
        bad_gpd2.extend_from_slice(&2u32.to_le_bytes()); // payload_len = 2
        bad_gpd2.extend_from_slice(&[254, 0x00]); // decodes only 3 bytes, expected 3 * 4 = 12 bytes
        assert!(matches!(verify_gpd2(&bad_gpd2), Err(GpdError::InvalidGpd2 { .. })));
        assert!(matches!(
            decode_gpd2_to_rgba8(&bad_gpd2),
            Err(GpdError::InvalidGpd2 { .. })
        ));
    }

    #[test]
    fn gpd2_non_multiple_of_64_dimensions_and_zero_transparent() {
        for (w, h) in [(1u32, 1u32), (63, 65), (129, 70)] {
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let off = (y * w as usize + x) * 4;
                    if (x + y) % 5 == 0 {
                        rgba[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]);
                    } else {
                        rgba[off..off + 4].copy_from_slice(&[
                            ((x * 7) & 0xFF) as u8,
                            ((y * 11) & 0xFF) as u8,
                            ((x ^ y) & 0xFF) as u8,
                            if (x + y) % 3 == 0 { 128 } else { 255 },
                        ]);
                    }
                }
            }

            let enc = encode_rgba_to_gpd2(w, h, &rgba, false).unwrap();
            let (dw, dh, dec) = decode_gpd2_to_rgba8(&enc).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec, rgba);

            let enc_zt = encode_rgba_to_gpd2(w, h, &rgba, true).unwrap();
            let (_, _, dec_zt) = decode_gpd2_to_rgba8(&enc_zt).unwrap();
            let expected_zt: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|px| if px[3] == 0 { [0, 0, 0, 0] } else { *px })
                .collect();
            assert_eq!(dec_zt, expected_zt);
        }
    }

    #[test]
    fn gpd2_rejects_malformed_headers_oom_invalid_tag_and_trailing_bytes() {
        assert!(matches!(verify_gpd2(b"GPD2"), Err(GpdError::InvalidGpd2 { .. })));

        let mut zero_ts = build_gpd2_header(1, 1, 0).to_vec();
        zero_ts.extend_from_slice(&[TAG_SOLID, 0, 0, 0, 0]);
        assert!(matches!(verify_gpd2(&zero_ts), Err(GpdError::InvalidGpd2 { .. })));

        let mut bad_flags = build_gpd2_header(1, 1, 64).to_vec();
        bad_flags[6] = 1;
        bad_flags.extend_from_slice(&[TAG_SOLID, 0, 0, 0, 0]);
        assert!(matches!(verify_gpd2(&bad_flags), Err(GpdError::InvalidGpd2 { .. })));

        let oom_hdr = build_gpd2_header(9000, 9000, 64);
        assert!(matches!(verify_gpd2(&oom_hdr), Err(GpdError::ImageTooLarge { .. })));

        let truncated_tiles = build_gpd2_header(1000, 1000, 1);
        assert!(matches!(
            verify_gpd2(&truncated_tiles),
            Err(GpdError::InvalidGpd2 { .. })
        ));

        let mut bad_tag = build_gpd2_header(1, 1, 64).to_vec();
        bad_tag.extend_from_slice(&[0x05, 0, 0, 0, 0]);
        assert!(matches!(verify_gpd2(&bad_tag), Err(GpdError::InvalidGpd2 { .. })));

        let mut trailing = encode_rgba_to_gpd2(1, 1, &[1, 2, 3, 255], false).unwrap();
        trailing.push(0x00);
        assert!(matches!(verify_gpd2(&trailing), Err(GpdError::InvalidGpd2 { .. })));
    }
}
