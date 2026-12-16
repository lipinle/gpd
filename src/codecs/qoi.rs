use std::io::Write;

use crate::codecs::{RgbaImage, checked_rgba_len, max_image_bytes, validate_rgba_buffer};
use crate::format::GpdError;

const QOI_MAGIC: &[u8; 4] = b"qoif";
const QOI_HEADER_SIZE: usize = 14;
const QOI_END_MARKER: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];

const QOI_OP_INDEX: u8 = 0x00;
const QOI_OP_DIFF: u8 = 0x40;
const QOI_OP_LUMA: u8 = 0x80;
const QOI_OP_RUN: u8 = 0xC0;
const QOI_OP_RGB: u8 = 0xFE;
const QOI_OP_RGBA: u8 = 0xFF;

#[inline(always)]
fn qoi_hash(px: [u8; 4]) -> usize {
    (px[0]
        .wrapping_mul(3)
        .wrapping_add(px[1].wrapping_mul(5))
        .wrapping_add(px[2].wrapping_mul(7))
        .wrapping_add(px[3].wrapping_mul(11))
        & 63) as usize
}

fn qoi_err(msg: impl Into<String>) -> GpdError {
    GpdError::CodecError {
        format: "QOI",
        message: msg.into(),
    }
}

/// Decode a QOI byte slice into a normalized RGBA8 [`RgbaImage`].
pub fn decode_qoi(bytes: &[u8]) -> Result<RgbaImage, GpdError> {
    if bytes.len() < QOI_HEADER_SIZE + QOI_END_MARKER.len() {
        return Err(qoi_err("input shorter than minimum QOI header + end marker"));
    }
    if &bytes[0..4] != QOI_MAGIC {
        return Err(qoi_err("invalid QOI magic bytes (expected `qoif`)"));
    }

    let width = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let height = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let channels = bytes[12];
    let colorspace = bytes[13];

    if channels != 3 && channels != 4 {
        return Err(qoi_err(format!(
            "invalid QOI channel count {channels} (expected 3 or 4)"
        )));
    }
    if colorspace != 0 && colorspace != 1 {
        return Err(qoi_err(format!(
            "invalid QOI colorspace {colorspace} (expected 0 or 1)"
        )));
    }

    let rgba_len = checked_rgba_len(width, height, max_image_bytes())?;

    if bytes[bytes.len() - QOI_END_MARKER.len()..] != QOI_END_MARKER {
        return Err(qoi_err("missing or invalid 8-byte QOI end marker"));
    }

    let mut src = &bytes[QOI_HEADER_SIZE..bytes.len() - QOI_END_MARKER.len()];
    let mut rgba = vec![0u8; rgba_len];
    let mut dst: &mut [[u8; 4]] = rgba.as_chunks_mut::<4>().0;

    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0, 0, 255];

    // Fast path: with at least 5 bytes available in `src`, every op fits without inner bounds checks.
    while !dst.is_empty() && src.len() >= 5 {
        let b1 = src[0];
        if b1 >= QOI_OP_RGB {
            if b1 == QOI_OP_RGBA {
                px = [src[1], src[2], src[3], src[4]];
                src = &src[5..];
            } else {
                px[0] = src[1];
                px[1] = src[2];
                px[2] = src[3];
                src = &src[4..];
            }
            index[qoi_hash(px)] = px;
            dst[0] = px;
            dst = &mut dst[1..];
        } else {
            match b1 >> 6 {
                0 => {
                    src = &src[1..];
                    px = index[(b1 & 0x3F) as usize];
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                1 => {
                    src = &src[1..];
                    let dr = ((b1 >> 4) & 0x03).wrapping_sub(2);
                    let dg = ((b1 >> 2) & 0x03).wrapping_sub(2);
                    let db = (b1 & 0x03).wrapping_sub(2);
                    px[0] = px[0].wrapping_add(dr);
                    px[1] = px[1].wrapping_add(dg);
                    px[2] = px[2].wrapping_add(db);
                    index[qoi_hash(px)] = px;
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                2 => {
                    let b2 = src[1];
                    src = &src[2..];
                    let dg = (b1 & 0x3F).wrapping_sub(32);
                    let dr_dg = ((b2 >> 4) & 0x0F).wrapping_sub(8);
                    let db_dg = (b2 & 0x0F).wrapping_sub(8);
                    px[0] = px[0].wrapping_add(dg).wrapping_add(dr_dg);
                    px[1] = px[1].wrapping_add(dg);
                    px[2] = px[2].wrapping_add(dg).wrapping_add(db_dg);
                    index[qoi_hash(px)] = px;
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                _ => {
                    src = &src[1..];
                    let run = ((b1 & 0x3F) as usize) + 1;
                    let Some((head, tail)) = dst.split_at_mut_checked(run) else {
                        return Err(qoi_err("QOI_OP_RUN exceeds image pixel count"));
                    };
                    index[qoi_hash(px)] = px;
                    head.fill(px);
                    dst = tail;
                }
            }
        }
    }

    // Tail path for the final < 5 bytes of the stream.
    while !dst.is_empty() {
        let (&b1, rest) = src
            .split_first()
            .ok_or_else(|| qoi_err("unexpected EOF while decoding QOI pixel stream"))?;
        src = rest;

        if b1 >= QOI_OP_RGB {
            if b1 == QOI_OP_RGBA {
                if src.len() < 4 {
                    return Err(qoi_err("truncated QOI_OP_RGBA chunk"));
                }
                px = [src[0], src[1], src[2], src[3]];
                src = &src[4..];
            } else {
                if src.len() < 3 {
                    return Err(qoi_err("truncated QOI_OP_RGB chunk"));
                }
                px[0] = src[0];
                px[1] = src[1];
                px[2] = src[2];
                src = &src[3..];
            }
            index[qoi_hash(px)] = px;
            dst[0] = px;
            dst = &mut dst[1..];
        } else {
            match b1 >> 6 {
                0 => {
                    px = index[(b1 & 0x3F) as usize];
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                1 => {
                    let dr = ((b1 >> 4) & 0x03).wrapping_sub(2);
                    let dg = ((b1 >> 2) & 0x03).wrapping_sub(2);
                    let db = (b1 & 0x03).wrapping_sub(2);
                    px[0] = px[0].wrapping_add(dr);
                    px[1] = px[1].wrapping_add(dg);
                    px[2] = px[2].wrapping_add(db);
                    index[qoi_hash(px)] = px;
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                2 => {
                    let (&b2, rest2) = src
                        .split_first()
                        .ok_or_else(|| qoi_err("truncated QOI_OP_LUMA chunk"))?;
                    src = rest2;
                    let dg = (b1 & 0x3F).wrapping_sub(32);
                    let dr_dg = ((b2 >> 4) & 0x0F).wrapping_sub(8);
                    let db_dg = (b2 & 0x0F).wrapping_sub(8);
                    px[0] = px[0].wrapping_add(dg).wrapping_add(dr_dg);
                    px[1] = px[1].wrapping_add(dg);
                    px[2] = px[2].wrapping_add(dg).wrapping_add(db_dg);
                    index[qoi_hash(px)] = px;
                    dst[0] = px;
                    dst = &mut dst[1..];
                }
                _ => {
                    let run = ((b1 & 0x3F) as usize) + 1;
                    let Some((head, tail)) = dst.split_at_mut_checked(run) else {
                        return Err(qoi_err("QOI_OP_RUN exceeds image pixel count"));
                    };
                    index[qoi_hash(px)] = px;
                    head.fill(px);
                    dst = tail;
                }
            }
        }
    }

    if !src.is_empty() {
        return Err(qoi_err(format!(
            "trailing garbage before QOI end marker ({} unexpected bytes)",
            src.len()
        )));
    }

    Ok(RgbaImage {
        width,
        height,
        rgba,
    })
}

/// Encode an RGBA8 buffer as a 4-channel sRGB QOI image (`channels = 4`, `colorspace = 0`),
/// streaming through a fixed L2-resident 64 KiB buffer with tight SIMD-friendly run scanning.
pub fn encode_qoi<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    mut writer: W,
) -> Result<(), GpdError> {
    validate_rgba_buffer(width, height, rgba, max_image_bytes())?;

    const CHUNK_FLUSH: usize = 60 * 1024;
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(QOI_MAGIC);
    buf.extend_from_slice(&width.to_be_bytes());
    buf.extend_from_slice(&height.to_be_bytes());
    buf.push(4); // RGBA
    buf.push(0); // sRGB with linear alpha

    let pixels = rgba.as_chunks::<4>().0;
    let mut index = [0u32; 64];
    let mut prev = [0u8, 0, 0, 255];
    let mut prev_u32 = u32::from_ne_bytes(prev);
    let mut i = 0usize;

    while i < pixels.len() {
        let px = pixels[i];
        let px_u32 = u32::from_ne_bytes(px);

        if px_u32 == prev_u32 {
            // Tight run scan (allows LLVM auto-vectorization on flat/UI runs).
            let mut run = 1usize;
            while i + run < pixels.len() && u32::from_ne_bytes(pixels[i + run]) == prev_u32 {
                run += 1;
            }
            i += run;

            let mut full = run / 62;
            let rem = run % 62;
            while full > 0 {
                let space = CHUNK_FLUSH.saturating_sub(buf.len()).max(1);
                let take = full.min(space);
                buf.resize(buf.len() + take, QOI_OP_RUN | 61);
                full -= take;
                if buf.len() >= CHUNK_FLUSH {
                    writer.write_all(&buf)?;
                    buf.clear();
                }
            }
            if rem > 0 {
                buf.push(QOI_OP_RUN | ((rem - 1) as u8));
            }
            if buf.len() >= CHUNK_FLUSH {
                writer.write_all(&buf)?;
                buf.clear();
            }
            continue;
        }

        i += 1;
        let h = qoi_hash(px);
        if index[h] == px_u32 {
            buf.push(QOI_OP_INDEX | (h as u8));
        } else {
            index[h] = px_u32;

            if px[3] == prev[3] {
                let vr = px[0].wrapping_sub(prev[0]) as i8;
                let vg = px[1].wrapping_sub(prev[1]) as i8;
                let vb = px[2].wrapping_sub(prev[2]) as i8;

                let vg_r = vr.wrapping_sub(vg);
                let vg_b = vb.wrapping_sub(vg);

                if (-2..=1).contains(&vr) && (-2..=1).contains(&vg) && (-2..=1).contains(&vb) {
                    buf.push(
                        QOI_OP_DIFF
                            | (((vr + 2) as u8) << 4)
                            | (((vg + 2) as u8) << 2)
                            | ((vb + 2) as u8),
                    );
                } else if (-32..=31).contains(&vg)
                    && (-8..=7).contains(&vg_r)
                    && (-8..=7).contains(&vg_b)
                {
                    buf.push(QOI_OP_LUMA | ((vg + 32) as u8));
                    buf.push((((vg_r + 8) as u8) << 4) | ((vg_b + 8) as u8));
                } else {
                    buf.extend_from_slice(&[QOI_OP_RGB, px[0], px[1], px[2]]);
                }
            } else {
                buf.extend_from_slice(&[QOI_OP_RGBA, px[0], px[1], px[2], px[3]]);
            }
        }

        prev = px;
        prev_u32 = px_u32;

        if buf.len() >= CHUNK_FLUSH {
            writer.write_all(&buf)?;
            buf.clear();
        }
    }

    buf.extend_from_slice(&QOI_END_MARKER);
    writer.write_all(&buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qoi_roundtrip_all_ops_and_max_run_62() {
        let mut pixels: Vec<[u8; 4]> = Vec::new();
        for _ in 0..70 {
            pixels.push([0, 0, 0, 255]); // matches initial prev -> RUN 62 + RUN 8
        }
        pixels.push([1, 254, 1, 255]); // DIFF (dr=+1, dg=-2, db=+1)
        pixels.push([16, 18, 27, 255]); // LUMA (dg=+20, dr=+15 => dr_dg=-5, db=+26 => db_dg=+6)
        pixels.push([200, 10, 150, 255]); // RGB
        pixels.push([0x12, 0x34, 0x56, 0x00]); // RGBA non-zero transparent
        pixels.push([0, 0, 0, 0]); // RGBA pure transparent (hash 0)
        pixels.push([200, 10, 150, 255]); // INDEX hit
        pixels.push([16, 18, 27, 255]); // INDEX hit

        let rgba: Vec<u8> = pixels.iter().flat_map(|p| *p).collect();
        let w = pixels.len() as u32;
        let mut encoded = Vec::new();
        encode_qoi(w, 1, &rgba, &mut encoded).unwrap();

        let decoded = decode_qoi(&encoded).unwrap();
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, 1);
        assert_eq!(decoded.rgba, rgba);
    }

    #[test]
    fn qoi_decode_3_channel_rgb() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"qoif");
        raw.extend_from_slice(&2u32.to_be_bytes());
        raw.extend_from_slice(&1u32.to_be_bytes());
        raw.push(3); // channels = 3 (RGB)
        raw.push(1); // colorspace = 1 (linear)
        raw.extend_from_slice(&[QOI_OP_RGB, 0xFF, 0x11, 0x22]);
        raw.push(QOI_OP_DIFF | (2 << 4) | (3 << 2));
        raw.extend_from_slice(&QOI_END_MARKER);

        let decoded = decode_qoi(&raw).unwrap();
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 1);
        assert_eq!(
            decoded.rgba,
            vec![0xFF, 0x11, 0x22, 255, 0xFF, 0x12, 0x20, 255]
        );
    }

    #[test]
    fn qoi_rejects_bad_magic_truncated_and_oom() {
        let mut bad_magic = vec![0u8; 24];
        bad_magic[0..4].copy_from_slice(b"nope");
        assert!(matches!(
            decode_qoi(&bad_magic),
            Err(GpdError::CodecError { format: "QOI", .. })
        ));

        let mut oom = Vec::new();
        oom.extend_from_slice(b"qoif");
        oom.extend_from_slice(&10_000u32.to_be_bytes());
        oom.extend_from_slice(&10_000u32.to_be_bytes());
        oom.extend_from_slice(&[4, 0]);
        oom.extend_from_slice(&QOI_END_MARKER);
        assert!(matches!(
            decode_qoi(&oom),
            Err(GpdError::ImageTooLarge { .. })
        ));

        let mut trunc = Vec::new();
        trunc.extend_from_slice(b"qoif");
        trunc.extend_from_slice(&4u32.to_be_bytes());
        trunc.extend_from_slice(&1u32.to_be_bytes());
        trunc.extend_from_slice(&[4, 0, QOI_OP_RGB, 1, 2, 3]);
        trunc.extend_from_slice(&QOI_END_MARKER);
        assert!(matches!(
            decode_qoi(&trunc),
            Err(GpdError::CodecError { format: "QOI", .. })
        ));

        let mut run_ovf = Vec::new();
        run_ovf.extend_from_slice(b"qoif");
        run_ovf.extend_from_slice(&2u32.to_be_bytes());
        run_ovf.extend_from_slice(&1u32.to_be_bytes());
        run_ovf.extend_from_slice(&[4, 0, QOI_OP_RUN | 9]);
        run_ovf.extend_from_slice(&QOI_END_MARKER);
        assert!(matches!(
            decode_qoi(&run_ovf),
            Err(GpdError::CodecError { format: "QOI", .. })
        ));

        // Trailing garbage byte before 8-byte end marker must be rejected
        let mut trailing = Vec::new();
        trailing.extend_from_slice(b"qoif");
        trailing.extend_from_slice(&1u32.to_be_bytes());
        trailing.extend_from_slice(&1u32.to_be_bytes());
        trailing.extend_from_slice(&[4, 0, QOI_OP_RGB, 1, 2, 3, 0xFF]);
        trailing.extend_from_slice(&QOI_END_MARKER);
        assert!(matches!(
            decode_qoi(&trailing),
            Err(GpdError::CodecError { format: "QOI", .. })
        ));
    }
}
