use std::io::Write;

use crate::codecs::{RgbaImage, checked_rgba_len, max_image_bytes, validate_rgba_buffer};
use crate::format::GpdError;

const BMP_FILE_HEADER_SIZE: usize = 14;
const BMP_V4_DIB_SIZE: usize = 108;
const BMP_V4_TOTAL_HEADER: usize = BMP_FILE_HEADER_SIZE + BMP_V4_DIB_SIZE;

const BI_RGB: u32 = 0;
const BI_BITFIELDS: u32 = 3;

fn bmp_err(msg: impl Into<String>) -> GpdError {
    GpdError::CodecError {
        format: "BMP",
        message: msg.into(),
    }
}

#[derive(Clone, Copy)]
struct BitMask {
    mask: u32,
    shift: u32,
    max_val: u32,
    is_8bit: bool,
    default_if_zero: u8,
}

impl BitMask {
    fn new(mask: u32, default_if_zero: u8) -> Result<Self, GpdError> {
        if mask == 0 {
            return Ok(Self {
                mask: 0,
                shift: 0,
                max_val: 0,
                is_8bit: false,
                default_if_zero,
            });
        }
        let shift = mask.trailing_zeros();
        let shifted = mask >> shift;
        if shifted == 0 || (shifted & shifted.wrapping_add(1)) != 0 {
            return Err(bmp_err(format!(
                "non-contiguous BMP bitfield mask 0x{mask:08X}"
            )));
        }
        Ok(Self {
            mask,
            shift,
            max_val: shifted,
            is_8bit: shifted == 0xFF,
            default_if_zero,
        })
    }

    #[inline(always)]
    fn extract(self, px: u32) -> u8 {
        if self.mask == 0 {
            return self.default_if_zero;
        }
        let val = (px & self.mask) >> self.shift;
        if self.is_8bit {
            val as u8
        } else {
            (((val as u64) * 255 + (self.max_val as u64) / 2) / (self.max_val as u64)) as u8
        }
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_i32_le(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

struct ParsedBmpHeader {
    width: u32,
    height: u32,
    top_down: bool,
    bpp: u16,
    rgba_len: usize,
    bitfields: Option<(BitMask, BitMask, BitMask, BitMask)>,
    pixel_offset: usize,
    unpadded_row: usize,
    stride: usize,
    pixel_end: usize,
}

fn parse_bmp_header(bytes: &[u8]) -> Result<ParsedBmpHeader, GpdError> {
    if bytes.len() < BMP_FILE_HEADER_SIZE + 40 {
        return Err(bmp_err("input shorter than minimum 54-byte BMP header"));
    }
    if &bytes[0..2] != b"BM" {
        return Err(bmp_err("invalid BMP signature (expected `BM`)"));
    }

    let pixel_offset = read_u32_le(bytes, 10) as usize;
    let dib_size = read_u32_le(bytes, 14) as usize;

    if !matches!(dib_size, 40 | 52 | 56 | 108 | 124) {
        return Err(bmp_err(format!(
            "unsupported BMP DIB header size {dib_size} (supported: 40, 52, 56, 108, 124)"
        )));
    }
    let header_end = BMP_FILE_HEADER_SIZE + dib_size;
    if bytes.len() < header_end {
        return Err(bmp_err("truncated BMP DIB header"));
    }

    let width_signed = read_i32_le(bytes, 18);
    let height_signed = read_i32_le(bytes, 22);
    if width_signed <= 0 || height_signed == 0 {
        return Err(bmp_err(format!(
            "invalid BMP dimensions {width_signed}x{height_signed}"
        )));
    }
    let width = width_signed as u32;
    let height = height_signed.unsigned_abs();
    let top_down = height_signed < 0;

    let planes = read_u16_le(bytes, 26);
    if planes != 1 {
        return Err(bmp_err(format!("invalid BMP plane count {planes} (expected 1)")));
    }

    let bpp = read_u16_le(bytes, 28);
    let compression = read_u32_le(bytes, 30);

    match (bpp, compression) {
        (24, BI_RGB) | (32, BI_RGB) | (32, BI_BITFIELDS) => {}
        _ => {
            return Err(bmp_err(format!(
                "unsupported BMP format: bpp={bpp}, compression={compression}"
            )));
        }
    }

    let rgba_len = checked_rgba_len(width, height, max_image_bytes())?;

    // Parse bitmasks for 32-bit BI_BITFIELDS
    let bitfields = if compression == BI_BITFIELDS {
        let mask_end = if dib_size >= 56 { 70 } else { 66 };
        if bytes.len() < mask_end {
            return Err(bmp_err("truncated BMP BI_BITFIELDS masks"));
        }
        if pixel_offset < mask_end {
            return Err(bmp_err("BMP pixel data offset overlaps bitfield masks"));
        }
        let r_mask = BitMask::new(read_u32_le(bytes, 54), 0)?;
        let g_mask = BitMask::new(read_u32_le(bytes, 58), 0)?;
        let b_mask = BitMask::new(read_u32_le(bytes, 62), 0)?;
        let a_mask_raw = if dib_size >= 56 {
            read_u32_le(bytes, 66)
        } else {
            0
        };
        let a_mask = BitMask::new(a_mask_raw, 255)?;
        Some((r_mask, g_mask, b_mask, a_mask))
    } else {
        None
    };

    if pixel_offset < header_end || pixel_offset > bytes.len() {
        return Err(bmp_err(format!(
            "invalid BMP pixel_offset {pixel_offset} (header_end={header_end}, file_len={})",
            bytes.len()
        )));
    }

    let bytes_per_px = (bpp / 8) as usize;
    let unpadded_row = (width as usize)
        .checked_mul(bytes_per_px)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;
    let stride = unpadded_row
        .checked_add(3)
        .ok_or(GpdError::DimensionsOverflow { width, height })?
        & !3;
    let total_pixel_bytes = stride
        .checked_mul(height as usize)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;
    let pixel_end = pixel_offset
        .checked_add(total_pixel_bytes)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;

    if pixel_end > bytes.len() {
        return Err(bmp_err(format!(
            "truncated BMP pixel data: need {pixel_end} bytes, file has {} bytes",
            bytes.len()
        )));
    }

    Ok(ParsedBmpHeader {
        width,
        height,
        top_down,
        bpp,
        rgba_len,
        bitfields,
        pixel_offset,
        unpadded_row,
        stride,
        pixel_end,
    })
}

/// Validate that `bytes` is a structurally valid supported BMP image (minimum 54 bytes,
/// `BM` magic, supported DIB header size, non-zero dimensions, memory cap, and sufficient
/// pixel payload) without allocating the full RGBA8 pixel buffer.
pub fn validate_bmp(bytes: &[u8]) -> Result<(), GpdError> {
    parse_bmp_header(bytes).map(|_| ())
}

/// Boolean convenience wrapper around [`validate_bmp`].
pub fn looks_like_valid_bmp(bytes: &[u8]) -> bool {
    validate_bmp(bytes).is_ok()
}

/// Decode a Windows BMP image (24-bit BI_RGB, 32-bit BI_RGB, 32-bit BI_BITFIELDS;
/// bottom-up or top-down; DIB header sizes 40/52/56/108/124) into [`RgbaImage`].
pub fn decode_bmp(bytes: &[u8]) -> Result<RgbaImage, GpdError> {
    let hdr = parse_bmp_header(bytes)?;
    let width = hdr.width;
    let height = hdr.height;
    let top_down = hdr.top_down;
    let bpp = hdr.bpp;
    let bitfields = hdr.bitfields;
    let unpadded_row = hdr.unpadded_row;
    let stride = hdr.stride;

    let pixel_data = &bytes[hdr.pixel_offset..hdr.pixel_end];
    let mut rgba = vec![0u8; hdr.rgba_len];
    let w = width as usize;
    let h = height as usize;

    for row_idx in 0..h {
        let src_row = &pixel_data[row_idx * stride..row_idx * stride + unpadded_row];
        let dst_y = if top_down { row_idx } else { h - 1 - row_idx };
        let dst_row = &mut rgba[dst_y * w * 4..(dst_y + 1) * w * 4];
        let dst_pixels = dst_row.as_chunks_mut::<4>().0;

        match (bpp, bitfields) {
            (24, None) => {
                for (dst, src) in dst_pixels.iter_mut().zip(src_row.as_chunks::<3>().0) {
                    *dst = [src[2], src[1], src[0], 255];
                }
            }
            (32, None) => {
                for (dst, src) in dst_pixels.iter_mut().zip(src_row.as_chunks::<4>().0) {
                    *dst = [src[2], src[1], src[0], src[3]];
                }
            }
            (32, Some((rm, gm, bm, am))) => {
                let is_standard_bgra = rm.mask == 0x00FF_0000
                    && gm.mask == 0x0000_FF00
                    && bm.mask == 0x0000_00FF
                    && am.mask == 0xFF00_0000;
                if is_standard_bgra {
                    for (dst, src) in dst_pixels.iter_mut().zip(src_row.as_chunks::<4>().0) {
                        *dst = [src[2], src[1], src[0], src[3]];
                    }
                } else {
                    for (dst, src) in dst_pixels.iter_mut().zip(src_row.as_chunks::<4>().0) {
                        let px = u32::from_le_bytes(*src);
                        *dst = [
                            rm.extract(px),
                            gm.extract(px),
                            bm.extract(px),
                            am.extract(px),
                        ];
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(RgbaImage {
        width,
        height,
        rgba,
    })
}

/// Encode an RGBA8 buffer as a 32-bit BGRA bottom-up BMP using `BITMAPV4HEADER`
/// (`BI_BITFIELDS` with explicit `R=0x00FF0000, G=0x0000FF00, B=0x000000FF, A=0xFF000000`).
pub fn encode_bmp<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    mut writer: W,
) -> Result<(), GpdError> {
    let expected = validate_rgba_buffer(width, height, rgba, max_image_bytes())?;
    let width_i32 =
        i32::try_from(width).map_err(|_| bmp_err(format!("BMP width {width} exceeds i32::MAX")))?;
    let height_i32 = i32::try_from(height)
        .map_err(|_| bmp_err(format!("BMP height {height} exceeds i32::MAX")))?;

    let image_size = u32::try_from(expected)
        .map_err(|_| GpdError::DimensionsOverflow { width, height })?;
    let file_size = (BMP_V4_TOTAL_HEADER as u32)
        .checked_add(image_size)
        .ok_or(GpdError::DimensionsOverflow { width, height })?;

    let mut header = [0u8; BMP_V4_TOTAL_HEADER];

    // 14-byte BITMAPFILEHEADER
    header[0..2].copy_from_slice(b"BM");
    header[2..6].copy_from_slice(&file_size.to_le_bytes());
    header[10..14].copy_from_slice(&(BMP_V4_TOTAL_HEADER as u32).to_le_bytes());

    // 108-byte BITMAPV4HEADER
    header[14..18].copy_from_slice(&(BMP_V4_DIB_SIZE as u32).to_le_bytes());
    header[18..22].copy_from_slice(&width_i32.to_le_bytes());
    header[22..26].copy_from_slice(&height_i32.to_le_bytes()); // positive => bottom-up
    header[26..28].copy_from_slice(&1u16.to_le_bytes()); // planes
    header[28..30].copy_from_slice(&32u16.to_le_bytes()); // bpp
    header[30..34].copy_from_slice(&BI_BITFIELDS.to_le_bytes());
    header[34..38].copy_from_slice(&image_size.to_le_bytes());
    header[38..42].copy_from_slice(&2835i32.to_le_bytes()); // x pixels per meter (~72 DPI)
    header[42..46].copy_from_slice(&2835i32.to_le_bytes()); // y pixels per meter (~72 DPI)
    // Explicit RGBA masks (little-endian BGRA byte order)
    header[54..58].copy_from_slice(&0x00FF_0000u32.to_le_bytes()); // Red
    header[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes()); // Green
    header[62..66].copy_from_slice(&0x0000_00FFu32.to_le_bytes()); // Blue
    header[66..70].copy_from_slice(&0xFF00_0000u32.to_le_bytes()); // Alpha
    // LCS_sRGB ("BGRs"); remaining 48 bytes stay zeroed
    header[70..74].copy_from_slice(b"BGRs");

    writer.write_all(&header)?;

    // Convert RGBA -> BGRA per scanline in a reusable L1-resident row buffer (bottom-up).
    let row_bytes = (width as usize) * 4;
    let mut row_buf = vec![0u8; row_bytes];
    for y in (0..height as usize).rev() {
        let src_row = rgba[y * row_bytes..(y + 1) * row_bytes].as_chunks::<4>().0;
        let dst_row = row_buf.as_chunks_mut::<4>().0;
        for (dst, src) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst = [src[2], src[1], src[0], src[3]];
        }
        writer.write_all(&row_buf)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bmp_v4_bitfields_roundtrip_with_alpha() {
        let rgba: Vec<u8> = vec![
            255, 0, 0, 255,       0, 255, 0, 128,       0x12, 0x34, 0x56, 0,
            0, 0, 0, 0,           10, 20, 30, 200,      255, 255, 255, 255,
        ];
        let mut enc = Vec::new();
        encode_bmp(3, 2, &rgba, &mut enc).unwrap();
        assert_eq!(&enc[0..2], b"BM");
        assert_eq!(read_u32_le(&enc, 14), 108); // BITMAPV4HEADER
        assert_eq!(read_u32_le(&enc, 30), BI_BITFIELDS);

        assert!(validate_bmp(&enc).is_ok());
        assert!(looks_like_valid_bmp(&enc));
        let dec = decode_bmp(&enc).unwrap();
        assert_eq!((dec.width, dec.height), (3, 2));
        assert_eq!(dec.rgba, rgba);

        // Corrupt BM-prefixed slice returns Err from validate_bmp without allocating
        assert!(matches!(
            validate_bmp(b"BM corrupted payload"),
            Err(GpdError::CodecError { format: "BMP", .. })
        ));
    }

    #[test]
    fn bmp_24bit_bi_rgb_padding_for_odd_widths() {
        // Test widths 1, 3, 5 (requiring 1, 3, 1 padding bytes per row) in both bottom-up and top-down
        for width in [1u32, 3, 5] {
            for top_down in [false, true] {
                let height = 2u32;
                let unpadded = (width as usize) * 3;
                let stride = unpadded.div_ceil(4) * 4;
                let pixel_bytes = stride * (height as usize);
                let file_size = (54 + pixel_bytes) as u32;
                let height_i32 = if top_down { -(height as i32) } else { height as i32 };

                let mut raw = Vec::with_capacity(file_size as usize);
                raw.extend_from_slice(b"BM");
                raw.extend_from_slice(&file_size.to_le_bytes());
                raw.extend_from_slice(&0u32.to_le_bytes());
                raw.extend_from_slice(&54u32.to_le_bytes());
                raw.extend_from_slice(&40u32.to_le_bytes());
                raw.extend_from_slice(&(width as i32).to_le_bytes());
                raw.extend_from_slice(&height_i32.to_le_bytes());
                raw.extend_from_slice(&1u16.to_le_bytes());
                raw.extend_from_slice(&24u16.to_le_bytes());
                raw.extend_from_slice(&BI_RGB.to_le_bytes());
                raw.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
                raw.extend_from_slice(&[0u8; 16]);

                let mut expected_rgba = vec![0u8; (width * height * 4) as usize];
                for src_row in 0..height as usize {
                    let dst_y = if top_down { src_row } else { (height as usize) - 1 - src_row };
                    for x in 0..width as usize {
                        let r = ((dst_y * 50 + x * 17) & 0xFF) as u8;
                        let g = ((dst_y * 30 + x * 29) & 0xFF) as u8;
                        let b = ((dst_y * 10 + x * 41) & 0xFF) as u8;
                        raw.extend_from_slice(&[b, g, r]);
                        let off = (dst_y * width as usize + x) * 4;
                        expected_rgba[off..off + 4].copy_from_slice(&[r, g, b, 255]);
                    }
                    raw.resize(raw.len() + (stride - unpadded), 0xAA); // non-zero padding bytes
                }

                let dec = decode_bmp(&raw).unwrap();
                assert_eq!((dec.width, dec.height), (width, height));
                assert_eq!(dec.rgba, expected_rgba);
            }
        }
    }

    #[test]
    fn bmp_32bit_bi_rgb_and_custom_bitfields() {
        // 32-bit BI_RGB top-down (height = -1)
        let mut bi_rgb = Vec::new();
        bi_rgb.extend_from_slice(b"BM");
        bi_rgb.extend_from_slice(&62u32.to_le_bytes());
        bi_rgb.extend_from_slice(&0u32.to_le_bytes());
        bi_rgb.extend_from_slice(&54u32.to_le_bytes());
        bi_rgb.extend_from_slice(&40u32.to_le_bytes());
        bi_rgb.extend_from_slice(&2i32.to_le_bytes());
        bi_rgb.extend_from_slice(&(-1i32).to_le_bytes());
        bi_rgb.extend_from_slice(&1u16.to_le_bytes());
        bi_rgb.extend_from_slice(&32u16.to_le_bytes());
        bi_rgb.extend_from_slice(&BI_RGB.to_le_bytes());
        bi_rgb.extend_from_slice(&8u32.to_le_bytes());
        bi_rgb.extend_from_slice(&[0u8; 16]);
        bi_rgb.extend_from_slice(&[30, 20, 10, 40, 255, 0, 128, 255]);

        let dec = decode_bmp(&bi_rgb).unwrap();
        assert_eq!(dec.rgba, vec![10, 20, 30, 40, 128, 0, 255, 255]);

        // 32-bit BI_BITFIELDS with non-standard RGBA byte order (R=0xFF, G=0xFF00, B=0xFF0000, A=0xFF000000)
        let mut custom = Vec::new();
        encode_bmp(1, 1, &[11, 22, 33, 44], &mut custom).unwrap();
        custom[54..58].copy_from_slice(&0x0000_00FFu32.to_le_bytes()); // R
        custom[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes()); // G
        custom[62..66].copy_from_slice(&0x00FF_0000u32.to_le_bytes()); // B
        custom[66..70].copy_from_slice(&0xFF00_0000u32.to_le_bytes()); // A
        custom[122..126].copy_from_slice(&[11, 22, 33, 44]); // RGBA in LE u32
        let dec_custom = decode_bmp(&custom).unwrap();
        assert_eq!(dec_custom.rgba, vec![11, 22, 33, 44]);
    }

    #[test]
    fn bmp_rejects_i32_min_height_and_oom() {
        let mut min_h = vec![0u8; 58];
        min_h[0..2].copy_from_slice(b"BM");
        min_h[10..14].copy_from_slice(&54u32.to_le_bytes());
        min_h[14..18].copy_from_slice(&40u32.to_le_bytes());
        min_h[18..22].copy_from_slice(&1i32.to_le_bytes());
        min_h[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        min_h[26..28].copy_from_slice(&1u16.to_le_bytes());
        min_h[28..30].copy_from_slice(&32u16.to_le_bytes());
        assert!(matches!(
            decode_bmp(&min_h),
            Err(GpdError::ImageTooLarge { .. } | GpdError::DimensionsOverflow { .. })
        ));

        // OOM header: 9000 x 9000 x 4 = 324 MB > 256 MiB default cap
        let mut oom = vec![0u8; 58];
        oom[0..2].copy_from_slice(b"BM");
        oom[10..14].copy_from_slice(&54u32.to_le_bytes());
        oom[14..18].copy_from_slice(&40u32.to_le_bytes());
        oom[18..22].copy_from_slice(&9000i32.to_le_bytes());
        oom[22..26].copy_from_slice(&9000i32.to_le_bytes());
        oom[26..28].copy_from_slice(&1u16.to_le_bytes());
        oom[28..30].copy_from_slice(&32u16.to_le_bytes());
        assert!(!looks_like_valid_bmp(&oom));
        assert!(matches!(decode_bmp(&oom), Err(GpdError::ImageTooLarge { .. })));
    }
}
