use std::io::Write;

use crate::codecs::{
    CompressionLevel, RgbaImage, checked_rgba_len, max_image_bytes, validate_rgba_buffer,
};
use crate::format::GpdError;

const TGA_HEADER_SIZE: usize = 18;

fn tga_err(msg: impl Into<String>) -> GpdError {
    GpdError::CodecError {
        format: "TGA",
        message: msg.into(),
    }
}

struct TgaHeader {
    width: u32,
    height: u32,
    image_type: u8,
    bpp: usize,
    top_down: bool,
    right_to_left: bool,
    data_offset: usize,
}

fn parse_tga_header(bytes: &[u8]) -> Result<TgaHeader, GpdError> {
    if bytes.len() < TGA_HEADER_SIZE {
        return Err(tga_err("input shorter than 18-byte TGA header"));
    }

    let id_length = bytes[0] as usize;
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    let width = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
    let height = u16::from_le_bytes([bytes[14], bytes[15]]) as u32;
    let pixel_depth = bytes[16];
    let descriptor = bytes[17];

    if color_map_type != 0 {
        return Err(tga_err(format!(
            "colormapped TGA (color_map_type={color_map_type}) is not supported"
        )));
    }

    let bpp = match (image_type, pixel_depth) {
        (2 | 10, 24) => 3,
        (2 | 10, 32) => 4,
        (3 | 11, 8) => 1,
        (2 | 3 | 10 | 11, _) => {
            return Err(tga_err(format!(
                "unsupported TGA pixel depth {pixel_depth} for image type {image_type}"
            )));
        }
        _ => {
            return Err(tga_err(format!(
                "unsupported TGA image type {image_type} (supported: 2, 3, 10, 11)"
            )));
        }
    };

    let _ = checked_rgba_len(width, height, max_image_bytes())?;

    let data_offset = TGA_HEADER_SIZE + id_length;
    if data_offset > bytes.len() {
        return Err(tga_err("TGA image ID extends past end of file"));
    }

    Ok(TgaHeader {
        width,
        height,
        image_type,
        bpp,
        top_down: (descriptor & 0x20) != 0,
        right_to_left: (descriptor & 0x10) != 0,
        data_offset,
    })
}

#[inline(always)]
fn read_tga_pixel(src: &[u8], bpp: usize) -> [u8; 4] {
    match bpp {
        1 => [src[0], src[0], src[0], 255],
        3 => [src[2], src[1], src[0], 255],
        4 => [src[2], src[1], src[0], src[3]],
        _ => unreachable!(),
    }
}

/// Validate that `bytes` is a structurally valid supported TGA image (header, memory cap,
/// and uncompressed/RLE payload bounds) without allocating the full RGBA8 pixel buffer.
pub fn validate_tga(bytes: &[u8]) -> Result<(), GpdError> {
    let hdr = parse_tga_header(bytes)?;
    let pixel_count = (hdr.width as usize) * (hdr.height as usize);
    let data = &bytes[hdr.data_offset..];

    match hdr.image_type {
        2 | 3 => {
            let needed = pixel_count * hdr.bpp;
            if data.len() < needed {
                return Err(tga_err(format!(
                    "truncated uncompressed TGA pixel data: expected at least {needed} bytes, got {}",
                    data.len()
                )));
            }
            Ok(())
        }
        10 | 11 => {
            let mut pos = 0usize;
            let mut decoded = 0usize;
            while decoded < pixel_count {
                let pkt = *data
                    .get(pos)
                    .ok_or_else(|| tga_err("unexpected EOF in TGA RLE packet header"))?;
                pos += 1;
                let run_len = ((pkt & 0x7F) as usize) + 1;
                if decoded + run_len > pixel_count {
                    return Err(tga_err("TGA RLE packet exceeds image pixel count"));
                }
                if (pkt & 0x80) != 0 {
                    if pos + hdr.bpp > data.len() {
                        return Err(tga_err("truncated TGA RLE repeated pixel"));
                    }
                    pos += hdr.bpp;
                } else {
                    let needed = run_len * hdr.bpp;
                    if pos + needed > data.len() {
                        return Err(tga_err("truncated TGA RLE raw packet"));
                    }
                    pos += needed;
                }
                decoded += run_len;
            }
            Ok(())
        }
        _ => Err(tga_err(format!(
            "unsupported TGA image type {}",
            hdr.image_type
        ))),
    }
}

/// Boolean convenience wrapper around [`validate_tga`].
pub fn looks_like_valid_tga(bytes: &[u8]) -> bool {
    validate_tga(bytes).is_ok()
}

/// Decode a Truevision TGA image (types 2, 3, 10, 11) into a normalized RGBA8 [`RgbaImage`].
pub fn decode_tga(bytes: &[u8]) -> Result<RgbaImage, GpdError> {
    let hdr = parse_tga_header(bytes)?;
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let pixel_count = w * h;
    let data = &bytes[hdr.data_offset..];

    let mut rgba = vec![0u8; pixel_count * 4];
    let out_pixels = rgba.as_chunks_mut::<4>().0;

    let write_pixel = |out: &mut [[u8; 4]], stream_idx: usize, px: [u8; 4]| {
        let row = stream_idx / w;
        let col = stream_idx % w;
        let dst_y = if hdr.top_down { row } else { h - 1 - row };
        let dst_x = if hdr.right_to_left { w - 1 - col } else { col };
        out[dst_y * w + dst_x] = px;
    };

    match hdr.image_type {
        2 | 3 => {
            let needed = pixel_count * hdr.bpp;
            if data.len() < needed {
                return Err(tga_err(format!(
                    "truncated uncompressed TGA pixel data: expected at least {needed} bytes, got {}",
                    data.len()
                )));
            }
            if hdr.top_down && !hdr.right_to_left {
                match hdr.bpp {
                    4 => {
                        for (dst, src) in
                            out_pixels.iter_mut().zip(data[..needed].as_chunks::<4>().0)
                        {
                            *dst = [src[2], src[1], src[0], src[3]];
                        }
                    }
                    3 => {
                        for (dst, src) in
                            out_pixels.iter_mut().zip(data[..needed].as_chunks::<3>().0)
                        {
                            *dst = [src[2], src[1], src[0], 255];
                        }
                    }
                    1 => {
                        for (dst, &g) in out_pixels.iter_mut().zip(&data[..needed]) {
                            *dst = [g, g, g, 255];
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                for stream_idx in 0..pixel_count {
                    let off = stream_idx * hdr.bpp;
                    let px = read_tga_pixel(&data[off..off + hdr.bpp], hdr.bpp);
                    write_pixel(out_pixels, stream_idx, px);
                }
            }
        }
        10 | 11 => {
            let mut pos = 0usize;
            let mut decoded = 0usize;
            let linear_fast = hdr.top_down && !hdr.right_to_left;

            while decoded < pixel_count {
                let pkt = *data
                    .get(pos)
                    .ok_or_else(|| tga_err("unexpected EOF in TGA RLE packet header"))?;
                pos += 1;
                let run_len = ((pkt & 0x7F) as usize) + 1;
                if decoded + run_len > pixel_count {
                    return Err(tga_err("TGA RLE packet exceeds image pixel count"));
                }

                if (pkt & 0x80) != 0 {
                    if pos + hdr.bpp > data.len() {
                        return Err(tga_err("truncated TGA RLE repeated pixel"));
                    }
                    let px = read_tga_pixel(&data[pos..pos + hdr.bpp], hdr.bpp);
                    pos += hdr.bpp;
                    if linear_fast {
                        out_pixels[decoded..decoded + run_len].fill(px);
                    } else {
                        for k in 0..run_len {
                            write_pixel(out_pixels, decoded + k, px);
                        }
                    }
                    decoded += run_len;
                } else {
                    let needed = run_len * hdr.bpp;
                    if pos + needed > data.len() {
                        return Err(tga_err("truncated TGA RLE raw packet"));
                    }
                    if linear_fast {
                        let dst_slice = &mut out_pixels[decoded..decoded + run_len];
                        let src_slice = &data[pos..pos + needed];
                        match hdr.bpp {
                            4 => {
                                for (dst, src) in
                                    dst_slice.iter_mut().zip(src_slice.as_chunks::<4>().0)
                                {
                                    *dst = [src[2], src[1], src[0], src[3]];
                                }
                            }
                            3 => {
                                for (dst, src) in
                                    dst_slice.iter_mut().zip(src_slice.as_chunks::<3>().0)
                                {
                                    *dst = [src[2], src[1], src[0], 255];
                                }
                            }
                            1 => {
                                for (dst, &g) in dst_slice.iter_mut().zip(src_slice) {
                                    *dst = [g, g, g, 255];
                                }
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        for k in 0..run_len {
                            let off = pos + k * hdr.bpp;
                            let px = read_tga_pixel(&data[off..off + hdr.bpp], hdr.bpp);
                            write_pixel(out_pixels, decoded + k, px);
                        }
                    }
                    pos += needed;
                    decoded += run_len;
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(RgbaImage {
        width: hdr.width,
        height: hdr.height,
        rgba,
    })
}

/// Encode an RGBA8 buffer as 32-bit BGRA top-left Type 10 (RLE) TGA (`descriptor = 0x28`).
///
/// Uses Type 10 per-scanline RLE across all [`CompressionLevel`] modes so `gpd smudge`
/// produces compact TGA files for UI/sprites (~90 KB for 1080p UI instead of 8 MB raw)
/// while streaming through a 64 KiB buffer with SIMD-friendly RGBA->BGRA staging.
pub fn encode_tga<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    _compression: CompressionLevel,
    mut writer: W,
) -> Result<(), GpdError> {
    validate_rgba_buffer(width, height, rgba, max_image_bytes())?;
    let w16 = u16::try_from(width)
        .map_err(|_| tga_err(format!("TGA width {width} exceeds u16::MAX (65535)")))?;
    let h16 = u16::try_from(height)
        .map_err(|_| tga_err(format!("TGA height {height} exceeds u16::MAX (65535)")))?;

    let mut header = [0u8; TGA_HEADER_SIZE];
    header[2] = 10; // Type 10: RLE Truecolor
    header[12..14].copy_from_slice(&w16.to_le_bytes());
    header[14..16].copy_from_slice(&h16.to_le_bytes());
    header[16] = 32; // 32-bit BGRA
    header[17] = 0x28; // top-left origin (0x20) + 8-bit alpha (0x08)

    const CHUNK_FLUSH: usize = 60 * 1024;
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(&header);

    let row_px = width as usize;
    let mut raw_stage = [[0u8; 4]; 128];

    for row in rgba.as_chunks::<4>().0.chunks_exact(row_px) {
        let mut i = 0usize;
        while i < row_px {
            if i + 1 < row_px && row[i] == row[i + 1] {
                let px = row[i];
                let mut run = 2usize;
                while run < 128 && i + run < row_px && row[i + run] == px {
                    run += 1;
                }
                buf.push(0x80 | ((run - 1) as u8));
                buf.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                i += run;
            } else {
                let start = i;
                let mut raw_len = 1usize;
                while raw_len < 128 && start + raw_len < row_px {
                    let cur = start + raw_len;
                    if cur + 1 < row_px && row[cur] == row[cur + 1] {
                        break;
                    }
                    raw_len += 1;
                }
                buf.push((raw_len - 1) as u8);
                let stage = &mut raw_stage[..raw_len];
                for (d, s) in stage.iter_mut().zip(&row[start..start + raw_len]) {
                    *d = [s[2], s[1], s[0], s[3]];
                }
                buf.extend_from_slice(stage.as_flattened());
                i += raw_len;
            }

            if buf.len() >= CHUNK_FLUSH {
                writer.write_all(&buf)?;
                buf.clear();
            }
        }
    }

    if !buf.is_empty() {
        writer.write_all(&buf)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tga_header(
        id_len: u8,
        image_type: u8,
        w: u16,
        h: u16,
        depth: u8,
        descriptor: u8,
    ) -> [u8; 18] {
        let mut hdr = [0u8; 18];
        hdr[0] = id_len;
        hdr[2] = image_type;
        hdr[12..14].copy_from_slice(&w.to_le_bytes());
        hdr[14..16].copy_from_slice(&h.to_le_bytes());
        hdr[16] = depth;
        hdr[17] = descriptor;
        hdr
    }

    #[test]
    fn tga_roundtrip_rle_all_compression_levels() {
        let rgba: Vec<u8> = vec![
            255, 0, 0, 255,   255, 0, 0, 255,   255, 0, 0, 255,   0x12, 0x34, 0x56, 0,
            0, 0, 0, 0,       10, 20, 30, 128,  40, 50, 60, 255,  40, 50, 60, 255,
        ];

        for comp in [
            CompressionLevel::Fast,
            CompressionLevel::Default,
            CompressionLevel::Best,
        ] {
            let mut enc = Vec::new();
            encode_tga(4, 2, &rgba, comp, &mut enc).unwrap();
            assert_eq!(enc[2], 10, "TGA encoder should default to Type 10 RLE");
            assert!(looks_like_valid_tga(&enc));
            let dec = decode_tga(&enc).unwrap();
            assert_eq!((dec.width, dec.height), (4, 2));
            assert_eq!(dec.rgba, rgba);
        }
    }

    #[test]
    fn tga_decode_type2_24bit_bottom_up_and_hflip_with_id() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&make_tga_header(4, 2, 2, 2, 24, 0x10));
        raw.extend_from_slice(b"TEST");
        raw.extend_from_slice(&[255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255]);

        assert!(looks_like_valid_tga(&raw));
        let dec = decode_tga(&raw).unwrap();
        assert_eq!(
            dec.rgba,
            vec![
                255, 0, 0, 255,     0, 255, 0, 255,
                0, 0, 255, 255,     255, 255, 255, 255,
            ]
        );
    }

    #[test]
    fn tga_decode_type3_and_type11_grayscale() {
        let mut t3 = Vec::new();
        t3.extend_from_slice(&make_tga_header(0, 3, 3, 1, 8, 0x20));
        t3.extend_from_slice(&[0, 128, 255]);
        let dec3 = decode_tga(&t3).unwrap();
        assert_eq!(
            dec3.rgba,
            vec![0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255]
        );

        let mut t11 = Vec::new();
        t11.extend_from_slice(&make_tga_header(0, 11, 3, 1, 8, 0x20));
        t11.extend_from_slice(&[0x80 | 1, 100, 0, 200]);
        assert!(looks_like_valid_tga(&t11));
        let dec11 = decode_tga(&t11).unwrap();
        assert_eq!(
            dec11.rgba,
            vec![100, 100, 100, 255, 100, 100, 100, 255, 200, 200, 200, 255]
        );
    }

    #[test]
    fn tga_decode_type10_rle_24bit() {
        let mut t10 = Vec::new();
        t10.extend_from_slice(&make_tga_header(0, 10, 3, 1, 24, 0x20));
        t10.extend_from_slice(&[0x80 | 1, 10, 20, 30, 0, 40, 50, 60]);
        let dec = decode_tga(&t10).unwrap();
        assert_eq!(
            dec.rgba,
            vec![30, 20, 10, 255, 30, 20, 10, 255, 60, 50, 40, 255]
        );
    }

    #[test]
    fn tga_rejects_rle_overflow_colormapped_and_oom() {
        let mut ovf = Vec::new();
        ovf.extend_from_slice(&make_tga_header(0, 10, 2, 1, 32, 0x28));
        ovf.extend_from_slice(&[0x80 | 4, 1, 2, 3, 4]);
        assert!(matches!(
            validate_tga(&ovf),
            Err(GpdError::CodecError { format: "TGA", .. })
        ));
        assert!(!looks_like_valid_tga(&ovf));
        assert!(matches!(
            decode_tga(&ovf),
            Err(GpdError::CodecError { format: "TGA", .. })
        ));

        let mut cmap = make_tga_header(0, 1, 2, 2, 8, 0);
        cmap[1] = 1;
        assert!(matches!(
            validate_tga(&cmap),
            Err(GpdError::CodecError { format: "TGA", .. })
        ));
        assert!(matches!(
            decode_tga(&cmap),
            Err(GpdError::CodecError { format: "TGA", .. })
        ));

        let oom = make_tga_header(0, 2, 9000, 9000, 32, 0x28);
        assert!(matches!(
            validate_tga(&oom),
            Err(GpdError::ImageTooLarge { .. })
        ));
        assert!(!looks_like_valid_tga(&oom));
        assert!(matches!(
            decode_tga(&oom),
            Err(GpdError::ImageTooLarge { .. })
        ));
    }
}
