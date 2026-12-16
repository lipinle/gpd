use std::fs;
use std::io::{self, BufReader, BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gpd::{
    CompressionLevel, ImageFormat, RgbaImage, decode_image, decode_png_to_rgba8, encode_image,
};
use rayon::prelude::*;

const WIDTH: usize = 1920;
const HEIGHT: usize = 1080;

// ============================================================================
// Pure-Rust Spec-Compliant Uncompressed PNG (compress_level = 0, Stored DEFLATE)
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Png0Filter {
    None,
    Sub,
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

fn crc32_chunk(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in chunk_type {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    for &b in data {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

struct Adler32 {
    s1: u32,
    s2: u32,
}

impl Adler32 {
    fn new() -> Self {
        Self { s1: 1, s2: 0 }
    }

    fn update(&mut self, data: &[u8]) {
        const NMAX: usize = 5552;
        const MOD_ADLER: u32 = 65521;
        for chunk in data.chunks(NMAX) {
            let mut s1 = self.s1;
            let mut s2 = self.s2;
            for &b in chunk {
                s1 += b as u32;
                s2 += s1;
            }
            self.s1 = s1 % MOD_ADLER;
            self.s2 = s2 % MOD_ADLER;
        }
    }

    fn finish(self) -> u32 {
        (self.s2 << 16) | self.s1
    }
}

fn write_png_chunk<W: Write>(out: &mut W, chunk_type: &[u8; 4], data: &[u8]) -> io::Result<()> {
    let len = u32::try_from(data.len())
        .map_err(|_| io::Error::other("PNG chunk exceeds u32::MAX bytes"))?;
    let crc = crc32_chunk(chunk_type, data);
    out.write_all(&len.to_be_bytes())?;
    out.write_all(chunk_type)?;
    out.write_all(data)?;
    out.write_all(&crc.to_be_bytes())?;
    Ok(())
}

/// Encode RGBA8 pixels into a spec-compliant Uncompressed PNG (level 0, RFC 1950 + RFC 1951
/// Stored DEFLATE blocks) with either `Filter::None` (byte 0) or `Filter::Sub` (byte 1).
fn encode_uncompressed_png<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    filter: Png0Filter,
    out: &mut W,
) -> io::Result<()> {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w * 4;
    assert_eq!(rgba.len(), row_bytes * h);

    // 1. Build filtered PNG scanlines (1 filter byte + row_bytes per scanline)
    let scanline_len = 1 + row_bytes;
    let raw_len = h * scanline_len;
    let mut scanlines = vec![0u8; raw_len];

    match filter {
        Png0Filter::None => {
            for (dst_row, src_row) in scanlines
                .chunks_exact_mut(scanline_len)
                .zip(rgba.chunks_exact(row_bytes))
            {
                dst_row[0] = 0; // PNG Filter type 0 (None)
                dst_row[1..].copy_from_slice(src_row);
            }
        }
        Png0Filter::Sub => {
            for (dst_row, src_row) in scanlines
                .chunks_exact_mut(scanline_len)
                .zip(rgba.chunks_exact(row_bytes))
            {
                dst_row[0] = 1; // PNG Filter type 1 (Sub, bpp = 4)
                let dst = &mut dst_row[1..];
                dst[..4].copy_from_slice(&src_row[..4]);
                for i in 4..row_bytes {
                    dst[i] = src_row[i].wrapping_sub(src_row[i - 4]);
                }
            }
        }
    }

    // 2. Wrap filtered scanlines in a valid RFC 1950 zlib stream with Stored DEFLATE blocks (<= 65,535 bytes)
    const MAX_STORED_BLOCK: usize = 65_535;
    let num_blocks = raw_len.div_ceil(MAX_STORED_BLOCK).max(1);
    let mut zlib = Vec::with_capacity(2 + raw_len + num_blocks * 5 + 4);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF=0x78 (deflate 32K), FLG=0x01 (FCHECK valid, FLEVEL=0)

    let mut adler = Adler32::new();
    adler.update(&scanlines);

    if scanlines.is_empty() {
        zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        for (idx, block) in scanlines.chunks(MAX_STORED_BLOCK).enumerate() {
            let is_last = idx + 1 == num_blocks;
            let len = block.len() as u16;
            let nlen = !len;
            zlib.push(if is_last { 0x01 } else { 0x00 }); // BFINAL | BTYPE=00 (Stored)
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&nlen.to_le_bytes());
            zlib.extend_from_slice(block);
        }
    }
    zlib.extend_from_slice(&adler.finish().to_be_bytes());

    // 3. Emit PNG signature + IHDR + IDAT + IEND
    out.write_all(b"\x89PNG\r\n\x1a\n")?;

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth = 8
    ihdr[9] = 6; // color type = 6 (RGBA)
    ihdr[10] = 0; // compression = 0 (deflate)
    ihdr[11] = 0; // filter = 0 (adaptive)
    ihdr[12] = 0; // interlace = 0 (none)
    write_png_chunk(out, b"IHDR", &ihdr)?;
    write_png_chunk(out, b"IDAT", &zlib)?;
    write_png_chunk(out, b"IEND", &[])?;
    Ok(())
}

/// Self-validation guard: verifies both `Filter::None` and `Filter::Sub` produce valid PNGs
/// that decode bit-exact via `gpd::decode_png_to_rgba8` (including multi-block Stored DEFLATE > 65,535 B).
fn self_validate_png0_writer() {
    for (w, h) in [(7u32, 5u32), (200u32, 120u32)] {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            px[0] = ((i * 3) as u8).wrapping_add((state & 0x3F) as u8);
            px[1] = ((i * 5) as u8).wrapping_add(((state >> 8) & 0x3F) as u8);
            px[2] = ((i * 7) as u8).wrapping_add(((state >> 16) & 0x3F) as u8);
            px[3] = if i % 11 == 0 {
                0
            } else {
                ((state >> 24) & 0xFF) as u8
            };
        }

        for filter in [Png0Filter::None, Png0Filter::Sub] {
            let mut png_bytes = Vec::new();
            encode_uncompressed_png(w, h, &rgba, filter, &mut png_bytes)
                .expect("uncompressed PNG encode failed");
            let (dw, dh, decoded) = decode_png_to_rgba8(Cursor::new(&png_bytes))
                .expect("`png` crate rejected generated level-0 PNG");
            assert_eq!((dw, dh), (w, h));
            assert_eq!(
                decoded, rgba,
                "self-validation bit-exact mismatch for {filter:?} ({w}x{h})"
            );
        }
    }
}

fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn maybe_run_internal_png0_filter() -> bool {
    let mut args = std::env::args().skip(1);
    let Some(flag) = args.next() else {
        return false;
    };

    match flag.as_str() {
        "--internal-png0-clean=none" | "--internal-png0-clean=sub" => {
            let filter = if flag.ends_with("=sub") {
                Png0Filter::Sub
            } else {
                Png0Filter::None
            };
            let stdin = io::stdin();
            let stdout = io::stdout();
            let reader = BufReader::with_capacity(64 * 1024, stdin.lock());
            let (w, h, rgba) =
                decode_png_to_rgba8(reader).expect("png0 clean failed to decode stdin PNG");
            let mut writer = BufWriter::with_capacity(256 * 1024, stdout.lock());
            encode_uncompressed_png(w, h, &rgba, filter, &mut writer)
                .expect("png0 clean failed to encode level-0 PNG");
            writer.flush().expect("png0 clean failed to flush stdout");
            true
        }
        "--internal-png0-smudge" => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut reader = stdin.lock();
            let mut writer = stdout.lock();
            io::copy(&mut reader, &mut writer).expect("png0 smudge passthrough failed");
            writer.flush().expect("png0 smudge failed to flush stdout");
            true
        }
        _ => false,
    }
}

#[derive(Clone)]
struct SceneParams {
    logo_cx: f32,
    logo_cy: f32,
    card_x: f32,
    card_y: f32,
    cta_w: f32,
    cta_h: f32,
    cta_color: [f32; 3],
    badge_count: usize,
    brush_dabs: Vec<(f32, f32, f32, [f32; 3], f32)>,
    shadow_alpha: f32,
    shadow_radius: f32,
    brightness_delta: i16,
}

impl Default for SceneParams {
    fn default() -> Self {
        Self {
            logo_cx: 420.0,
            logo_cy: 300.0,
            card_x: 680.0,
            card_y: 220.0,
            cta_w: 280.0,
            cta_h: 72.0,
            cta_color: [37.0, 99.0, 235.0],
            badge_count: 1,
            brush_dabs: Vec::new(),
            shadow_alpha: 0.42,
            shadow_radius: 42.0,
            brightness_delta: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum BackgroundStyle {
    SmoothGradient,
    TexturedPhotoLike,
}

#[inline]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, bx: f32, by: f32, bw: f32, bh: f32, r: f32) -> f32 {
    let cx = bx + bw * 0.5;
    let cy = by + bh * 0.5;
    let dx = (px - cx).abs() - (bw * 0.5 - r);
    let dy = (py - cy).abs() - (bh * 0.5 - r);
    let outside = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
    let inside = dx.max(dy).min(0.0);
    outside + inside - r
}

#[inline]
fn blend_over(dst: [f32; 3], src: [f32; 3], alpha: f32) -> [f32; 3] {
    let a = clamp01(alpha);
    let inv = 1.0 - a;
    [
        src[0] * a + dst[0] * inv,
        src[1] * a + dst[1] * inv,
        src[2] * a + dst[2] * inv,
    ]
}

#[inline]
fn hash2d(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h as f32) * (1.0 / 4_294_967_295.0)
}

#[inline]
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - (ix as f32);
    let fy = y - (iy as f32);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);

    let v00 = hash2d(ix, iy, seed);
    let v10 = hash2d(ix + 1, iy, seed);
    let v01 = hash2d(ix, iy + 1, seed);
    let v11 = hash2d(ix + 1, iy + 1, seed);

    let nx0 = v00 + (v10 - v00) * ux;
    let nx1 = v01 + (v11 - v01) * ux;
    nx0 + (nx1 - nx0) * uy
}

#[inline]
fn fbm(x: f32, y: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    for oct in 0..5u32 {
        sum += amp * value_noise(x * freq, y * freq, seed.wrapping_add(oct * 101));
        freq *= 2.03;
        amp *= 0.5;
    }
    sum
}

fn precompute_background(style: BackgroundStyle) -> Vec<[f32; 3]> {
    let mut bg = vec![[0.0f32; 3]; WIDTH * HEIGHT];
    bg.par_chunks_exact_mut(WIDTH)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f32;
            let v = yf / (HEIGHT as f32);
            for (x, dst) in row.iter_mut().enumerate() {
                let xf = x as f32;
                let u = xf / (WIDTH as f32);

                let t = (u * 0.65 + v * 0.35).clamp(0.0, 1.0);
                let mut col = if t < 0.5 {
                    let k = t * 2.0;
                    [
                        15.0 + (49.0 - 15.0) * k,
                        23.0 + (46.0 - 23.0) * k,
                        42.0 + (129.0 - 42.0) * k,
                    ]
                } else {
                    let k = (t - 0.5) * 2.0;
                    [
                        49.0 + (14.0 - 49.0) * k,
                        46.0 + (116.0 - 46.0) * k,
                        129.0 + (144.0 - 129.0) * k,
                    ]
                };

                let gx = (xf - 980.0) / 760.0;
                let gy = (yf - 440.0) / 520.0;
                let glow = (1.0 - (gx * gx + gy * gy).sqrt()).max(0.0).powf(2.2) * 0.35;
                col = blend_over(col, [129.0, 140.0, 248.0], glow);

                if matches!(style, BackgroundStyle::TexturedPhotoLike) {
                    // Multi-octave fractal landscape/bokeh lighting + realistic fine film grain
                    let n1 = fbm(u * 6.0, v * 3.5, 11);
                    let n2 = fbm(u * 22.0 + 3.1, v * 14.0 + 1.7, 29);
                    let detail = (n1 - 0.5) * 85.0 + (n2 - 0.5) * 42.0;
                    let grain_r = (hash2d(x as i32, y as i32, 101) - 0.5) * 14.0;
                    let grain_g = (hash2d(x as i32, y as i32, 211) - 0.5) * 14.0;
                    let grain_b = (hash2d(x as i32, y as i32, 307) - 0.5) * 14.0;

                    col[0] = (col[0] + detail * 0.95 + grain_r).clamp(12.0, 232.0);
                    col[1] = (col[1] + detail * 0.85 + grain_g).clamp(12.0, 232.0);
                    col[2] = (col[2] + detail * 1.10 + grain_b).clamp(12.0, 232.0);
                }

                *dst = col;
            }
        });
    bg
}

fn render_scene(bg: &[[f32; 3]], p: &SceneParams) -> RgbaImage {
    let mut rgba = vec![0u8; WIDTH * HEIGHT * 4];
    let card_w = 820.0f32;
    let card_h = 560.0f32;
    let cta_x = p.card_x + 60.0;
    let cta_y = p.card_y + 420.0;

    rgba.par_chunks_exact_mut(WIDTH * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f32;
            let bg_row = &bg[y * WIDTH..(y + 1) * WIDTH];
            let row_px = row.as_chunks_mut::<4>().0;

            for (x, out_px) in row_px.iter_mut().enumerate() {
                let xf = x as f32;
                let mut col = bg_row[x];

                // UI Card soft drop shadow + anti-aliased rounded card
                let sh_d = sd_rounded_box(
                    xf,
                    yf,
                    p.card_x + 14.0,
                    p.card_y + 22.0,
                    card_w,
                    card_h,
                    28.0,
                );
                if sh_d < p.shadow_radius {
                    let sh_a = (1.0 - smoothstep(0.0, p.shadow_radius, sh_d.max(0.0)))
                        * p.shadow_alpha;
                    col = blend_over(col, [4.0, 8.0, 20.0], sh_a);
                }

                let card_d = sd_rounded_box(xf, yf, p.card_x, p.card_y, card_w, card_h, 28.0);
                if card_d < 1.5 {
                    let card_a = 1.0 - smoothstep(-0.75, 0.75, card_d);
                    let card_grad = clamp01((yf - p.card_y) / card_h);
                    let card_col = [
                        236.0 - 14.0 * card_grad,
                        238.0 - 10.0 * card_grad,
                        240.0 - 4.0 * card_grad,
                    ];
                    col = blend_over(col, card_col, card_a);
                }

                // CTA button inside the card (shadow + AA)
                let cta_sh = sd_rounded_box(xf, yf, cta_x + 3.0, cta_y + 6.0, p.cta_w, p.cta_h, 16.0);
                if cta_sh < 18.0 {
                    let a = (1.0 - smoothstep(0.0, 18.0, cta_sh.max(0.0))) * 0.28;
                    col = blend_over(col, [15.0, 23.0, 42.0], a);
                }
                let cta_d = sd_rounded_box(xf, yf, cta_x, cta_y, p.cta_w, p.cta_h, 16.0);
                if cta_d < 1.5 {
                    let a = 1.0 - smoothstep(-0.75, 0.75, cta_d);
                    let hl = clamp01((yf - cta_y) / p.cta_h);
                    let btn_col = [
                        (p.cta_color[0] + 18.0 * (1.0 - hl)).min(240.0),
                        (p.cta_color[1] + 14.0 * (1.0 - hl)).min(240.0),
                        (p.cta_color[2] + 10.0 * (1.0 - hl)).min(240.0),
                    ];
                    col = blend_over(col, btn_col, a);
                }

                // Badges along top of card
                for b in 0..p.badge_count {
                    let bx = p.card_x + 60.0 + (b as f32) * 140.0;
                    let by = p.card_y + 48.0;
                    let bd = sd_rounded_box(xf, yf, bx, by, 118.0, 38.0, 19.0);
                    if bd < 1.5 {
                        let a = 1.0 - smoothstep(-0.75, 0.75, bd);
                        let bcol = match b % 3 {
                            0 => [16.0, 185.0, 129.0],
                            1 => [235.0, 158.0, 11.0],
                            _ => [230.0, 72.0, 153.0],
                        };
                        col = blend_over(col, bcol, a);
                    }
                }

                // Gradient circular logo + soft drop shadow
                let ldx = xf - (p.logo_cx + 10.0);
                let ldy = yf - (p.logo_cy + 16.0);
                let lsh_dist = (ldx * ldx + ldy * ldy).sqrt() - 105.0;
                if lsh_dist < 38.0 {
                    let a = (1.0 - smoothstep(0.0, 38.0, lsh_dist.max(0.0))) * 0.45;
                    col = blend_over(col, [2.0, 6.0, 23.0], a);
                }
                let cdx = xf - p.logo_cx;
                let cdy = yf - p.logo_cy;
                let cdist = (cdx * cdx + cdy * cdy).sqrt() - 105.0;
                if cdist < 1.5 {
                    let a = 1.0 - smoothstep(-0.75, 0.75, cdist);
                    let lt = clamp01((cdx + cdy + 160.0) / 320.0);
                    let lcol = [
                        232.0 * (1.0 - lt) + 56.0 * lt,
                        63.0 * (1.0 - lt) + 189.0 * lt,
                        94.0 * (1.0 - lt) + 236.0 * lt,
                    ];
                    col = blend_over(col, lcol, a);
                }

                // Localized translucent soft brush dabs
                for &(bx, by, rad, bcol, ba) in &p.brush_dabs {
                    let dx = xf - bx;
                    let dy = yf - by;
                    let d2 = dx * dx + dy * dy;
                    if d2 < rad * rad {
                        let falloff = (1.0 - d2.sqrt() / rad).powf(1.8);
                        col = blend_over(col, bcol, ba * falloff);
                    }
                }

                // Global brightness shift + semi-transparent outer 12px border
                let d = p.brightness_delta as f32;
                let r = (col[0] + d).round().clamp(0.0, 255.0) as u8;
                let g = (col[1] + d).round().clamp(0.0, 255.0) as u8;
                let b = (col[2] + d).round().clamp(0.0, 255.0) as u8;

                let edge = x.min(WIDTH - 1 - x).min(y).min(HEIGHT - 1 - y);
                let a = if edge < 12 {
                    ((edge + 1) * 255 / 12).min(255) as u8
                } else {
                    255u8
                };

                *out_px = [r, g, b, a];
            }
        });

    RgbaImage {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        rgba,
    }
}

fn build_40_designer_commits(style: BackgroundStyle) -> Vec<(RgbaImage, Vec<u8>)> {
    let bg = precompute_background(style);
    let mut state = SceneParams::default();
    let mut commits = Vec::with_capacity(40);

    for step in 0..40usize {
        match step {
            0..=9 => {
                if step > 0 {
                    state.logo_cx += if step % 2 == 0 { 16.0 } else { 12.0 };
                    state.logo_cy += if step % 3 == 0 { -10.0 } else { 14.0 };
                }
            }
            10..=19 => {
                let k = (step - 9) as f32;
                state.cta_w = 280.0 + k * 8.0;
                state.cta_h = 72.0 + (k % 3.0) * 4.0;
                state.cta_color = [
                    (37.0 + k * 19.0) % 220.0,
                    (99.0 + k * 11.0) % 210.0,
                    (220.0 - k * 12.0).max(60.0),
                ];
                state.card_x += if step % 2 == 0 { 4.0 } else { -2.0 };
                state.card_y += if step % 3 == 0 { 4.0 } else { 0.0 };
            }
            20..=29 => {
                let k = step - 20;
                if k < 4 {
                    state.badge_count = (k + 2).min(5);
                } else {
                    let bx = 300.0 + ((k * 173) % 1300) as f32;
                    let by = 180.0 + ((k * 131) % 700) as f32;
                    let bcol = match k % 3 {
                        0 => [235.0, 113.0, 133.0],
                        1 => [56.0, 189.0, 235.0],
                        _ => [167.0, 139.0, 235.0],
                    };
                    state.brush_dabs.push((bx, by, 72.0, bcol, 0.35));
                }
            }
            30..=34 => {
                let k = (step - 30) as f32;
                state.shadow_alpha = 0.32 + k * 0.06;
                state.shadow_radius = 34.0 + k * 8.0;
            }
            _ => {
                state.brightness_delta += 4;
            }
        }

        let img = render_scene(&bg, &state);
        let mut png_bytes = Vec::new();
        encode_image(
            &img,
            ImageFormat::Png,
            CompressionLevel::Default,
            &mut png_bytes,
        )
        .unwrap();
        commits.push((img, png_bytes));
    }

    commits
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size_bytes(&p);
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

fn run_git_cmd(repo: &Path, path_env: &str, args: &[&str]) -> std::process::Output {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(repo).env("PATH", path_env);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            cmd.env_remove(k);
        }
    }
    let out = cmd.output().expect("failed to run git");
    assert!(
        out.status.success(),
        "git {:?} failed in {}:\n{}",
        args,
        repo.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

#[derive(Clone, Copy)]
enum RepoFilter {
    None,
    Png0(Png0Filter),
    Gpd(&'static str),
}

struct RepoResult {
    label: &'static str,
    loose_bytes: u64,
    gc_bytes: u64,
    gc_agg_bytes: u64,
    commit_secs: f64,
}

#[allow(clippy::too_many_arguments)]
fn bench_repo(
    base_dir: &Path,
    gpd_bin: &Path,
    self_exe: &Path,
    path_env: &str,
    label: &'static str,
    filter: RepoFilter,
    commits: &[(RgbaImage, Vec<u8>)],
    verify_checkouts: bool,
) -> RepoResult {
    let dir_name = label.replace([' ', '(', ')', '=', '/'], "_");
    let repo = base_dir.join(dir_name);
    fs::create_dir_all(&repo).unwrap();

    run_git_cmd(&repo, path_env, &["init"]);
    run_git_cmd(&repo, path_env, &["config", "user.email", "designer@example.com"]);
    run_git_cmd(&repo, path_env, &["config", "user.name", "Designer"]);
    run_git_cmd(&repo, path_env, &["config", "gc.auto", "0"]);

    match filter {
        RepoFilter::None => {}
        RepoFilter::Png0(png_filter) => {
            let exe_quoted = shell_single_quote(&self_exe.to_string_lossy());
            let clean_arg = match png_filter {
                Png0Filter::None => "--internal-png0-clean=none",
                Png0Filter::Sub => "--internal-png0-clean=sub",
            };
            let clean_cmd = format!("{exe_quoted} {clean_arg}");
            let smudge_cmd = format!("{exe_quoted} --internal-png0-smudge");

            fs::write(repo.join(".gitattributes"), "*.png filter=png0\n").unwrap();
            run_git_cmd(&repo, path_env, &["config", "filter.png0.clean", &clean_cmd]);
            run_git_cmd(&repo, path_env, &["config", "filter.png0.smudge", &smudge_cmd]);
            run_git_cmd(&repo, path_env, &["config", "filter.png0.required", "true"]);
            run_git_cmd(&repo, path_env, &["add", ".gitattributes"]);
        }
        RepoFilter::Gpd(ver) => {
            let mut cmd = Command::new(gpd_bin);
            cmd.args([
                "init-git",
                "--apply",
                "--gpd-version",
                ver,
                "--formats",
                "png",
            ])
            .current_dir(&repo)
            .env("PATH", path_env);
            for (k, _) in std::env::vars() {
                if k.starts_with("GIT_CONFIG_") {
                    cmd.env_remove(k);
                }
            }
            let status = cmd.status().expect("failed to run gpd init-git");
            assert!(status.success(), "gpd init-git failed for {label}");
            run_git_cmd(&repo, path_env, &["add", ".gitattributes"]);
        }
    }

    let img_path = repo.join("hero_design.png");
    let mut revs = Vec::with_capacity(commits.len());

    let start = Instant::now();
    for (idx, (_, png_bytes)) in commits.iter().enumerate() {
        fs::write(&img_path, png_bytes).unwrap();
        run_git_cmd(&repo, path_env, &["add", "hero_design.png"]);
        let msg = format!("design iteration v{:02}", idx + 1);
        run_git_cmd(&repo, path_env, &["commit", "-q", "-m", &msg]);
        if verify_checkouts {
            let rev = String::from_utf8(run_git_cmd(&repo, path_env, &["rev-parse", "HEAD"]).stdout)
                .unwrap()
                .trim()
                .to_string();
            revs.push(rev);
        }
    }
    let commit_secs = start.elapsed().as_secs_f64();

    let objects_dir = repo.join(".git").join("objects");
    let loose_bytes = dir_size_bytes(&objects_dir);

    run_git_cmd(&repo, path_env, &["gc", "--prune=now", "-q"]);
    let gc_bytes = dir_size_bytes(&objects_dir);

    run_git_cmd(&repo, path_env, &["gc", "--aggressive", "--prune=now", "-q"]);
    let gc_agg_bytes = dir_size_bytes(&objects_dir);

    if verify_checkouts {
        for &check_idx in &[0usize, 19, 39] {
            run_git_cmd(
                &repo,
                path_env,
                &["checkout", &revs[check_idx], "--", "hero_design.png"],
            );
            let restored = fs::read(&img_path).unwrap();
            let (dec, _) = decode_image(&restored, Some(ImageFormat::Png)).unwrap();
            assert_eq!(
                dec, commits[check_idx].0,
                "Bit-exact checkout verification FAILED for `{label}` on commit #{}",
                check_idx + 1
            );
        }
        println!(
            "Bit-exact `{label}` checkout verified for commits #1, #20, and #40 (100% RGBA8 match)!"
        );
    }

    RepoResult {
        label,
        loose_bytes,
        gc_bytes,
        gc_agg_bytes,
        commit_secs,
    }
}

fn find_release_gpd_bin() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let release_dir = exe
        .parent()
        .and_then(|p| p.parent())
        .expect("unexpected example executable path");
    let candidate = release_dir.join("gpd");
    assert!(
        candidate.exists(),
        "release binary `{}` not found; run `cargo build --offline --release` first",
        candidate.display()
    );
    candidate
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn run_scene_benchmark(
    title: &str,
    style: BackgroundStyle,
    temp_root: &Path,
    gpd_bin: &Path,
    self_exe: &Path,
    path_env: &str,
) {
    println!("\n===========================================================================================");
    println!("{title}");
    println!("===========================================================================================");

    let gen_start = Instant::now();
    let commits = build_40_designer_commits(style);
    println!(
        "Generated 40 PNGs (CompressionLevel::Default) in {:.2}s.",
        gen_start.elapsed().as_secs_f64()
    );

    let total_raw_png: u64 = commits.iter().map(|(_, b)| b.len() as u64).sum();
    let avg_png = total_raw_png as f64 / commits.len() as f64;
    println!(
        "Baseline PNG: avg 1 file = {:.2} KB ({:.3} MB) | 40 raw files = {:.2} MB",
        avg_png / 1024.0,
        avg_png / (1024.0 * 1024.0),
        mb(total_raw_png)
    );

    let scene_dir = temp_root.join(match style {
        BackgroundStyle::SmoothGradient => "scene_a",
        BackgroundStyle::TexturedPhotoLike => "scene_b",
    });
    fs::create_dir_all(&scene_dir).unwrap();

    let res_png = bench_repo(
        &scene_dir,
        gpd_bin,
        self_exe,
        path_env,
        "Standard PNG",
        RepoFilter::None,
        &commits,
        false,
    );
    let res_png0_none = bench_repo(
        &scene_dir,
        gpd_bin,
        self_exe,
        path_env,
        "PNG0 (Filter=None)",
        RepoFilter::Png0(Png0Filter::None),
        &commits,
        true,
    );
    let res_png0_sub = bench_repo(
        &scene_dir,
        gpd_bin,
        self_exe,
        path_env,
        "PNG0 (Filter=Sub)",
        RepoFilter::Png0(Png0Filter::Sub),
        &commits,
        true,
    );
    let res_gpd1 = bench_repo(
        &scene_dir,
        gpd_bin,
        self_exe,
        path_env,
        "GPD1 (v1 Text)",
        RepoFilter::Gpd("v1"),
        &commits,
        false,
    );
    let res_gpd2 = bench_repo(
        &scene_dir,
        gpd_bin,
        self_exe,
        path_env,
        "GPD2 (v2 Binary)",
        RepoFilter::Gpd("v2"),
        &commits,
        true,
    );

    println!(
        "\n{:<20} | {:>12} | {:>12} | {:>14} | {:>10} | {:>10} | {:>9}",
        "Repository",
        "Pre-GC (MB)",
        "git gc (MB)",
        "gc --agg (MB)",
        "vs 1x (gc)",
        "vs 1x(agg)",
        "40c Time"
    );
    println!(
        "{:-<20}-+-{:-<12}-+-{:-<12}-+-{:-<14}-+-{:-<10}-+-{:-<10}-+-{:-<9}",
        "", "", "", "", "", "", ""
    );

    for r in [&res_png, &res_png0_none, &res_png0_sub, &res_gpd1, &res_gpd2] {
        let ratio_gc = (r.gc_bytes as f64) / avg_png;
        let ratio_agg = (r.gc_agg_bytes as f64) / avg_png;
        println!(
            "{:<20} | {:>12.2} | {:>12.2} | {:>14.2} | {:>9.2}x | {:>9.2}x | {:>8.2}s",
            r.label,
            mb(r.loose_bytes),
            mb(r.gc_bytes),
            mb(r.gc_agg_bytes),
            ratio_gc,
            ratio_agg,
            r.commit_secs
        );
    }
}

fn main() {
    if maybe_run_internal_png0_filter() {
        return;
    }

    self_validate_png0_writer();
    println!("Self-validation passed: PNG level=0 (Filter=None & Filter=Sub) decoded 100% bit-exact via `png` crate.");

    let self_exe = std::env::current_exe().unwrap();
    let gpd_bin = find_release_gpd_bin();
    let bin_dir = gpd_bin.parent().unwrap();
    let old_path = std::env::var("PATH").unwrap_or_default();
    let path_env = format!("{}:{old_path}", bin_dir.display());

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("gpd_40_bench_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&temp_root).unwrap();

    run_scene_benchmark(
        "Scene A: Smooth UI & Gradient Poster (1920x1080, 40 Commits)",
        BackgroundStyle::SmoothGradient,
        &temp_root,
        &gpd_bin,
        &self_exe,
        &path_env,
    );
    run_scene_benchmark(
        "Scene B: Textured / Photo-Like Poster (1920x1080, 40 Commits)",
        BackgroundStyle::TexturedPhotoLike,
        &temp_root,
        &gpd_bin,
        &self_exe,
        &path_env,
    );

    let _ = fs::remove_dir_all(&temp_root);
}
