use std::fmt;
use std::path::Path;
use std::str::FromStr;

use rayon::prelude::*;

use crate::codecs::{
    DetectedInput, ImageFormat, RgbaImage, checked_rgba_len, decode_image, detect_input_kind,
    max_image_bytes,
};
use crate::decode::decode_gpd_to_rgba8;
use crate::format::GpdError;
use crate::gpd2::decode_gpd2_to_rgba8;

const KIND_UNCHANGED: u8 = 0;
const KIND_CHANGED: u8 = 1;
const KIND_ADDED: u8 = 2;
const KIND_REMOVED: u8 = 3;

const COLOR_OVERLAY_CHANGED: [u8; 4] = [0xFF, 0x00, 0x6E, 0xFF]; // #FF006E
const COLOR_ADDED: [u8; 4] = [0x00, 0xD2, 0x6A, 0xFF]; // #00D26A
const COLOR_REMOVED: [u8; 4] = [0xFF, 0x3B, 0x30, 0xFF]; // #FF3B30
const COLOR_HEATMAP_BG: [u8; 4] = [0x18, 0x18, 0x1B, 0xFF]; // #18181B
const COLOR_SEPARATOR: [u8; 4] = [0x3F, 0x3F, 0x46, 0xFF]; // #3F3F46
const COLOR_EMPTY_PAD: [u8; 4] = [0x11, 0x11, 0x14, 0xFF]; // #111114

/// Visual diff rendering style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffStyle {
    #[default]
    Overlay,
    Heatmap,
    SideBySide,
}

impl fmt::Display for DiffStyle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiffStyle::Overlay => f.write_str("overlay"),
            DiffStyle::Heatmap => f.write_str("heatmap"),
            DiffStyle::SideBySide => f.write_str("side-by-side"),
        }
    }
}

impl FromStr for DiffStyle {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "overlay" => Ok(DiffStyle::Overlay),
            "heatmap" => Ok(DiffStyle::Heatmap),
            "side-by-side" | "side_by_side" | "sbs" => Ok(DiffStyle::SideBySide),
            _ => Err(format!(
                "unsupported diff style `{s}` (expected: overlay, heatmap, side-by-side)"
            )),
        }
    }
}

/// Inclusive pixel bounding box of all changed/added/removed pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundingBox {
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
}

impl BoundingBox {
    pub fn width(&self) -> u32 {
        self.max_x - self.min_x + 1
    }

    pub fn height(&self) -> u32 {
        self.max_y - self.min_y + 1
    }
}

/// Summary statistics for a pixel-level image diff.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffStats {
    pub old_dims: (u32, u32),
    pub new_dims: (u32, u32),
    pub union_dims: (u32, u32),
    pub total_pixels: u64,
    pub changed_pixels: u64,
    pub changed_percent: f64,
    pub changed_tiles: u32,
    pub total_tiles: u32,
    pub max_channel_delta: u8,
    pub mean_abs_error: f64,
    pub bounding_box: Option<BoundingBox>,
}

/// Full diff result containing summary statistics and per-pixel diff maps on the union canvas.
#[derive(Debug, Clone)]
pub struct DiffOutput {
    pub stats: DiffStats,
    /// Per-pixel change kind (`0`=unchanged, `1`=changed, `2`=added, `3`=removed).
    kind: Vec<u8>,
    /// Per-pixel maximum channel delta (`0..=255`; `255` for added/removed).
    delta: Vec<u8>,
}

/// Load any image supported by `gpd` (`GPD1`, `GPD2`, `PNG`, `QOI`, `TGA`, `BMP`) into [`RgbaImage`].
///
/// Auto-detects `GPD2`, `GPD 1.0\n`, `PNG`, `QOI`, and `BMP` by magic bytes first,
/// falling back to `format_hint` (e.g. `.tga` extension).
pub fn load_any_image(bytes: &[u8], format_hint: Option<ImageFormat>) -> Result<RgbaImage, GpdError> {
    match detect_input_kind(bytes) {
        Some(DetectedInput::Gpd2) => {
            let (width, height, rgba) = decode_gpd2_to_rgba8(bytes)?;
            return Ok(RgbaImage {
                width,
                height,
                rgba,
            });
        }
        Some(DetectedInput::Gpd1Crlf) => {
            return Err(GpdError::CarriageReturnFound { line: 1 });
        }
        Some(DetectedInput::Gpd1) => {
            let (width, height, rgba) = decode_gpd_to_rgba8(bytes)?;
            return Ok(RgbaImage {
                width,
                height,
                rgba,
            });
        }
        _ => {}
    }

    let (img, _) = decode_image(bytes, format_hint)?;
    Ok(img)
}

/// Convenience helper to load an image file from disk using its extension as fallback hint.
pub fn load_any_image_file(path: &Path, hint_override: Option<ImageFormat>) -> Result<RgbaImage, GpdError> {
    let bytes = std::fs::read(path)?;
    let hint = hint_override.or_else(|| ImageFormat::from_path(path));
    load_any_image(&bytes, hint)
}

#[derive(Default)]
struct StripAcc {
    changed_pixels: u64,
    changed_tiles: u32,
    max_delta: u8,
    sum_abs_diff: u64,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    has_change: bool,
}

impl StripAcc {
    fn new() -> Self {
        Self {
            min_x: u32::MAX,
            min_y: u32::MAX,
            ..Default::default()
        }
    }

    #[inline]
    fn record_change(&mut self, x: u32, y: u32) {
        self.changed_pixels += 1;
        if !self.has_change {
            self.has_change = true;
            self.min_x = x;
            self.max_x = x;
            self.min_y = y;
            self.max_y = y;
        } else {
            self.min_x = self.min_x.min(x);
            self.max_x = self.max_x.max(x);
            self.min_y = self.min_y.min(y);
            self.max_y = self.max_y.max(y);
        }
    }
}

fn finalize_diff_stats(
    old_dims: (u32, u32),
    new_dims: (u32, u32),
    union_dims: (u32, u32),
    total_pixels: u64,
    total_tiles: u32,
    strip_accs: Vec<StripAcc>,
) -> DiffStats {
    let mut changed_pixels = 0u64;
    let mut changed_tiles = 0u32;
    let mut max_channel_delta = 0u8;
    let mut total_abs_diff = 0u64;
    let mut bbox: Option<BoundingBox> = None;

    for s in strip_accs {
        changed_pixels += s.changed_pixels;
        changed_tiles += s.changed_tiles;
        max_channel_delta = max_channel_delta.max(s.max_delta);
        total_abs_diff += s.sum_abs_diff;
        if s.has_change {
            bbox = Some(match bbox {
                None => BoundingBox {
                    min_x: s.min_x,
                    min_y: s.min_y,
                    max_x: s.max_x,
                    max_y: s.max_y,
                },
                Some(b) => BoundingBox {
                    min_x: b.min_x.min(s.min_x),
                    min_y: b.min_y.min(s.min_y),
                    max_x: b.max_x.max(s.max_x),
                    max_y: b.max_y.max(s.max_y),
                },
            });
        }
    }

    let changed_percent = if total_pixels == 0 {
        0.0
    } else {
        (changed_pixels as f64) * 100.0 / (total_pixels as f64)
    };
    let mean_abs_error = if total_pixels == 0 {
        0.0
    } else {
        (total_abs_diff as f64) / ((total_pixels as f64) * 4.0)
    };

    DiffStats {
        old_dims,
        new_dims,
        union_dims,
        total_pixels,
        changed_pixels,
        changed_percent,
        changed_tiles,
        total_tiles,
        max_channel_delta,
        mean_abs_error,
        bounding_box: bbox,
    }
}

/// Compute only pixel-level diff statistics in parallel without allocating per-pixel diff maps.
///
/// Ideal for `--quiet --exit-code` or `--ansi never` without `-o` (avoids 4 MB map allocations on 1080p).
pub fn compute_diff_stats(
    old: &RgbaImage,
    new: &RgbaImage,
    threshold: u8,
) -> Result<DiffStats, GpdError> {
    compute_diff_stats_with_limit(old, new, threshold, max_image_bytes())
}

/// Compute only pixel-level diff statistics enforcing an explicit memory cap (`max_bytes`).
pub fn compute_diff_stats_with_limit(
    old: &RgbaImage,
    new: &RgbaImage,
    threshold: u8,
    max_bytes: usize,
) -> Result<DiffStats, GpdError> {
    old.validate(max_bytes)?;
    new.validate(max_bytes)?;

    let old_w = old.width;
    let old_h = old.height;
    let new_w = new.width;
    let new_h = new.height;

    let union_w = old_w.max(new_w);
    let union_h = old_h.max(new_h);
    let _ = checked_rgba_len(union_w, union_h, max_bytes)?;

    let uw = union_w as usize;
    let uh = union_h as usize;
    let total_pixels = (uw as u64) * (uh as u64);

    let tiles_x = union_w.div_ceil(64) as usize;
    let tiles_y = union_h.div_ceil(64) as usize;
    let total_tiles = (tiles_x * tiles_y) as u32;

    let old_px_all = old.rgba.as_chunks::<4>().0;
    let new_px_all = new.rgba.as_chunks::<4>().0;
    let ow = old_w as usize;
    let oh = old_h as usize;
    let nw = new_w as usize;
    let nh = new_h as usize;

    let process_strip = |ty: usize| -> StripAcc {
        let y0 = ty * 64;
        let th = (uh - y0).min(64);
        let mut acc = StripAcc::new();
        let mut tile_changed = vec![false; tiles_x];

        for ly in 0..th {
            let y = y0 + ly;
            let in_old_y = y < oh;
            let in_new_y = y < nh;

            if in_old_y && in_new_y {
                let old_row = &old_px_all[y * ow..(y + 1) * ow];
                let new_row = &new_px_all[y * nw..(y + 1) * nw];
                let overlap_w = ow.min(nw);

                for x in 0..overlap_w {
                    let op = old_row[x];
                    let np = new_row[x];
                    if op == np {
                        continue;
                    }
                    let dr = op[0].abs_diff(np[0]);
                    let dg = op[1].abs_diff(np[1]);
                    let db = op[2].abs_diff(np[2]);
                    let da = op[3].abs_diff(np[3]);
                    let dmax = dr.max(dg).max(db).max(da);
                    acc.sum_abs_diff += (dr as u64) + (dg as u64) + (db as u64) + (da as u64);
                    if dmax > acc.max_delta {
                        acc.max_delta = dmax;
                    }
                    if dmax > threshold {
                        tile_changed[x >> 6] = true;
                        acc.record_change(x as u32, y as u32);
                    }
                }

                let extra_start = overlap_w;
                let extra_end = ow.max(nw);
                for x in extra_start..extra_end {
                    tile_changed[x >> 6] = true;
                    acc.sum_abs_diff += 255 * 4;
                    acc.max_delta = 255;
                    acc.record_change(x as u32, y as u32);
                }
            } else if in_new_y {
                for x in 0..nw {
                    tile_changed[x >> 6] = true;
                    acc.sum_abs_diff += 255 * 4;
                    acc.max_delta = 255;
                    acc.record_change(x as u32, y as u32);
                }
            } else if in_old_y {
                for x in 0..ow {
                    tile_changed[x >> 6] = true;
                    acc.sum_abs_diff += 255 * 4;
                    acc.max_delta = 255;
                    acc.record_change(x as u32, y as u32);
                }
            }
        }

        acc.changed_tiles = tile_changed.iter().filter(|&&c| c).count() as u32;
        acc
    };

    let strip_accs: Vec<StripAcc> = if total_pixels < 16_384 || tiles_y < 2 {
        (0..tiles_y).map(process_strip).collect()
    } else {
        (0..tiles_y).into_par_iter().map(process_strip).collect()
    };

    Ok(finalize_diff_stats(
        (old_w, old_h),
        (new_w, new_h),
        (union_w, union_h),
        total_pixels,
        total_tiles,
        strip_accs,
    ))
}

/// Compute pixel-level diff statistics and change maps in parallel across 64-row tile strips.
///
/// Validates both input buffers and the union canvas against the configured memory cap.
pub fn compute_diff(
    old: &RgbaImage,
    new: &RgbaImage,
    threshold: u8,
) -> Result<DiffOutput, GpdError> {
    compute_diff_with_limit(old, new, threshold, max_image_bytes())
}

/// Compute pixel-level diff statistics and change maps enforcing an explicit memory cap (`max_bytes`).
pub fn compute_diff_with_limit(
    old: &RgbaImage,
    new: &RgbaImage,
    threshold: u8,
    max_bytes: usize,
) -> Result<DiffOutput, GpdError> {
    old.validate(max_bytes)?;
    new.validate(max_bytes)?;

    let old_w = old.width;
    let old_h = old.height;
    let new_w = new.width;
    let new_h = new.height;

    let union_w = old_w.max(new_w);
    let union_h = old_h.max(new_h);
    let _ = checked_rgba_len(union_w, union_h, max_bytes)?;

    let uw = union_w as usize;
    let uh = union_h as usize;
    let total_pixels = (uw as u64) * (uh as u64);

    let tiles_x = union_w.div_ceil(64) as usize;
    let tiles_y = union_h.div_ceil(64) as usize;
    let total_tiles = (tiles_x * tiles_y) as u32;

    let mut kind = vec![KIND_UNCHANGED; uw * uh];
    let mut delta = vec![0u8; uw * uh];

    let strip_pixels = uw * 64;
    let old_px_all = old.rgba.as_chunks::<4>().0;
    let new_px_all = new.rgba.as_chunks::<4>().0;
    let ow = old_w as usize;
    let oh = old_h as usize;
    let nw = new_w as usize;
    let nh = new_h as usize;

    let process_strip = |(ty, (k_strip, d_strip)): (usize, (&mut [u8], &mut [u8]))| -> StripAcc {
        let y0 = ty * 64;
        let th = (uh - y0).min(64);
        let mut acc = StripAcc::new();
        let mut tile_changed = vec![false; tiles_x];

        for ly in 0..th {
            let y = y0 + ly;
            let k_row = &mut k_strip[ly * uw..(ly + 1) * uw];
            let d_row = &mut d_strip[ly * uw..(ly + 1) * uw];

            let in_old_y = y < oh;
            let in_new_y = y < nh;

            if in_old_y && in_new_y {
                let old_row = &old_px_all[y * ow..(y + 1) * ow];
                let new_row = &new_px_all[y * nw..(y + 1) * nw];
                let overlap_w = ow.min(nw);

                for x in 0..overlap_w {
                    let op = old_row[x];
                    let np = new_row[x];
                    if op == np {
                        continue;
                    }
                    let dr = op[0].abs_diff(np[0]);
                    let dg = op[1].abs_diff(np[1]);
                    let db = op[2].abs_diff(np[2]);
                    let da = op[3].abs_diff(np[3]);
                    let dmax = dr.max(dg).max(db).max(da);
                    acc.sum_abs_diff += (dr as u64) + (dg as u64) + (db as u64) + (da as u64);
                    if dmax > acc.max_delta {
                        acc.max_delta = dmax;
                    }
                    if dmax > threshold {
                        k_row[x] = KIND_CHANGED;
                        d_row[x] = dmax;
                        tile_changed[x >> 6] = true;
                        acc.record_change(x as u32, y as u32);
                    }
                }

                if nw > ow {
                    for x in ow..nw {
                        k_row[x] = KIND_ADDED;
                        d_row[x] = 255;
                        tile_changed[x >> 6] = true;
                        acc.sum_abs_diff += 255 * 4;
                        acc.max_delta = 255;
                        acc.record_change(x as u32, y as u32);
                    }
                } else if ow > nw {
                    for x in nw..ow {
                        k_row[x] = KIND_REMOVED;
                        d_row[x] = 255;
                        tile_changed[x >> 6] = true;
                        acc.sum_abs_diff += 255 * 4;
                        acc.max_delta = 255;
                        acc.record_change(x as u32, y as u32);
                    }
                }
            } else if in_new_y {
                for x in 0..nw {
                    k_row[x] = KIND_ADDED;
                    d_row[x] = 255;
                    tile_changed[x >> 6] = true;
                    acc.sum_abs_diff += 255 * 4;
                    acc.max_delta = 255;
                    acc.record_change(x as u32, y as u32);
                }
            } else if in_old_y {
                for x in 0..ow {
                    k_row[x] = KIND_REMOVED;
                    d_row[x] = 255;
                    tile_changed[x >> 6] = true;
                    acc.sum_abs_diff += 255 * 4;
                    acc.max_delta = 255;
                    acc.record_change(x as u32, y as u32);
                }
            }
        }

        acc.changed_tiles = tile_changed.iter().filter(|&&c| c).count() as u32;
        acc
    };

    let strip_accs: Vec<StripAcc> = if total_pixels < 16_384 || tiles_y < 2 {
        kind.chunks_mut(strip_pixels)
            .zip(delta.chunks_mut(strip_pixels))
            .enumerate()
            .map(process_strip)
            .collect()
    } else {
        kind.par_chunks_mut(strip_pixels)
            .zip(delta.par_chunks_mut(strip_pixels))
            .enumerate()
            .map(process_strip)
            .collect()
    };

    let stats = finalize_diff_stats(
        (old_w, old_h),
        (new_w, new_h),
        (union_w, union_h),
        total_pixels,
        total_tiles,
        strip_accs,
    );

    Ok(DiffOutput { stats, kind, delta })
}

#[inline(always)]
fn dim_background_pixel(px: [u8; 4], x: usize, y: usize) -> [u8; 4] {
    let luma = ((77 * (px[0] as u32) + 150 * (px[1] as u32) + 29 * (px[2] as u32)) >> 8) as u8;
    let dim = ((luma as u32 * 30) / 100) as u8;
    if px[3] == 255 {
        [dim, dim, dim, 255]
    } else {
        let chk: u8 = if ((x >> 3) ^ (y >> 3)) & 1 == 0 {
            20
        } else {
            30
        };
        let a = px[3] as u32;
        let inv = 255 - a;
        let v = (((dim as u32) * a + (chk as u32) * inv + 127) / 255) as u8;
        [v, v, v, 255]
    }
}

#[inline(always)]
fn lerp_u8(a: u8, b: u8, num: u32, den: u32) -> u8 {
    (((a as u32) * (den - num) + (b as u32) * num + den / 2) / den) as u8
}

/// 4-stop heatmap color ramp: `#00B4D8` -> `#2EC4B6` -> `#FFD166` -> `#FF0054`.
#[inline(always)]
pub fn heatmap_color(delta: u8) -> [u8; 4] {
    if delta == 0 {
        return COLOR_HEATMAP_BG;
    }
    let d = delta as u32;
    if d <= 85 {
        [
            lerp_u8(0x00, 0x2E, d, 85),
            lerp_u8(0xB4, 0xC4, d, 85),
            lerp_u8(0xD8, 0xB6, d, 85),
            255,
        ]
    } else if d <= 170 {
        let t = d - 85;
        [
            lerp_u8(0x2E, 0xFF, t, 85),
            lerp_u8(0xC4, 0xD1, t, 85),
            lerp_u8(0xB6, 0x66, t, 85),
            255,
        ]
    } else {
        let t = d - 170;
        [
            lerp_u8(0xFF, 0xFF, t, 85),
            lerp_u8(0xD1, 0x00, t, 85),
            lerp_u8(0x66, 0x54, t, 85),
            255,
        ]
    }
}

fn render_overlay_or_heatmap(
    old: &RgbaImage,
    new: &RgbaImage,
    diff: &DiffOutput,
    heatmap: bool,
) -> RgbaImage {
    let (union_w, union_h) = diff.stats.union_dims;
    let uw = union_w as usize;
    let uh = union_h as usize;
    let ow = old.width as usize;
    let oh = old.height as usize;
    let nw = new.width as usize;
    let nh = new.height as usize;

    let old_px = old.rgba.as_chunks::<4>().0;
    let new_px = new.rgba.as_chunks::<4>().0;

    let mut out = vec![0u8; uw * uh * 4];

    let render_row = |(y, out_row_bytes): (usize, &mut [u8])| {
        let dst = out_row_bytes.as_chunks_mut::<4>().0;
        let k_row = &diff.kind[y * uw..(y + 1) * uw];
        let d_row = &diff.delta[y * uw..(y + 1) * uw];
        let in_new_y = y < nh;
        let in_old_y = y < oh;

        for x in 0..uw {
            dst[x] = match k_row[x] {
                KIND_CHANGED => {
                    if heatmap {
                        heatmap_color(d_row[x])
                    } else {
                        COLOR_OVERLAY_CHANGED
                    }
                }
                KIND_ADDED => COLOR_ADDED,
                KIND_REMOVED => COLOR_REMOVED,
                _ => {
                    if heatmap {
                        COLOR_HEATMAP_BG
                    } else if in_new_y && x < nw {
                        dim_background_pixel(new_px[y * nw + x], x, y)
                    } else if in_old_y && x < ow {
                        dim_background_pixel(old_px[y * ow + x], x, y)
                    } else {
                        COLOR_EMPTY_PAD
                    }
                }
            };
        }
    };

    if uw * uh < 16_384 || uh < 4 {
        out.chunks_exact_mut(uw * 4).enumerate().for_each(render_row);
    } else {
        out.par_chunks_exact_mut(uw * 4)
            .enumerate()
            .for_each(render_row);
    }

    RgbaImage {
        width: union_w,
        height: union_h,
        rgba: out,
    }
}

/// Render a visual diff image in `Overlay`, `Heatmap`, or `SideBySide` style.
///
/// Validates all input buffers and output canvas dimensions against the configured memory cap.
pub fn render_diff_image(
    old: &RgbaImage,
    new: &RgbaImage,
    diff: &DiffOutput,
    style: DiffStyle,
) -> Result<RgbaImage, GpdError> {
    render_diff_image_with_limit(old, new, diff, style, max_image_bytes())
}

/// Render a visual diff image enforcing an explicit memory cap (`max_bytes`).
pub fn render_diff_image_with_limit(
    old: &RgbaImage,
    new: &RgbaImage,
    diff: &DiffOutput,
    style: DiffStyle,
    max_bytes: usize,
) -> Result<RgbaImage, GpdError> {
    old.validate(max_bytes)?;
    new.validate(max_bytes)?;

    let (union_w, union_h) = diff.stats.union_dims;
    let union_rgba_len = checked_rgba_len(union_w, union_h, max_bytes)?;
    let expected_map_len = union_rgba_len / 4;
    if diff.stats.old_dims != (old.width, old.height)
        || diff.stats.new_dims != (new.width, new.height)
        || diff.kind.len() != expected_map_len
        || diff.delta.len() != expected_map_len
    {
        return Err(GpdError::BufferLengthMismatch {
            expected: expected_map_len,
            actual: diff.kind.len(),
        });
    }

    match style {
        DiffStyle::Overlay => Ok(render_overlay_or_heatmap(old, new, diff, false)),
        DiffStyle::Heatmap => Ok(render_overlay_or_heatmap(old, new, diff, true)),
        DiffStyle::SideBySide => {
            let total_w_u32 = old
                .width
                .checked_add(union_w)
                .and_then(|v| v.checked_add(new.width))
                .and_then(|v| v.checked_add(4))
                .ok_or(GpdError::DimensionsOverflow {
                    width: u32::MAX,
                    height: union_h,
                })?;
            let total_bytes = checked_rgba_len(total_w_u32, union_h, max_bytes)?;

            let overlay = render_overlay_or_heatmap(old, new, diff, false);
            let ow = old.width as usize;
            let oh = old.height as usize;
            let uw = overlay.width as usize;
            let uh = overlay.height as usize;
            let nw = new.width as usize;
            let nh = new.height as usize;

            let total_w = total_w_u32 as usize;
            let mut out = vec![0u8; total_bytes];
            let old_px = old.rgba.as_chunks::<4>().0;
            let ov_px = overlay.rgba.as_chunks::<4>().0;
            let new_px = new.rgba.as_chunks::<4>().0;

            let render_sbs_row = |(y, row_bytes): (usize, &mut [u8])| {
                let dst = row_bytes.as_chunks_mut::<4>().0;
                // Left panel: Old
                if y < oh {
                    dst[0..ow].copy_from_slice(&old_px[y * ow..(y + 1) * ow]);
                } else {
                    dst[0..ow].fill(COLOR_EMPTY_PAD);
                }
                // Separator 1
                dst[ow] = COLOR_SEPARATOR;
                dst[ow + 1] = COLOR_SEPARATOR;
                // Center panel: Overlay Diff
                let c_start = ow + 2;
                dst[c_start..c_start + uw].copy_from_slice(&ov_px[y * uw..(y + 1) * uw]);
                // Separator 2
                let s2 = c_start + uw;
                dst[s2] = COLOR_SEPARATOR;
                dst[s2 + 1] = COLOR_SEPARATOR;
                // Right panel: New
                let r_start = s2 + 2;
                if y < nh {
                    dst[r_start..r_start + nw].copy_from_slice(&new_px[y * nw..(y + 1) * nw]);
                } else {
                    dst[r_start..r_start + nw].fill(COLOR_EMPTY_PAD);
                }
            };

            if total_w * uh < 16_384 || uh < 4 {
                out.chunks_exact_mut(total_w * 4)
                    .enumerate()
                    .for_each(render_sbs_row);
            } else {
                out.par_chunks_exact_mut(total_w * 4)
                    .enumerate()
                    .for_each(render_sbs_row);
            }

            Ok(RgbaImage {
                width: total_w_u32,
                height: union_h,
                rgba: out,
            })
        }
    }
}

fn push_ansi_half_block_row(
    out: &mut String,
    top_row: &[[u8; 3]],
    bot_row: &[[u8; 3]],
    itoa_buf: &mut itoa::Buffer,
) {
    for (t, b) in top_row.iter().zip(bot_row.iter()) {
        out.push_str("\x1b[38;2;");
        out.push_str(itoa_buf.format(t[0]));
        out.push(';');
        out.push_str(itoa_buf.format(t[1]));
        out.push(';');
        out.push_str(itoa_buf.format(t[2]));
        out.push_str(";48;2;");
        out.push_str(itoa_buf.format(b[0]));
        out.push(';');
        out.push_str(itoa_buf.format(b[1]));
        out.push(';');
        out.push_str(itoa_buf.format(b[2]));
        out.push_str("m\u{2580}");
    }
    out.push_str("\x1b[0m\n");
}

fn compute_preview_dims(src_w: usize, src_h: usize, cols: u32, max_rows: u32) -> (usize, usize) {
    let clamped_cols = cols.max(16) as usize;
    let max_px_h = (max_rows.max(4) as usize) * 2;
    let mut out_w = clamped_cols.min(src_w).max(1);
    let mut out_h = ((out_w as u64 * src_h as u64).div_ceil(src_w.max(1) as u64)).max(2) as usize;
    if out_h > max_px_h {
        out_h = max_px_h;
        out_w = ((out_h as u64 * src_w as u64).div_ceil(src_h.max(1) as u64))
            .clamp(1, clamped_cols as u64) as usize;
    }
    if !out_h.is_multiple_of(2) {
        out_h = (out_h + 1).min(max_px_h);
    }
    (out_w, out_h.max(2))
}

/// Render a Change-Preserving ANSI Truecolor preview using Unicode Upper Half Blocks (`▀`).
///
/// Any downsampled block containing even a single changed/added/removed pixel preserves the
/// highlight color of the highest-delta pixel in that block rather than averaging it away.
pub fn render_ansi_preview(
    old: &RgbaImage,
    new: &RgbaImage,
    diff: &DiffOutput,
    style: DiffStyle,
    cols: u32,
    max_rows: u32,
) -> String {
    let (union_w, union_h) = diff.stats.union_dims;
    let uw = union_w as usize;
    let uh = union_h as usize;
    let ow = old.width as usize;
    let oh = old.height as usize;
    let nw = new.width as usize;
    let nh = new.height as usize;
    let Some(union_px) = uw.checked_mul(uh) else {
        return String::new();
    };
    if uw == 0
        || uh == 0
        || diff.kind.len() < union_px
        || diff.delta.len() < union_px
        || old.rgba.len() < ow.saturating_mul(oh).saturating_mul(4)
        || new.rgba.len() < nw.saturating_mul(nh).saturating_mul(4)
    {
        return String::new();
    }

    let old_px = old.rgba.as_chunks::<4>().0;
    let new_px = new.rgba.as_chunks::<4>().0;
    let heatmap = matches!(style, DiffStyle::Heatmap);

    let (out_w, out_h) = compute_preview_dims(uw, uh, cols, max_rows);
    let mut grid = vec![[0u8; 3]; out_w * out_h];

    let render_row = |(oy, row_dst): (usize, &mut [[u8; 3]])| {
        let y0 = (oy * uh) / out_h;
        let y1 = (((oy + 1) * uh) / out_h).max(y0 + 1).min(uh);

        for (ox, cell) in row_dst.iter_mut().enumerate() {
            let x0 = (ox * uw) / out_w;
            let x1 = (((ox + 1) * uw) / out_w).max(x0 + 1).min(uw);

            let mut best_kind = KIND_UNCHANGED;
            let mut best_delta = 0u8;

            for sy in y0..y1 {
                let k_row = &diff.kind[sy * uw..(sy + 1) * uw];
                let d_row = &diff.delta[sy * uw..(sy + 1) * uw];
                for sx in x0..x1 {
                    let k = k_row[sx];
                    if k != KIND_UNCHANGED {
                        let d = d_row[sx];
                        if best_kind == KIND_UNCHANGED || d > best_delta {
                            best_kind = k;
                            best_delta = d;
                        }
                    }
                }
            }

            *cell = if best_kind != KIND_UNCHANGED {
                let c = match best_kind {
                    KIND_CHANGED => {
                        if heatmap {
                            heatmap_color(best_delta)
                        } else {
                            COLOR_OVERLAY_CHANGED
                        }
                    }
                    KIND_ADDED => COLOR_ADDED,
                    KIND_REMOVED => COLOR_REMOVED,
                    _ => COLOR_EMPTY_PAD,
                };
                [c[0], c[1], c[2]]
            } else if heatmap {
                [COLOR_HEATMAP_BG[0], COLOR_HEATMAP_BG[1], COLOR_HEATMAP_BG[2]]
            } else {
                let mut sum_r = 0u64;
                let mut sum_g = 0u64;
                let mut sum_b = 0u64;
                let mut count = 0u64;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let bg = if sy < nh && sx < nw {
                            dim_background_pixel(new_px[sy * nw + sx], sx, sy)
                        } else if sy < oh && sx < ow {
                            dim_background_pixel(old_px[sy * ow + sx], sx, sy)
                        } else {
                            COLOR_EMPTY_PAD
                        };
                        sum_r += bg[0] as u64;
                        sum_g += bg[1] as u64;
                        sum_b += bg[2] as u64;
                        count += 1;
                    }
                }
                [
                    sum_r.checked_div(count).unwrap_or(COLOR_EMPTY_PAD[0] as u64) as u8,
                    sum_g.checked_div(count).unwrap_or(COLOR_EMPTY_PAD[1] as u64) as u8,
                    sum_b.checked_div(count).unwrap_or(COLOR_EMPTY_PAD[2] as u64) as u8,
                ]
            };
        }
    };

    if union_px < 16_384 || out_h < 4 {
        grid.chunks_exact_mut(out_w).enumerate().for_each(render_row);
    } else {
        grid.par_chunks_exact_mut(out_w)
            .enumerate()
            .for_each(render_row);
    }

    let mut out = String::with_capacity((out_h / 2) * (out_w * 32 + 8));
    let mut itoa_buf = itoa::Buffer::new();
    for pair in grid.chunks_exact(out_w * 2) {
        let (top, bot) = pair.split_at(out_w);
        push_ansi_half_block_row(&mut out, top, bot, &mut itoa_buf);
    }
    out
}

/// Render an ANSI Truecolor preview for a single image (used for Added files in `gpd git-diff`).
pub fn render_single_ansi_preview(img: &RgbaImage, cols: u32, max_rows: u32) -> String {
    let sw = img.width as usize;
    let sh = img.height as usize;
    let Some(total_px) = sw.checked_mul(sh) else {
        return String::new();
    };
    if sw == 0 || sh == 0 || img.rgba.len() < total_px.saturating_mul(4) {
        return String::new();
    }

    let pixels = img.rgba.as_chunks::<4>().0;
    let (out_w, out_h) = compute_preview_dims(sw, sh, cols, max_rows);
    let mut grid = vec![[0u8; 3]; out_w * out_h];

    let render_row = |(oy, row_dst): (usize, &mut [[u8; 3]])| {
        let y0 = (oy * sh) / out_h;
        let y1 = (((oy + 1) * sh) / out_h).max(y0 + 1).min(sh);
        for (ox, cell) in row_dst.iter_mut().enumerate() {
            let x0 = (ox * sw) / out_w;
            let x1 = (((ox + 1) * sw) / out_w).max(x0 + 1).min(sw);

            let mut sum_r = 0u64;
            let mut sum_g = 0u64;
            let mut sum_b = 0u64;
            let mut count = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let px = pixels[sy * sw + sx];
                    let (r, g, b) = if px[3] == 255 {
                        (px[0], px[1], px[2])
                    } else {
                        let chk: u32 = if ((sx >> 3) ^ (sy >> 3)) & 1 == 0 {
                            28
                        } else {
                            42
                        };
                        let a = px[3] as u32;
                        let inv = 255 - a;
                        (
                            (((px[0] as u32) * a + chk * inv + 127) / 255) as u8,
                            (((px[1] as u32) * a + chk * inv + 127) / 255) as u8,
                            (((px[2] as u32) * a + chk * inv + 127) / 255) as u8,
                        )
                    };
                    sum_r += r as u64;
                    sum_g += g as u64;
                    sum_b += b as u64;
                    count += 1;
                }
            }
            *cell = [
                sum_r.checked_div(count).unwrap_or(0) as u8,
                sum_g.checked_div(count).unwrap_or(0) as u8,
                sum_b.checked_div(count).unwrap_or(0) as u8,
            ];
        }
    };

    if total_px < 16_384 || out_h < 4 {
        grid.chunks_exact_mut(out_w).enumerate().for_each(render_row);
    } else {
        grid.par_chunks_exact_mut(out_w)
            .enumerate()
            .for_each(render_row);
    }

    let mut out = String::with_capacity((out_h / 2) * (out_w * 32 + 8));
    let mut itoa_buf = itoa::Buffer::new();
    for pair in grid.chunks_exact(out_w * 2) {
        let (top, bot) = pair.split_at(out_w);
        push_ansi_half_block_row(&mut out, top, bot, &mut itoa_buf);
    }
    out
}

/// Format a human-readable diff summary block.
pub fn format_diff_stats(stats: &DiffStats) -> String {
    let mut s = String::new();
    if stats.old_dims == stats.new_dims {
        s.push_str(&format!(
            "Dimensions: {}x{}\n",
            stats.old_dims.0, stats.old_dims.1
        ));
    } else {
        s.push_str(&format!(
            "Dimensions: {}x{} -> {}x{} (union {}x{})\n",
            stats.old_dims.0,
            stats.old_dims.1,
            stats.new_dims.0,
            stats.new_dims.1,
            stats.union_dims.0,
            stats.union_dims.1
        ));
    }

    s.push_str(&format!(
        "Changed:    {} / {} px ({:.4}%) | Tiles (64x64): {} / {}\n",
        stats.changed_pixels,
        stats.total_pixels,
        stats.changed_percent,
        stats.changed_tiles,
        stats.total_tiles
    ));

    s.push_str(&format!(
        "Delta:      max={} | MAE={:.4}\n",
        stats.max_channel_delta, stats.mean_abs_error
    ));

    match stats.bounding_box {
        Some(bb) => s.push_str(&format!(
            "Region:     x={}..={} y={}..={} ({}x{})\n",
            bb.min_x,
            bb.max_x,
            bb.min_y,
            bb.max_y,
            bb.width(),
            bb.height()
        )),
        None => s.push_str("Region:     identical (no changes)\n"),
    }

    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_img(w: u32, h: u32, px: [u8; 4]) -> RgbaImage {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        rgba.as_chunks_mut::<4>().0.fill(px);
        RgbaImage {
            width: w,
            height: h,
            rgba,
        }
    }

    #[test]
    fn identical_images_report_zero_changes() {
        let a = solid_img(128, 64, [100, 150, 200, 255]);
        let diff = compute_diff(&a, &a, 0).unwrap();
        let stats_only = compute_diff_stats(&a, &a, 0).unwrap();
        assert_eq!(diff.stats, stats_only);
        assert_eq!(diff.stats.changed_pixels, 0);
        assert_eq!(diff.stats.changed_tiles, 0);
        assert_eq!(diff.stats.total_tiles, 2);
        assert_eq!(diff.stats.max_channel_delta, 0);
        assert_eq!(diff.stats.mean_abs_error, 0.0);
        assert_eq!(diff.stats.bounding_box, None);
    }

    #[test]
    fn single_pixel_change_and_change_preserving_ansi_from_1000x1000() {
        let a = solid_img(1000, 1000, [40, 40, 40, 255]);
        let mut b = a.clone();
        // Change a single pixel at (513, 277) with delta 200 on R
        let off = (277 * 1000 + 513) * 4;
        b.rgba[off..off + 4].copy_from_slice(&[240, 40, 40, 255]);

        let diff = compute_diff(&a, &b, 0).unwrap();
        let stats_only = compute_diff_stats(&a, &b, 0).unwrap();
        assert_eq!(diff.stats, stats_only);
        assert_eq!(diff.stats.changed_pixels, 1);
        assert_eq!(diff.stats.changed_tiles, 1);
        assert_eq!(diff.stats.max_channel_delta, 200);
        assert_eq!(
            diff.stats.bounding_box,
            Some(BoundingBox {
                min_x: 513,
                min_y: 277,
                max_x: 513,
                max_y: 277,
            })
        );
        assert!(format_diff_stats(&diff.stats).contains("x=513..=513 y=277..=277"));

        // Downsampled to 40 cols must STILL preserve bright magenta #FF006E (255;0;110)!
        let ansi = render_ansi_preview(&a, &b, &diff, DiffStyle::Overlay, 40, 20);
        assert!(
            ansi.contains("255;0;110"),
            "change-preserving ANSI preview lost single-pixel #FF006E highlight!"
        );
        assert!(ansi.contains('\u{2580}'));
    }

    #[test]
    fn threshold_filters_small_deltas() {
        let a = solid_img(16, 16, [100, 100, 100, 255]);
        let mut b = a.clone();
        b.rgba[0..4].copy_from_slice(&[104, 100, 100, 255]); // delta = 4
        b.rgba[4..8].copy_from_slice(&[110, 100, 100, 255]); // delta = 10

        let diff_t0 = compute_diff(&a, &b, 0).unwrap();
        assert_eq!(diff_t0.stats.changed_pixels, 2);

        let diff_t5 = compute_diff(&a, &b, 5).unwrap();
        assert_eq!(diff_t5.stats.changed_pixels, 1);
        assert_eq!(
            diff_t5.stats.bounding_box,
            Some(BoundingBox {
                min_x: 1,
                min_y: 0,
                max_x: 1,
                max_y: 0
            })
        );

        let diff_t10 = compute_diff(&a, &b, 10).unwrap();
        assert_eq!(diff_t10.stats.changed_pixels, 0);
        assert_eq!(diff_t10.stats.bounding_box, None);
    }

    #[test]
    fn differing_dimensions_added_and_removed_and_all_three_styles() {
        let old = solid_img(4, 2, [100, 100, 100, 255]);
        let mut new = solid_img(2, 4, [100, 100, 100, 255]);
        let off = (2 + 1) * 4;
        new.rgba[off..off + 4].copy_from_slice(&[100, 100, 100, 0]);

        let diff = compute_diff(&old, &new, 0).unwrap();
        let stats_only = compute_diff_stats(&old, &new, 0).unwrap();
        assert_eq!(diff.stats, stats_only);
        assert_eq!(diff.stats.old_dims, (4, 2));
        assert_eq!(diff.stats.new_dims, (2, 4));
        assert_eq!(diff.stats.union_dims, (4, 4));
        assert_eq!(diff.stats.total_pixels, 16);
        assert_eq!(diff.stats.changed_pixels, 1 + 4 + 4);
        assert_eq!(diff.stats.max_channel_delta, 255);

        // 1. Overlay
        let ov = render_diff_image(&old, &new, &diff, DiffStyle::Overlay).unwrap();
        assert_eq!((ov.width, ov.height), (4, 4));
        let ov_px = ov.rgba.as_chunks::<4>().0;
        assert_eq!(ov_px[0], [30, 30, 30, 255]);
        assert_eq!(ov_px[5], COLOR_OVERLAY_CHANGED);
        assert_eq!(ov_px[2], COLOR_REMOVED);
        assert_eq!(ov_px[8], COLOR_ADDED);
        assert_eq!(ov_px[15], COLOR_EMPTY_PAD);

        // 2. Heatmap
        let hm = render_diff_image(&old, &new, &diff, DiffStyle::Heatmap).unwrap();
        assert_eq!((hm.width, hm.height), (4, 4));
        let hm_px = hm.rgba.as_chunks::<4>().0;
        assert_eq!(hm_px[0], COLOR_HEATMAP_BG);
        assert_eq!(hm_px[5], [0xFF, 0x00, 0x54, 0xFF]);
        assert_eq!(hm_px[2], COLOR_REMOVED);
        assert_eq!(hm_px[2 * 4], COLOR_ADDED);

        // 3. SideBySide: width = 4 + 4 + 2 + 4 = 14, height = 4
        let sbs = render_diff_image(&old, &new, &diff, DiffStyle::SideBySide).unwrap();
        assert_eq!((sbs.width, sbs.height), (14, 4));
        let sbs_px = sbs.rgba.as_chunks::<4>().0;
        assert_eq!(sbs_px[4], COLOR_SEPARATOR);
        assert_eq!(sbs_px[5], COLOR_SEPARATOR);
        assert_eq!(sbs_px[10], COLOR_SEPARATOR);
        assert_eq!(sbs_px[11], COLOR_SEPARATOR);
        assert_eq!(sbs_px[3 * 14], COLOR_EMPTY_PAD);
    }

    #[test]
    fn diff_rejects_zero_dims_bad_buffers_and_union_canvas_oom() {
        let zero = RgbaImage {
            width: 0,
            height: 0,
            rgba: Vec::new(),
        };
        let valid = solid_img(2, 2, [0, 0, 0, 255]);
        assert!(matches!(
            compute_diff(&zero, &valid, 0),
            Err(GpdError::ZeroDimensions { .. })
        ));
        assert!(matches!(
            compute_diff_stats(&valid, &zero, 0),
            Err(GpdError::ZeroDimensions { .. })
        ));
        // ANSI single preview on 0x0 returns empty string safely without div-by-zero panic
        assert!(render_single_ansi_preview(&zero, 40, 20).is_empty());

        let bad_buf = RgbaImage {
            width: 4,
            height: 4,
            rgba: vec![0u8; 8],
        };
        assert!(matches!(
            compute_diff(&bad_buf, &valid, 0),
            Err(GpdError::BufferLengthMismatch {
                expected: 64,
                actual: 8
            })
        ));
        assert!(matches!(
            compute_diff_stats(&valid, &bad_buf, 0),
            Err(GpdError::BufferLengthMismatch {
                expected: 64,
                actual: 8
            })
        ));

        // Union-canvas OOM bomb: 16000x1 (64 KB) vs 1x16000 (64 KB) -> union 16000x16000 = 1 GiB > 256 MiB
        let wide = solid_img(16_000, 1, [1, 2, 3, 255]);
        let tall = solid_img(1, 16_000, [4, 5, 6, 255]);
        assert!(matches!(
            compute_diff(&wide, &tall, 0),
            Err(GpdError::ImageTooLarge {
                width: 16_000,
                height: 16_000,
                ..
            })
        ));
        assert!(matches!(
            compute_diff_stats(&wide, &tall, 0),
            Err(GpdError::ImageTooLarge {
                width: 16_000,
                height: 16_000,
                ..
            })
        ));

        // SideBySide canvas exceeding memory cap returns ImageTooLarge without allocating
        let small = solid_img(8, 8, [10, 20, 30, 255]);
        let diff = compute_diff_with_limit(&small, &small, 0, 512).unwrap();
        // SideBySide = (8 + 8 + 8 + 4) * 8 * 4 = 896 bytes > 512
        assert!(matches!(
            render_diff_image_with_limit(&small, &small, &diff, DiffStyle::SideBySide, 512),
            Err(GpdError::ImageTooLarge { .. })
        ));
    }
}
