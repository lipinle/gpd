use std::fmt;
use std::str::FromStr;

use thiserror::Error;

use crate::codecs::{checked_rgba_len, max_image_bytes};

/// Uppercase hexadecimal ASCII lookup table for zero-allocation encoding.
pub const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// 256-byte ASCII-to-nibble lookup table (`0xFF` = invalid hex character).
pub const HEX_LUT: [u8; 256] = build_hex_lut();

const fn build_hex_lut() -> [u8; 256] {
    let mut lut = [0xFFu8; 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b] = match b as u8 {
            b'0'..=b'9' => (b as u8) - b'0',
            b'A'..=b'F' => (b as u8) - b'A' + 10,
            b'a'..=b'f' => (b as u8) - b'a' + 10,
            _ => 0xFF,
        };
        b += 1;
    }
    lut
}

/// GPD storage format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpdVersion {
    /// Text-based scanline RLE format (`GPD 1.0`, best for human-readable `git diff`).
    V1,
    /// Binary 64x64 tiled planar sub-filter format (`GPD2`, best for Git packfile delta storage).
    #[default]
    V2,
}

impl fmt::Display for GpdVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpdVersion::V1 => f.write_str("v1"),
            GpdVersion::V2 => f.write_str("v2"),
        }
    }
}

impl FromStr for GpdVersion {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "v1" | "1" | "text" => Ok(GpdVersion::V1),
            "v2" | "2" | "binary" => Ok(GpdVersion::V2),
            _ => Err(format!(
                "unsupported GPD version `{s}` (expected: v1, v2, text, binary)"
            )),
        }
    }
}

/// PNG compression level used when encoding PNG output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionMode {
    #[default]
    Fast,
    Default,
    Best,
}

/// Parsed GPD fixed 4-line header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpdHeader {
    pub width: u32,
    pub height: u32,
}

impl GpdHeader {
    /// Total number of RGBA8 bytes required for this image, checked against the configured memory cap.
    pub fn rgba_byte_len(&self) -> Result<usize, GpdError> {
        self.rgba_byte_len_with_limit(max_image_bytes())
    }

    /// Total number of RGBA8 bytes required for this image, checked against `max_bytes`.
    pub fn rgba_byte_len_with_limit(&self, max_bytes: usize) -> Result<usize, GpdError> {
        checked_rgba_len(self.width, self.height, max_bytes)
    }
}

/// Errors produced during GPD encoding, decoding, or verification.
#[derive(Debug, Error)]
pub enum GpdError {
    #[error("carriage return (CR / '\\r') is forbidden in GPD files (found at line {line})")]
    CarriageReturnFound { line: usize },

    #[error("invalid header on line {line}: expected `{expected}`, found `{actual}`")]
    InvalidHeader {
        line: usize,
        expected: &'static str,
        actual: String,
    },

    #[error("invalid SIZE header on line {line}: `{actual}`")]
    InvalidSizeHeader { line: usize, actual: String },

    #[error("image dimensions must be positive (got {width}x{height})")]
    ZeroDimensions { width: u32, height: u32 },

    #[error("image dimensions {width}x{height} overflow addressable memory")]
    DimensionsOverflow { width: u32, height: u32 },

    #[error("image dimensions {width}x{height} require {bytes} RGBA8 bytes, exceeding limit of {max_bytes} bytes")]
    ImageTooLarge {
        width: u32,
        height: u32,
        bytes: usize,
        max_bytes: usize,
    },

    #[error("RGBA buffer length mismatch: expected {expected} bytes, got {actual} bytes")]
    BufferLengthMismatch { expected: usize, actual: usize },

    #[error("scanline count mismatch: header declares {expected} rows, found {actual}")]
    RowCountMismatch { expected: usize, actual: usize },

    #[error("whitespace violation on line {line}: {detail}")]
    WhitespaceViolation { line: usize, detail: &'static str },

    #[error("invalid run-length prefix on line {line}: `{token}`")]
    InvalidRunLength { line: usize, token: String },

    #[error("invalid color token on line {line}: `{token}`")]
    InvalidColorToken { line: usize, token: String },

    #[error("non-canonical token on line {line}: {detail} (`{token}`)")]
    NonCanonicalToken {
        line: usize,
        detail: &'static str,
        token: String,
    },

    #[error("row width mismatch on line {line}: expected {expected} pixels, found {actual}")]
    RowWidthMismatch {
        line: usize,
        expected: u32,
        actual: u32,
    },

    #[error("PNG decoding error: {0}")]
    PngDecode(#[from] png::DecodingError),

    #[error("unsupported PNG color type `{0:?}` after expansion")]
    UnsupportedPngColorType(png::ColorType),

    #[error("PNG encoding error: {0}")]
    PngEncode(#[from] png::EncodingError),

    #[error("{format} codec error: {message}")]
    CodecError {
        format: &'static str,
        message: String,
    },

    #[error("could not detect image format: {detail}")]
    UnknownImageFormat { detail: String },

    #[error("unrecognized input in `clean`: expected a supported image or `GPD 1.0\\n` / `GPD2` header, got `{prefix}`")]
    UnrecognizedCleanInput { prefix: String },

    #[error("invalid GPD2 stream: {message}")]
    InvalidGpd2 { message: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Parse the fixed 4-line GPD header and return zero-copy scanline byte slices.
///
/// Enforces LF-only line endings on the header (scanline `\r` bytes are checked
/// in parallel by [`parse_scanline`]), validates `SIZE` against `remaining_bytes`
/// before allocating the scanline vector to prevent OOM DoS, and checks exact row count.
pub fn parse_gpd_header_and_scanlines(input: &[u8]) -> Result<(GpdHeader, Vec<&[u8]>), GpdError> {
    let trimmed = input.strip_suffix(b"\n").unwrap_or(input);
    let mut lines = trimmed.split(|&b| b == b'\n');

    let l1 = lines.next().unwrap_or(b"");
    if l1.contains(&b'\r') {
        return Err(GpdError::CarriageReturnFound { line: 1 });
    }
    if l1 != b"GPD 1.0" {
        return Err(GpdError::InvalidHeader {
            line: 1,
            expected: "GPD 1.0",
            actual: String::from_utf8_lossy(l1).into_owned(),
        });
    }

    let l2 = lines.next().ok_or_else(|| GpdError::InvalidSizeHeader {
        line: 2,
        actual: String::new(),
    })?;
    if l2.contains(&b'\r') {
        return Err(GpdError::CarriageReturnFound { line: 2 });
    }
    let (width, height) = parse_size_line(l2)?;

    let l3 = lines.next().ok_or_else(|| GpdError::InvalidHeader {
        line: 3,
        expected: "COLOR RGBA8",
        actual: String::new(),
    })?;
    if l3.contains(&b'\r') {
        return Err(GpdError::CarriageReturnFound { line: 3 });
    }
    if l3 != b"COLOR RGBA8" {
        return Err(GpdError::InvalidHeader {
            line: 3,
            expected: "COLOR RGBA8",
            actual: String::from_utf8_lossy(l3).into_owned(),
        });
    }

    let l4 = lines.next().ok_or_else(|| GpdError::InvalidHeader {
        line: 4,
        expected: "---",
        actual: String::new(),
    })?;
    if l4.contains(&b'\r') {
        return Err(GpdError::CarriageReturnFound { line: 4 });
    }
    if l4 != b"---" {
        return Err(GpdError::InvalidHeader {
            line: 4,
            expected: "---",
            actual: String::from_utf8_lossy(l4).into_owned(),
        });
    }

    let header = GpdHeader { width, height };

    // Compute remaining body bytes after `l4` + `\n` to guard against OOM from crafted SIZE headers
    // before allocating the scanline vector or checking the RGBA buffer budget.
    let header_no_nl = l1.len() + 1 + l2.len() + 1 + l3.len() + 1 + l4.len();
    let expected_rows = height as usize;

    if trimmed.len() <= header_no_nl {
        return Err(GpdError::RowCountMismatch {
            expected: expected_rows,
            actual: 0,
        });
    }

    let remaining_bytes = trimmed.len() - (header_no_nl + 1);
    let max_possible_rows = remaining_bytes + 1;
    if expected_rows > max_possible_rows {
        let actual = if remaining_bytes <= 65_536 {
            lines.count()
        } else {
            max_possible_rows
        };
        return Err(GpdError::RowCountMismatch {
            expected: expected_rows,
            actual,
        });
    }

    // Enforce unified memory cap symmetrically for GPD1 (blocks wide RLE bombs like `SIZE 1000000000 1`).
    let _ = header.rgba_byte_len()?;

    let mut scanlines = Vec::with_capacity(expected_rows);
    for line in lines {
        scanlines.push(line);
    }

    if scanlines.len() != expected_rows {
        return Err(GpdError::RowCountMismatch {
            expected: expected_rows,
            actual: scanlines.len(),
        });
    }

    Ok((header, scanlines))
}

fn parse_size_line(line: &[u8]) -> Result<(u32, u32), GpdError> {
    let rest = line
        .strip_prefix(b"SIZE ")
        .ok_or_else(|| GpdError::InvalidSizeHeader {
            line: 2,
            actual: String::from_utf8_lossy(line).into_owned(),
        })?;

    let space_pos = rest
        .iter()
        .position(|&b| b == b' ')
        .ok_or_else(|| GpdError::InvalidSizeHeader {
            line: 2,
            actual: String::from_utf8_lossy(line).into_owned(),
        })?;

    let w_bytes = &rest[..space_pos];
    let h_bytes = &rest[space_pos + 1..];

    let width = parse_strict_u32(w_bytes).ok_or_else(|| GpdError::InvalidSizeHeader {
        line: 2,
        actual: String::from_utf8_lossy(line).into_owned(),
    })?;
    let height = parse_strict_u32(h_bytes).ok_or_else(|| GpdError::InvalidSizeHeader {
        line: 2,
        actual: String::from_utf8_lossy(line).into_owned(),
    })?;

    if width == 0 || height == 0 {
        return Err(GpdError::ZeroDimensions { width, height });
    }

    Ok((width, height))
}

#[inline]
fn parse_strict_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    let mut val: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}

#[inline(always)]
fn hex_byte(hi: u8, lo: u8, strict: bool) -> Option<u8> {
    if strict && (hi.is_ascii_lowercase() || lo.is_ascii_lowercase()) {
        return None;
    }
    let h = HEX_LUT[hi as usize];
    let l = HEX_LUT[lo as usize];
    if (h | l) & 0xF0 != 0 {
        None
    } else {
        Some((h << 4) | l)
    }
}

/// Parse (and optionally decode into `out_row`) a single GPD scanline in permissive mode
/// without heap allocations on the success path.
///
/// `line_num` is 1-based (scanline 0 corresponds to line 5).
#[inline]
pub fn parse_scanline(
    line_num: usize,
    line: &[u8],
    width: u32,
    out_row: Option<&mut [u8]>,
) -> Result<(), GpdError> {
    parse_scanline_with_mode(line_num, line, width, false, out_row)
}

/// Parse (and optionally decode into `out_row`) a single GPD scanline, choosing
/// permissive or strict canonical validation.
#[inline]
pub fn parse_scanline_with_mode(
    line_num: usize,
    line: &[u8],
    width: u32,
    strict: bool,
    mut out_row: Option<&mut [u8]>,
) -> Result<(), GpdError> {
    if let Some(row) = out_row.as_deref() {
        let expected = (width as usize)
            .checked_mul(4)
            .ok_or(GpdError::DimensionsOverflow { width, height: 1 })?;
        if row.len() != expected {
            return Err(GpdError::BufferLengthMismatch {
                expected,
                actual: row.len(),
            });
        }
    }

    let len = line.len();
    if len == 0 {
        return Err(GpdError::RowWidthMismatch {
            line: line_num,
            expected: width,
            actual: 0,
        });
    }
    if line[0] == b'\r' || line[len - 1] == b'\r' {
        return Err(GpdError::CarriageReturnFound { line: line_num });
    }
    if line[0] == b' ' {
        return Err(GpdError::WhitespaceViolation {
            line: line_num,
            detail: "leading space",
        });
    }
    if line[len - 1] == b' ' {
        return Err(GpdError::WhitespaceViolation {
            line: line_num,
            detail: "trailing space",
        });
    }

    let mut i = 0usize;
    let mut col = 0u32;
    let mut out_offset = 0usize;
    let mut prev_rgba: Option<[u8; 4]> = None;

    while i < len {
        if i > 0 {
            if line[i] == b'\r' {
                return Err(GpdError::CarriageReturnFound { line: line_num });
            }
            if line[i] != b' ' {
                return Err(GpdError::WhitespaceViolation {
                    line: line_num,
                    detail: "expected single space separator",
                });
            }
            i += 1;
            if i >= len || line[i] == b' ' {
                return Err(GpdError::WhitespaceViolation {
                    line: line_num,
                    detail: "consecutive spaces",
                });
            }
        }

        // Optional `<k>*` run-length prefix.
        let count: u32 = if line[i].is_ascii_digit() {
            let count_start = i;
            if line[i] == b'0' {
                let end = find_token_end(line, count_start);
                if line[count_start..end].contains(&b'\r') {
                    return Err(GpdError::CarriageReturnFound { line: line_num });
                }
                return Err(GpdError::InvalidRunLength {
                    line: line_num,
                    token: String::from_utf8_lossy(&line[count_start..end]).into_owned(),
                });
            }
            let mut k = 0u32;
            while i < len && line[i].is_ascii_digit() {
                let d = (line[i] - b'0') as u32;
                k = match k.checked_mul(10).and_then(|v| v.checked_add(d)) {
                    Some(v) => v,
                    None => {
                        let end = find_token_end(line, count_start);
                        return Err(GpdError::InvalidRunLength {
                            line: line_num,
                            token: String::from_utf8_lossy(&line[count_start..end]).into_owned(),
                        });
                    }
                };
                i += 1;
            }
            if i >= len || line[i] != b'*' {
                if i < len && line[i] == b'\r' {
                    return Err(GpdError::CarriageReturnFound { line: line_num });
                }
                let end = find_token_end(line, count_start);
                return Err(GpdError::InvalidRunLength {
                    line: line_num,
                    token: String::from_utf8_lossy(&line[count_start..end]).into_owned(),
                });
            }
            i += 1; // consume '*'
            if i >= len || line[i] == b' ' {
                return Err(GpdError::InvalidColorToken {
                    line: line_num,
                    token: String::new(),
                });
            }
            if strict && k == 1 {
                let end = find_token_end(line, count_start);
                return Err(GpdError::NonCanonicalToken {
                    line: line_num,
                    detail: "redundant `1*` run-length prefix",
                    token: String::from_utf8_lossy(&line[count_start..end]).into_owned(),
                });
            }
            k
        } else {
            1
        };

        // Parse canonical color token: `_`, `#RRGGBB`, or `#RRGGBBAA`.
        let rgba: [u8; 4] = if line[i] == b'_' {
            let tok_start = i;
            i += 1;
            if i < len && line[i] != b' ' {
                if line[i] == b'\r' {
                    return Err(GpdError::CarriageReturnFound { line: line_num });
                }
                let end = find_token_end(line, tok_start);
                if line[tok_start..end].contains(&b'\r') {
                    return Err(GpdError::CarriageReturnFound { line: line_num });
                }
                return Err(GpdError::InvalidColorToken {
                    line: line_num,
                    token: String::from_utf8_lossy(&line[tok_start..end]).into_owned(),
                });
            }
            [0, 0, 0, 0]
        } else if line[i] == b'#' {
            let tok_start = i;
            i += 1;
            let hex_start = i;
            while i < len && line[i] != b' ' {
                if line[i] == b'\r' {
                    return Err(GpdError::CarriageReturnFound { line: line_num });
                }
                i += 1;
            }
            let hex = &line[hex_start..i];
            match hex.len() {
                6 => {
                    let (Some(r), Some(g), Some(b)) = (
                        hex_byte(hex[0], hex[1], strict),
                        hex_byte(hex[2], hex[3], strict),
                        hex_byte(hex[4], hex[5], strict),
                    ) else {
                        if strict
                            && hex_byte(hex[0], hex[1], false).is_some()
                            && hex_byte(hex[2], hex[3], false).is_some()
                            && hex_byte(hex[4], hex[5], false).is_some()
                        {
                            return Err(GpdError::NonCanonicalToken {
                                line: line_num,
                                detail: "lowercase hexadecimal digits are not canonical",
                                token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                            });
                        }
                        return Err(GpdError::InvalidColorToken {
                            line: line_num,
                            token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                        });
                    };
                    [r, g, b, 255]
                }
                8 => {
                    let (Some(r), Some(g), Some(b), Some(a)) = (
                        hex_byte(hex[0], hex[1], strict),
                        hex_byte(hex[2], hex[3], strict),
                        hex_byte(hex[4], hex[5], strict),
                        hex_byte(hex[6], hex[7], strict),
                    ) else {
                        if strict
                            && hex_byte(hex[0], hex[1], false).is_some()
                            && hex_byte(hex[2], hex[3], false).is_some()
                            && hex_byte(hex[4], hex[5], false).is_some()
                            && hex_byte(hex[6], hex[7], false).is_some()
                        {
                            return Err(GpdError::NonCanonicalToken {
                                line: line_num,
                                detail: "lowercase hexadecimal digits are not canonical",
                                token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                            });
                        }
                        return Err(GpdError::InvalidColorToken {
                            line: line_num,
                            token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                        });
                    };
                    if strict && [r, g, b, a] == [0, 0, 0, 0] {
                        return Err(GpdError::NonCanonicalToken {
                            line: line_num,
                            detail: "fully transparent (0,0,0,0) must use `_`",
                            token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                        });
                    }
                    if strict && a == 255 {
                        return Err(GpdError::NonCanonicalToken {
                            line: line_num,
                            detail: "opaque alpha FF must use `#RRGGBB`",
                            token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                        });
                    }
                    [r, g, b, a]
                }
                _ => {
                    return Err(GpdError::InvalidColorToken {
                        line: line_num,
                        token: String::from_utf8_lossy(&line[tok_start..i]).into_owned(),
                    });
                }
            }
        } else {
            if line[i] == b'\r' {
                return Err(GpdError::CarriageReturnFound { line: line_num });
            }
            let end = find_token_end(line, i);
            if line[i..end].contains(&b'\r') {
                return Err(GpdError::CarriageReturnFound { line: line_num });
            }
            return Err(GpdError::InvalidColorToken {
                line: line_num,
                token: String::from_utf8_lossy(&line[i..end]).into_owned(),
            });
        };

        if strict && prev_rgba == Some(rgba) {
            return Err(GpdError::NonCanonicalToken {
                line: line_num,
                detail: "adjacent identical color tokens must be merged with RLE",
                token: format!("#{:02X}{:02X}{:02X}{:02X}", rgba[0], rgba[1], rgba[2], rgba[3]),
            });
        }
        prev_rgba = Some(rgba);

        let next_col = col.checked_add(count).ok_or(GpdError::RowWidthMismatch {
            line: line_num,
            expected: width,
            actual: u32::MAX,
        })?;
        if next_col > width {
            return Err(GpdError::RowWidthMismatch {
                line: line_num,
                expected: width,
                actual: next_col,
            });
        }
        col = next_col;

        if let Some(row) = out_row.as_deref_mut() {
            let byte_count = (count as usize) * 4;
            let dst = &mut row[out_offset..out_offset + byte_count];
            if count == 1 {
                dst.copy_from_slice(&rgba);
            } else {
                dst.as_chunks_mut::<4>().0.fill(rgba);
            }
            out_offset += byte_count;
        }
    }

    if col != width {
        return Err(GpdError::RowWidthMismatch {
            line: line_num,
            expected: width,
            actual: col,
        });
    }

    Ok(())
}

#[inline]
fn find_token_end(line: &[u8], start: usize) -> usize {
    let mut j = start;
    while j < line.len() && line[j] != b' ' {
        j += 1;
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_parser_rejects_oom_size_without_allocating() {
        let crafted = b"GPD 1.0\nSIZE 1 1000000000\nCOLOR RGBA8\n---\n_\n";
        let err = parse_gpd_header_and_scanlines(crafted).unwrap_err();
        assert!(matches!(
            err,
            GpdError::RowCountMismatch {
                expected: 1_000_000_000,
                actual: 1
            }
        ));

        // Wide 1-row RLE bomb (45 bytes -> would request 4 GB RGBA) must return ImageTooLarge immediately
        let wide_bomb = b"GPD 1.0\nSIZE 1000000000 1\nCOLOR RGBA8\n---\n1000000000*_\n";
        assert!(matches!(
            parse_gpd_header_and_scanlines(wide_bomb),
            Err(GpdError::ImageTooLarge {
                width: 1_000_000_000,
                height: 1,
                ..
            })
        ));
    }

    #[test]
    fn header_parser_rejects_empty_body() {
        let crafted = b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n";
        let err = parse_gpd_header_and_scanlines(crafted).unwrap_err();
        assert!(matches!(
            err,
            GpdError::RowCountMismatch {
                expected: 1,
                actual: 0
            }
        ));
    }

    #[test]
    fn header_and_scanline_reject_cr() {
        let header_cr = b"GPD 1.0\r\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n";
        assert!(matches!(
            parse_gpd_header_and_scanlines(header_cr),
            Err(GpdError::CarriageReturnFound { line: 1 })
        ));

        let mid_cr = b"_\r#FF0000";
        assert!(matches!(
            parse_scanline(5, mid_cr, 2, None),
            Err(GpdError::CarriageReturnFound { line: 5 })
        ));

        let end_cr = b"#FF0000\r";
        assert!(matches!(
            parse_scanline(5, end_cr, 1, None),
            Err(GpdError::CarriageReturnFound { line: 5 })
        ));
    }

    #[test]
    fn strict_vs_permissive_canonical_tokens() {
        let non_canonical = [
            (1u32, &b"#ff0000"[..]),
            (1u32, &b"1*#FF0000"[..]),
            (1u32, &b"#00000000"[..]),
            (1u32, &b"#FF0000FF"[..]),
            (2u32, &b"_ _"[..]),
        ];

        for (w, line) in non_canonical {
            assert!(
                parse_scanline_with_mode(5, line, w, false, None).is_ok(),
                "permissive mode should accept `{}`",
                String::from_utf8_lossy(line)
            );
            assert!(
                matches!(
                    parse_scanline_with_mode(5, line, w, true, None),
                    Err(GpdError::NonCanonicalToken { line: 5, .. })
                ),
                "strict mode must reject `{}`",
                String::from_utf8_lossy(line)
            );
        }

        // Canonical line must pass strict mode
        assert!(parse_scanline_with_mode(5, b"_ #FF0000 2*#01020380", 4, true, None).is_ok());
    }

    #[test]
    fn empty_second_scanline_reports_row_width_mismatch() {
        let input = b"GPD 1.0\nSIZE 1 2\nCOLOR RGBA8\n---\n_\n\n";
        let (header, scanlines) = parse_gpd_header_and_scanlines(input).unwrap();
        assert_eq!(header, GpdHeader { width: 1, height: 2 });
        assert_eq!(scanlines.len(), 2);
        assert!(parse_scanline(5, scanlines[0], 1, None).is_ok());
        assert!(matches!(
            parse_scanline(6, scanlines[1], 1, None),
            Err(GpdError::RowWidthMismatch {
                line: 6,
                expected: 1,
                actual: 0
            })
        ));
    }

    #[test]
    fn parse_scanline_rejects_mismatched_out_row_len() {
        let mut short_row = [0u8; 4]; // expected 8 bytes for width=2
        assert!(matches!(
            parse_scanline(5, b"2*_", 2, Some(&mut short_row)),
            Err(GpdError::BufferLengthMismatch {
                expected: 8,
                actual: 4
            })
        ));
        assert!(matches!(
            parse_scanline_with_mode(5, b"2*_", 2, true, Some(&mut short_row)),
            Err(GpdError::BufferLengthMismatch {
                expected: 8,
                actual: 4
            })
        ));
    }
}
