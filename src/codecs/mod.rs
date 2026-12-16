pub mod bmp;
pub mod png;
pub mod qoi;
pub mod tga;

use std::fmt;
use std::io::Write;
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::format::{CompressionMode, GpdError};
use crate::gpd2::GPD2_MAGIC;

/// Alias for [`CompressionMode`] exposed at the codec layer.
pub type CompressionLevel = CompressionMode;

/// Leading 8-byte signature of a valid LF-terminated GPD 1.0 text file.
pub const GPD1_SIGNATURE: &[u8; 8] = b"GPD 1.0\n";

/// Leading 8-byte signature of an invalid CRLF-terminated GPD 1.0 text file.
pub const GPD1_CRLF_SIGNATURE: &[u8; 8] = b"GPD 1.0\r";

/// Default upper bound on decoded/encoded RGBA8 pixel buffers (256 MiB, e.g. up to 8K 8192x8192).
///
/// Can be overridden via the `GPD_MAX_IMAGE_BYTES` environment variable, `--max-memory` CLI option,
/// or [`set_max_image_bytes`].
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Backward-compatible alias for [`DEFAULT_MAX_IMAGE_BYTES`].
pub const MAX_DECODED_RGBA_BYTES: usize = DEFAULT_MAX_IMAGE_BYTES;

static MAX_IMAGE_BYTES_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Parse a human-readable byte size string (e.g. `64M`, `512MiB`, `1G`, `67108864`).
///
/// Rejects zero, negative values, unknown suffixes, and arithmetic overflow.
pub fn parse_byte_size(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("memory limit cannot be empty".to_string());
    }

    let split_idx = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (num_str, suffix) = trimmed.split_at(split_idx);
    if num_str.is_empty() {
        return Err(format!(
            "invalid memory limit `{raw}` (expected positive integer with optional K/M/G suffix)"
        ));
    }

    let base: u64 = num_str
        .parse()
        .map_err(|_| format!("invalid memory limit `{raw}`: integer overflow or bad digits"))?;
    let mult: u64 = match suffix.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        other => {
            return Err(format!(
                "unsupported memory limit suffix `{other}` in `{raw}` (expected B, K, M, G)"
            ));
        }
    };

    let total_u64 = base
        .checked_mul(mult)
        .ok_or_else(|| format!("memory limit `{raw}` overflows 64-bit integer"))?;
    let total = usize::try_from(total_u64)
        .map_err(|_| format!("memory limit `{raw}` exceeds addressable memory"))?;
    if total == 0 {
        return Err("memory limit must be greater than 0 bytes".to_string());
    }
    Ok(total)
}

/// Resolve the effective memory limit from an optional CLI value, `GPD_MAX_IMAGE_BYTES` env var,
/// or [`DEFAULT_MAX_IMAGE_BYTES`].
pub fn resolve_max_image_bytes(cli_override: Option<&str>) -> Result<usize, String> {
    if let Some(raw) = cli_override {
        return parse_byte_size(raw);
    }
    if let Ok(env_val) = std::env::var("GPD_MAX_IMAGE_BYTES")
        && !env_val.trim().is_empty()
    {
        return parse_byte_size(&env_val)
            .map_err(|e| format!("invalid GPD_MAX_IMAGE_BYTES: {e}"));
    }
    Ok(DEFAULT_MAX_IMAGE_BYTES)
}

/// Override the process-wide maximum RGBA8 image byte budget (pass `0` to clear override).
pub fn set_max_image_bytes(bytes: usize) {
    MAX_IMAGE_BYTES_OVERRIDE.store(bytes, Ordering::Relaxed);
}

/// Return the currently configured maximum RGBA8 image byte budget.
pub fn max_image_bytes() -> usize {
    let explicit = MAX_IMAGE_BYTES_OVERRIDE.load(Ordering::Relaxed);
    if explicit != 0 {
        return explicit;
    }
    if let Ok(env_val) = std::env::var("GPD_MAX_IMAGE_BYTES")
        && let Ok(parsed) = parse_byte_size(&env_val)
    {
        return parsed;
    }
    DEFAULT_MAX_IMAGE_BYTES
}

/// Unified input signature classification shared by `clean`, `smudge`, `verify`, and `diff`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedInput {
    Gpd1,
    Gpd1Crlf,
    Gpd2,
    Image(ImageFormat),
}

/// Detect whether leading bytes match `GPD2`, `GPD 1.0\r`, `GPD 1.0\n`, or a magic-bearing raster
/// image (`PNG`, `QOI`, `BMP`).
pub fn detect_input_kind(bytes: &[u8]) -> Option<DetectedInput> {
    if bytes.starts_with(GPD2_MAGIC) {
        Some(DetectedInput::Gpd2)
    } else if bytes.starts_with(GPD1_CRLF_SIGNATURE) {
        Some(DetectedInput::Gpd1Crlf)
    } else if bytes.starts_with(GPD1_SIGNATURE) {
        Some(DetectedInput::Gpd1)
    } else {
        ImageFormat::detect_magic(bytes).map(DetectedInput::Image)
    }
}

/// Supported lossless raster image formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Png,
    Qoi,
    Tga,
    Bmp,
}

impl ImageFormat {
    /// Canonical lowercase file extension without leading dot.
    pub const fn extension(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Qoi => "qoi",
            ImageFormat::Tga => "tga",
            ImageFormat::Bmp => "bmp",
        }
    }

    /// Infer an [`ImageFormat`] from a file path's extension (case-insensitive).
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        ext.parse().ok()
    }

    /// Detect format from leading magic bytes.
    ///
    /// Returns `None` for formats without a reliable magic header (such as TGA).
    pub fn detect_magic(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(ImageFormat::Png)
        } else if bytes.starts_with(b"qoif") {
            Some(ImageFormat::Qoi)
        } else if bytes.starts_with(b"BM") {
            Some(ImageFormat::Bmp)
        } else {
            None
        }
    }
}

impl fmt::Display for ImageFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.extension())
    }
}

impl FromStr for ImageFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "png" => Ok(ImageFormat::Png),
            "qoi" => Ok(ImageFormat::Qoi),
            "tga" => Ok(ImageFormat::Tga),
            "bmp" => Ok(ImageFormat::Bmp),
            _ => Err(format!(
                "unsupported image format `{s}` (expected one of: png, qoi, tga, bmp)"
            )),
        }
    }
}

/// Normalized tightly-packed RGBA8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl RgbaImage {
    /// Validate dimensions, memory cap, and exact `rgba.len() == width * height * 4` invariant.
    pub fn validate(&self, max_bytes: usize) -> Result<usize, GpdError> {
        validate_rgba_buffer(self.width, self.height, &self.rgba, max_bytes)
    }
}

/// Validate image dimensions against zero, arithmetic overflow, and `max_bytes`.
pub fn checked_rgba_len(width: u32, height: u32, max_bytes: usize) -> Result<usize, GpdError> {
    if width == 0 || height == 0 {
        return Err(GpdError::ZeroDimensions { width, height });
    }
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(GpdError::DimensionsOverflow { width, height })?;
    if bytes > max_bytes {
        return Err(GpdError::ImageTooLarge {
            width,
            height,
            bytes,
            max_bytes,
        });
    }
    Ok(bytes)
}

/// Validate image dimensions, memory cap, and exact `rgba.len() == width * height * 4`.
pub fn validate_rgba_buffer(
    width: u32,
    height: u32,
    rgba: &[u8],
    max_bytes: usize,
) -> Result<usize, GpdError> {
    let expected = checked_rgba_len(width, height, max_bytes)?;
    if rgba.len() != expected {
        return Err(GpdError::BufferLengthMismatch {
            expected,
            actual: rgba.len(),
        });
    }
    Ok(expected)
}

/// Decode a supported lossless raster image into a normalized [`RgbaImage`].
///
/// Format detection checks leading magic bytes first (PNG/QOI/BMP) and falls back
/// to `format_hint` (needed for magic-less formats like TGA).
pub fn decode_image(
    bytes: &[u8],
    format_hint: Option<ImageFormat>,
) -> Result<(RgbaImage, ImageFormat), GpdError> {
    let format = ImageFormat::detect_magic(bytes)
        .or(format_hint)
        .ok_or_else(|| GpdError::UnknownImageFormat {
            detail: "unrecognized magic bytes and no format hint provided".to_string(),
        })?;

    let img = match format {
        ImageFormat::Png => png::decode_png(std::io::Cursor::new(bytes))?,
        ImageFormat::Qoi => qoi::decode_qoi(bytes)?,
        ImageFormat::Tga => tga::decode_tga(bytes)?,
        ImageFormat::Bmp => bmp::decode_bmp(bytes)?,
    };

    Ok((img, format))
}

/// Encode an [`RgbaImage`] into the requested lossless image format.
pub fn encode_image<W: Write>(
    img: &RgbaImage,
    format: ImageFormat,
    compression: CompressionLevel,
    out: &mut W,
) -> Result<(), GpdError> {
    img.validate(max_image_bytes())?;

    match format {
        ImageFormat::Png => png::encode_png(img.width, img.height, &img.rgba, compression, out),
        ImageFormat::Qoi => qoi::encode_qoi(img.width, img.height, &img.rgba, out),
        ImageFormat::Tga => tga::encode_tga(img.width, img.height, &img.rgba, compression, out),
        ImageFormat::Bmp => bmp::encode_bmp(img.width, img.height, &img.rgba, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_byte_size_handles_units_and_rejects_invalid() {
        assert_eq!(parse_byte_size("1024").unwrap(), 1024);
        assert_eq!(parse_byte_size("64K").unwrap(), 64 * 1024);
        assert_eq!(parse_byte_size("256M").unwrap(), 256 * 1024 * 1024);
        assert_eq!(parse_byte_size("512mib").unwrap(), 512 * 1024 * 1024);
        assert_eq!(parse_byte_size("1G").unwrap(), 1024 * 1024 * 1024);
        assert!(parse_byte_size("0").is_err());
        assert!(parse_byte_size("0M").is_err());
        assert!(parse_byte_size("").is_err());
        assert!(parse_byte_size("12X").is_err());
    }
}
