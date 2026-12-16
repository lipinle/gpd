use std::io::{self, Cursor, Read, Write};

pub mod codecs;
pub mod decode;
pub mod diff;
pub mod encode;
pub mod format;
pub mod git;
pub mod gpd2;

pub use codecs::{
    CompressionLevel, DEFAULT_MAX_IMAGE_BYTES, DetectedInput, GPD1_CRLF_SIGNATURE, GPD1_SIGNATURE,
    ImageFormat, MAX_DECODED_RGBA_BYTES, RgbaImage, checked_rgba_len, decode_image,
    detect_input_kind, encode_image, max_image_bytes, parse_byte_size, resolve_max_image_bytes,
    set_max_image_bytes, validate_rgba_buffer,
};
pub use decode::{
    decode_gpd_to_png, decode_gpd_to_rgba8, encode_rgba8_to_png, verify_gpd, verify_gpd_strict,
};
pub use diff::{
    BoundingBox, DiffOutput, DiffStats, DiffStyle, compute_diff, compute_diff_stats,
    compute_diff_stats_with_limit, compute_diff_with_limit, format_diff_stats, heatmap_color,
    load_any_image, load_any_image_file, render_ansi_preview, render_diff_image,
    render_diff_image_with_limit, render_single_ansi_preview,
};
pub use encode::{
    decode_png_to_rgba8, decode_png_to_rgba8_with_limit, encode_png_to_gpd, encode_rgba_to_gpd,
    encode_rgba_to_gpd_writer, encode_scanline_into,
};
pub use format::{
    CompressionMode, GpdError, GpdHeader, GpdVersion, HEX_LUT, HEX_UPPER,
    parse_gpd_header_and_scanlines, parse_scanline, parse_scanline_with_mode,
};
pub use git::{
    AnsiMode, GitAttributesUpdate, find_git_repo_root, is_null_git_side, resolve_git_diff_ansi,
    resolve_git_diff_width, run_git_diff_driver, run_init_git, should_render_ansi,
    special_git_mode_label, update_gitattributes_content,
};
pub use gpd2::{
    GPD2_DEFAULT_TILE_SIZE, GPD2_MAGIC, decode_gpd2_to_rgba8, encode_rgba_to_gpd2,
    encode_rgba_to_gpd2_writer, verify_gpd2,
};

fn read_magic_prefix<R: Read>(reader: &mut R) -> Result<([u8; 8], usize), io::Error> {
    let mut magic = [0u8; 8];
    let mut read_len = 0usize;
    while read_len < 8 {
        match reader.read(&mut magic[read_len..])? {
            0 => break,
            n => read_len += n,
        }
    }
    Ok((magic, read_len))
}

/// Auto-detect GPD version (`GPD2` vs `GPD 1.0\n`) and decode to `(width, height, rgba8)`.
pub fn decode_any_gpd_to_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), GpdError> {
    match detect_input_kind(bytes) {
        Some(DetectedInput::Gpd2) => decode_gpd2_to_rgba8(bytes),
        Some(DetectedInput::Gpd1Crlf) => Err(GpdError::CarriageReturnFound { line: 1 }),
        _ => decode_gpd_to_rgba8(bytes),
    }
}

/// Auto-detect GPD version (`GPD2` vs `GPD 1.0\n`) and verify integrity without allocating pixels.
///
/// For GPD1, `strict` enforces 100% canonical tokens and RLE; for GPD2, structural verification
/// is always strict (header, OOM guard, tile tags, PackBits streams, exact EOF).
pub fn verify_any_gpd(bytes: &[u8], strict: bool) -> Result<(GpdHeader, GpdVersion), GpdError> {
    match detect_input_kind(bytes) {
        Some(DetectedInput::Gpd2) => verify_gpd2(bytes).map(|h| (h, GpdVersion::V2)),
        Some(DetectedInput::Gpd1Crlf) => Err(GpdError::CarriageReturnFound { line: 1 }),
        _ => {
            let header = if strict {
                verify_gpd_strict(bytes)?
            } else {
                verify_gpd(bytes)?
            };
            Ok((header, GpdVersion::V1))
        }
    }
}

fn write_rgba_as_gpd<W: Write>(
    width: u32,
    height: u32,
    rgba: &[u8],
    zero_transparent: bool,
    version: GpdVersion,
    writer: W,
) -> Result<(), GpdError> {
    match version {
        GpdVersion::V1 => encode_rgba_to_gpd_writer(width, height, rgba, zero_transparent, writer),
        GpdVersion::V2 => encode_rgba_to_gpd2_writer(width, height, rgba, zero_transparent, writer),
    }
}

/// Git clean filter with multi-format detection, GPD1/GPD2 auto-canonicalization,
/// and cross-version migration (e.g. v1 -> v2 during `git add --renormalize .`):
/// 1. `GPD 1.0\r` -> returns [`GpdError::CarriageReturnFound`].
/// 2. `GPD 1.0\n` or `GPD2` -> decodes and re-encodes into canonical `version`.
/// 3. Magic bytes (PNG/QOI/BMP) -> decodes to RGBA8 and encodes into `version`.
/// 4. Fallback `format_hint` (e.g. TGA from `--format` or `--path`) -> decodes and encodes into `version`.
/// 5. Otherwise returns [`GpdError::UnrecognizedCleanInput`].
pub fn clean_stream_with_options<R: Read, W: Write>(
    mut reader: R,
    writer: W,
    zero_transparent: bool,
    format_hint: Option<ImageFormat>,
    version: GpdVersion,
) -> Result<(), GpdError> {
    let (magic, read_len) = read_magic_prefix(&mut reader)?;
    let prefix = &magic[..read_len];

    match detect_input_kind(prefix) {
        Some(DetectedInput::Gpd1Crlf) => return Err(GpdError::CarriageReturnFound { line: 1 }),
        Some(DetectedInput::Gpd2) => {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(prefix);
            reader.read_to_end(&mut buf)?;
            let (width, height, rgba) = decode_gpd2_to_rgba8(&buf)?;
            return write_rgba_as_gpd(width, height, &rgba, zero_transparent, version, writer);
        }
        Some(DetectedInput::Gpd1) => {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(prefix);
            reader.read_to_end(&mut buf)?;
            let (width, height, rgba) = decode_gpd_to_rgba8(&buf)?;
            return write_rgba_as_gpd(width, height, &rgba, zero_transparent, version, writer);
        }
        Some(DetectedInput::Image(ImageFormat::Png)) => {
            let chained = Cursor::new(magic).chain(reader);
            let (width, height, rgba) = decode_png_to_rgba8(chained)?;
            return write_rgba_as_gpd(width, height, &rgba, zero_transparent, version, writer);
        }
        Some(DetectedInput::Image(detected)) => {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(prefix);
            reader.read_to_end(&mut buf)?;
            let (img, _) = decode_image(&buf, Some(detected))?;
            return write_rgba_as_gpd(
                img.width,
                img.height,
                &img.rgba,
                zero_transparent,
                version,
                writer,
            );
        }
        None => {}
    }

    if let Some(hint) = format_hint {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(prefix);
        reader.read_to_end(&mut buf)?;
        let (img, _) = decode_image(&buf, Some(hint))?;
        return write_rgba_as_gpd(
            img.width,
            img.height,
            &img.rgba,
            zero_transparent,
            version,
            writer,
        );
    }

    Err(GpdError::UnrecognizedCleanInput {
        prefix: String::from_utf8_lossy(prefix).into_owned(),
    })
}

/// Backward-compatible Git clean filter targeting GPD1 with optional format hint.
pub fn clean_stream_with_hint<R: Read, W: Write>(
    reader: R,
    writer: W,
    zero_transparent: bool,
    format_hint: Option<ImageFormat>,
) -> Result<(), GpdError> {
    clean_stream_with_options(reader, writer, zero_transparent, format_hint, GpdVersion::V1)
}

/// Backward-compatible Git clean filter targeting GPD1.
pub fn clean_stream<R: Read, W: Write>(
    reader: R,
    writer: W,
    zero_transparent: bool,
) -> Result<(), GpdError> {
    clean_stream_with_options(reader, writer, zero_transparent, None, GpdVersion::V1)
}

/// Git smudge filter with GPD1/GPD2 auto-detection, multi-format output, and validated legacy binary passthrough:
/// 1. `GPD 1.0\r` -> returns [`GpdError::CarriageReturnFound`].
/// 2. `GPD2` or `GPD 1.0\n` -> decodes GPD and encodes to `target_format`.
/// 3. Legacy binary passthrough: PNG/QOI magic bytes, validated BMP (`looks_like_valid_bmp`),
///    or validated TGA (`looks_like_valid_tga`) when `target_format == ImageFormat::Tga`.
/// 4. Otherwise returns a parsing/codec error.
pub fn smudge_stream_with_format<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
    target_format: ImageFormat,
    compression: CompressionMode,
) -> Result<(), GpdError> {
    let (magic, read_len) = read_magic_prefix(&mut reader)?;
    let prefix = &magic[..read_len];

    match detect_input_kind(prefix) {
        Some(DetectedInput::Gpd1Crlf) => return Err(GpdError::CarriageReturnFound { line: 1 }),
        Some(DetectedInput::Gpd2 | DetectedInput::Gpd1) => {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(prefix);
            reader.read_to_end(&mut buf)?;
            let (width, height, rgba) = decode_any_gpd_to_rgba8(&buf)?;
            let img = RgbaImage {
                width,
                height,
                rgba,
            };
            return encode_image(&img, target_format, compression, &mut writer);
        }
        Some(DetectedInput::Image(ImageFormat::Png | ImageFormat::Qoi)) => {
            writer.write_all(prefix)?;
            io::copy(&mut reader, &mut writer)?;
            return Ok(());
        }
        Some(DetectedInput::Image(ImageFormat::Bmp)) => {
            // `BM` is only 2 bytes; validate full BMP header/dimensions once before passing through
            // so corrupt/text files starting with "BM" are never silently passed through.
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(prefix);
            reader.read_to_end(&mut buf)?;
            codecs::bmp::validate_bmp(&buf)?;
            writer.write_all(&buf)?;
            return Ok(());
        }
        Some(DetectedInput::Image(ImageFormat::Tga)) | None => {}
    }

    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(prefix);
    reader.read_to_end(&mut buf)?;

    if target_format == ImageFormat::Tga && codecs::tga::validate_tga(&buf).is_ok() {
        writer.write_all(&buf)?;
        return Ok(());
    }

    let (width, height, rgba) = decode_any_gpd_to_rgba8(&buf)?;
    let img = RgbaImage {
        width,
        height,
        rgba,
    };
    encode_image(&img, target_format, compression, &mut writer)
}

/// Backward-compatible Git smudge filter targeting PNG output.
pub fn smudge_stream<R: Read, W: Write>(
    reader: R,
    writer: W,
    compression: CompressionMode,
) -> Result<(), GpdError> {
    smudge_stream_with_format(reader, writer, ImageFormat::Png, compression)
}
