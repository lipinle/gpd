use std::fs;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gpd::{
    CompressionMode, GpdError, GpdVersion, ImageFormat, RgbaImage, clean_stream,
    clean_stream_with_options, decode_any_gpd_to_rgba8, decode_gpd_to_png, decode_gpd_to_rgba8,
    decode_gpd2_to_rgba8, decode_image, decode_png_to_rgba8, decode_png_to_rgba8_with_limit,
    encode_image, encode_png_to_gpd, encode_rgba_to_gpd, encode_rgba_to_gpd_writer,
    encode_rgba_to_gpd2, encode_rgba8_to_png, smudge_stream, verify_any_gpd, verify_gpd,
    verify_gpd_strict, verify_gpd2,
};

fn build_png(
    width: u32,
    height: u32,
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
    data: &[u8],
    palette: Option<&[u8]>,
    trns: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(bit_depth);
        if let Some(pal) = palette {
            encoder.set_palette(pal);
        }
        if let Some(t) = trns {
            encoder.set_trns(t);
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
    }
    out
}

fn assert_png_roundtrip_bit_exact(png_bytes: &[u8], zero_transparent: bool) {
    let (exp_w, exp_h, exp_rgba) = decode_png_to_rgba8(Cursor::new(png_bytes)).unwrap();

    let mut gpd_bytes = Vec::new();
    encode_png_to_gpd(Cursor::new(png_bytes), &mut gpd_bytes, zero_transparent).unwrap();

    // Verify invariants
    assert!(!gpd_bytes.contains(&b'\r'), "CR found in GPD output");
    let header = verify_gpd(&gpd_bytes).unwrap();
    assert_eq!(header.width, exp_w);
    assert_eq!(header.height, exp_h);

    let mut out_png = Vec::new();
    decode_gpd_to_png(&gpd_bytes, CompressionMode::Fast, &mut out_png).unwrap();

    let (got_w, got_h, got_rgba) = decode_png_to_rgba8(Cursor::new(&out_png)).unwrap();
    assert_eq!(got_w, exp_w);
    assert_eq!(got_h, exp_h);

    if zero_transparent {
        let normalized_exp: Vec<u8> = exp_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| if px[3] == 0 { [0, 0, 0, 0] } else { *px })
            .collect();
        assert_eq!(got_rgba, normalized_exp);
    } else {
        assert_eq!(got_rgba, exp_rgba);
    }
}

#[test]
fn roundtrip_rgba8_mixed_and_nonzero_transparent() {
    let w = 4u32;
    let h = 3u32;
    let pixels: Vec<u8> = vec![
        // Row 0: pure transparent, opaque red, semi-transparent, non-zero transparent
        0, 0, 0, 0,   255, 0, 0, 255,   10, 20, 30, 128,   0x12, 0x34, 0x56, 0,
        // Row 1: RLE runs
        255, 255, 255, 255,   255, 255, 255, 255,   255, 255, 255, 255,   0, 0, 0, 255,
        // Row 2: all same semi-transparent
        0xAB, 0xCD, 0xEF, 0x42,   0xAB, 0xCD, 0xEF, 0x42,   0xAB, 0xCD, 0xEF, 0x42,   0xAB, 0xCD, 0xEF, 0x42,
    ];
    let png = build_png(w, h, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, None, None);

    // Lossless mode preserves #12345600
    let gpd = encode_rgba_to_gpd(w, h, &pixels, false).unwrap();
    let text = String::from_utf8(gpd.clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "GPD 1.0");
    assert_eq!(lines[1], "SIZE 4 3");
    assert_eq!(lines[2], "COLOR RGBA8");
    assert_eq!(lines[3], "---");
    assert_eq!(lines[4], "_ #FF0000 #0A141E80 #12345600");
    assert_eq!(lines[5], "3*#FFFFFF #000000");
    assert_eq!(lines[6], "4*#ABCDEF42");
    assert_eq!(lines.len(), 7);

    assert_png_roundtrip_bit_exact(&png, false);

    // --zero-transparent collapses #12345600 to _
    let gpd_zt = encode_rgba_to_gpd(w, h, &pixels, true).unwrap();
    let text_zt = String::from_utf8(gpd_zt).unwrap();
    let lines_zt: Vec<&str> = text_zt.lines().collect();
    assert_eq!(lines_zt[4], "_ #FF0000 #0A141E80 _");

    assert_png_roundtrip_bit_exact(&png, true);
}

#[test]
fn roundtrip_rgb8() {
    let w = 5u32;
    let h = 2u32;
    let rgb = vec![
        10, 20, 30,  10, 20, 30,  40, 50, 60,  70, 80, 90,  70, 80, 90,
        0, 0, 0,     255, 255, 255,  1, 2, 3,  4, 5, 6,     7, 8, 9,
    ];
    let png = build_png(w, h, png::ColorType::Rgb, png::BitDepth::Eight, &rgb, None, None);
    assert_png_roundtrip_bit_exact(&png, false);
}

#[test]
fn roundtrip_grayscale_and_grayscale_alpha() {
    // 8-bit Grayscale
    let gray8 = vec![0, 64, 128, 255, 255, 128, 64, 0, 17];
    let png_g8 = build_png(3, 3, png::ColorType::Grayscale, png::BitDepth::Eight, &gray8, None, None);
    assert_png_roundtrip_bit_exact(&png_g8, false);

    // 1-bit Grayscale (4 pixels wide -> 1 byte per row)
    let gray1 = vec![0b1010_0000, 0b0101_0000];
    let png_g1 = build_png(4, 2, png::ColorType::Grayscale, png::BitDepth::One, &gray1, None, None);
    assert_png_roundtrip_bit_exact(&png_g1, false);

    // 8-bit GrayscaleAlpha
    let ga = vec![10, 255, 20, 0, 30, 128, 255, 200];
    let png_ga = build_png(2, 2, png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, &ga, None, None);
    assert_png_roundtrip_bit_exact(&png_ga, false);
}

#[test]
fn roundtrip_indexed_with_trns() {
    // 4-color palette + tRNS alpha table
    let palette = [
        0, 0, 0,       // idx 0
        255, 0, 0,     // idx 1
        0, 255, 0,     // idx 2
        10, 20, 30,    // idx 3
    ];
    let trns = [0, 255, 128, 0]; // idx 0 = transparent (0,0,0,0), idx 3 = non-zero RGB transparent
    let indices = [0, 1, 2, 3, 3, 2, 1, 0];
    let png = build_png(
        4,
        2,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        &indices,
        Some(&palette),
        Some(&trns),
    );
    assert_png_roundtrip_bit_exact(&png, false);
}

#[test]
fn roundtrip_16bit_png() {
    // 16-bit RGBA PNG (big-endian u16 samples) -> STRIP_16 truncates to high byte (MSB)
    let samples: Vec<u16> = vec![
        0x1234, 0x5678, 0x9ABC, 0xFFFF,
        0x0000, 0x0000, 0x0000, 0x0000,
        0xABCD, 0xEF01, 0x2345, 0x8000,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
    ];
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
    let png = build_png(2, 2, png::ColorType::Rgba, png::BitDepth::Sixteen, &bytes, None, None);

    let mut gpd_bytes = Vec::new();
    encode_png_to_gpd(Cursor::new(&png), &mut gpd_bytes, false).unwrap();
    let mut out_png = Vec::new();
    decode_gpd_to_png(&gpd_bytes, CompressionMode::Fast, &mut out_png).unwrap();

    let (got_w, got_h, got_rgba) = decode_png_to_rgba8(Cursor::new(&out_png)).unwrap();
    assert_eq!((got_w, got_h), (2, 2));
    assert_eq!(
        got_rgba,
        vec![
            0x12, 0x56, 0x9A, 0xFF,
            0x00, 0x00, 0x00, 0x00,
            0xAB, 0xEF, 0x23, 0x80,
            0xFF, 0xFF, 0xFF, 0xFF,
        ]
    );
}

#[test]
fn roundtrip_1x1_and_all_transparent() {
    for px in [[0, 0, 0, 0], [255, 0, 170, 255], [17, 34, 51, 68]] {
        let png = build_png(1, 1, png::ColorType::Rgba, png::BitDepth::Eight, &px, None, None);
        assert_png_roundtrip_bit_exact(&png, false);
    }

    // All transparent 10x5
    let all_zero = vec![0u8; 10 * 5 * 4];
    let gpd = encode_rgba_to_gpd(10, 5, &all_zero, false).unwrap();
    let text = String::from_utf8(gpd.clone()).unwrap();
    for line in text.lines().skip(4) {
        assert_eq!(line, "10*_");
    }
    let (w, h, decoded) = decode_gpd_to_rgba8(&gpd).unwrap();
    assert_eq!((w, h), (10, 5));
    assert_eq!(decoded, all_zero);
}

#[test]
fn roundtrip_random_noise_parallel() {
    // 200x120 = 24,000 pixels -> exercises the parallel Rayon code paths
    let w = 200u32;
    let h = 120u32;
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for chunk in rgba.as_chunks_mut::<4>().0.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk[0] = (state & 0xFF) as u8;
        chunk[1] = ((state >> 8) & 0xFF) as u8;
        chunk[2] = ((state >> 16) & 0xFF) as u8;
        chunk[3] = ((state >> 24) & 0xFF) as u8;
    }

    let mut png = Vec::new();
    encode_rgba8_to_png(w, h, &rgba, CompressionMode::Fast, &mut png).unwrap();
    assert_png_roundtrip_bit_exact(&png, false);

    // Verify deterministic PNG output (no tIME chunk, identical bytes across runs)
    let gpd = encode_rgba_to_gpd(w, h, &rgba, false).unwrap();
    let mut png_a = Vec::new();
    let mut png_b = Vec::new();
    decode_gpd_to_png(&gpd, CompressionMode::Fast, &mut png_a).unwrap();
    decode_gpd_to_png(&gpd, CompressionMode::Fast, &mut png_b).unwrap();
    assert_eq!(png_a, png_b);
    assert!(
        !png_a.windows(4).any(|w| w == b"tIME"),
        "PNG output must not contain tIME chunk"
    );
}

#[test]
fn zero_cascading_diff_on_middle_pixel_edit() {
    let w = 64u32;
    let h = 32u32;
    let mut rgba_a = vec![255u8; (w * h * 4) as usize];
    let mut rgba_b = rgba_a.clone();

    // Edit 2 pixels in row 15 only
    let row15_px10 = (15 * w as usize + 10) * 4;
    rgba_b[row15_px10..row15_px10 + 4].copy_from_slice(&[255, 0, 0, 255]);
    rgba_b[row15_px10 + 4..row15_px10 + 8].copy_from_slice(&[0, 255, 0, 255]);

    // Also ensure row 0 is identical in both
    rgba_a[0..4].copy_from_slice(&[1, 2, 3, 255]);
    rgba_b[0..4].copy_from_slice(&[1, 2, 3, 255]);

    let gpd_a = String::from_utf8(encode_rgba_to_gpd(w, h, &rgba_a, false).unwrap()).unwrap();
    let gpd_b = String::from_utf8(encode_rgba_to_gpd(w, h, &rgba_b, false).unwrap()).unwrap();

    let lines_a: Vec<&str> = gpd_a.lines().collect();
    let lines_b: Vec<&str> = gpd_b.lines().collect();
    assert_eq!(lines_a.len(), lines_b.len());

    let changed_indices: Vec<usize> = lines_a
        .iter()
        .zip(lines_b.iter())
        .enumerate()
        .filter_map(|(idx, (a, b))| if a != b { Some(idx) } else { None })
        .collect();

    // Header (0..4) + row 15 (line index 4 + 15 = 19)
    assert_eq!(changed_indices, vec![19]);
}

#[test]
fn verify_and_decode_reject_malformed_gpd() {
    let invalid_cases: &[(&str, &[u8])] = &[
        ("crlf", b"GPD 1.0\r\nSIZE 1 1\r\nCOLOR RGBA8\r\n---\r\n_\r\n"),
        ("wrong_magic", b"GPD 2.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n"),
        ("zero_width", b"GPD 1.0\nSIZE 0 1\nCOLOR RGBA8\n---\n_\n"),
        ("bad_size", b"GPD 1.0\nSIZE 1\nCOLOR RGBA8\n---\n_\n"),
        ("bad_color", b"GPD 1.0\nSIZE 1 1\nCOLOR RGB8\n---\n_\n"),
        ("bad_sep", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n===\n_\n"),
        ("too_few_rows", b"GPD 1.0\nSIZE 1 2\nCOLOR RGBA8\n---\n_\n"),
        ("too_many_rows", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n_\n"),
        ("extra_blank_line", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n\n"),
        ("row_too_short", b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_\n"),
        ("row_too_long", b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n3*_\n"),
        ("zero_rle", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n0*_\n"),
        ("leading_zero_rle", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n01*_\n"),
        ("missing_star_rle", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n2_\n"),
        ("short_hex", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#FFF\n"),
        ("bad_hex_char", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#GGGGGG\n"),
        ("bad_hex_len_7", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#1234567\n"),
        ("bad_underscore", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_x\n"),
        ("trailing_space", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_ \n"),
        ("leading_space", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n _\n"),
        ("double_space", b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_  _\n"),
    ];

    for (name, input) in invalid_cases {
        let v_res = verify_gpd(input);
        assert!(v_res.is_err(), "verify_gpd unexpectedly accepted `{name}`");
        let d_res = decode_gpd_to_rgba8(input);
        assert!(
            d_res.is_err(),
            "decode_gpd_to_rgba8 unexpectedly accepted `{name}`"
        );
    }

    // Check specific error variants for representative failures
    assert!(matches!(
        verify_gpd(b"GPD 1.0\r\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n"),
        Err(GpdError::CarriageReturnFound { line: 1 })
    ));
    assert!(matches!(
        verify_gpd(b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_\n"),
        Err(GpdError::RowWidthMismatch {
            line: 5,
            expected: 2,
            actual: 1
        })
    ));
}

#[test]
fn clean_smart_passthrough_library_and_cli() {
    let pixels = vec![
        0, 0, 0, 0, 255, 0, 0, 255, 0x12, 0x34, 0x56, 0, 255, 255, 255, 255,
    ];
    let png = build_png(2, 2, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, None, None);
    let expected_gpd = encode_rgba_to_gpd(2, 2, &pixels, false).unwrap();

    // 1. PNG signature input -> encoded GPD
    let mut out_from_png = Vec::new();
    clean_stream(Cursor::new(&png), &mut out_from_png, false).unwrap();
    assert_eq!(out_from_png, expected_gpd);

    // 2. Valid GPD 1.0\n input -> verified, canonicalized, and passed through
    let mut out_from_gpd = Vec::new();
    clean_stream(Cursor::new(&expected_gpd), &mut out_from_gpd, false).unwrap();
    assert_eq!(out_from_gpd, expected_gpd);

    // 2b. Non-canonical GPD (lowercase hex, 1*, #00000000, #RRGGBBFF, unmerged runs) -> auto-canonicalized
    let non_canonical_gpd = b"GPD 1.0\nSIZE 5 1\nCOLOR RGBA8\n---\n#00000000 1*_ #ff0000 #00FF00FF #00FF00\n";
    let mut canonicalized = Vec::new();
    clean_stream(Cursor::new(non_canonical_gpd), &mut canonicalized, false).unwrap();
    assert_eq!(
        String::from_utf8(canonicalized.clone()).unwrap(),
        "GPD 1.0\nSIZE 5 1\nCOLOR RGBA8\n---\n2*_ #FF0000 2*#00FF00\n"
    );
    verify_gpd_strict(&canonicalized).unwrap();

    // 3. GPD 1.0\n with unresolved Git conflict markers -> fails cleanly
    let conflicted_gpd = b"GPD 1.0\nSIZE 2 2\nCOLOR RGBA8\n---\n<<<<<<< HEAD\n_ #FF0000\n=======\n_ #00FF00\n>>>>>>> feature\n#12345600 #FFFFFF\n";
    let mut out_err = Vec::new();
    let err = clean_stream(Cursor::new(conflicted_gpd), &mut out_err, false).unwrap_err();
    assert!(
        matches!(err, GpdError::RowCountMismatch { .. } | GpdError::InvalidColorToken { .. }),
        "unexpected error variant: {err}"
    );
    assert!(out_err.is_empty());

    // 4. Conflict marker on line 1 / unrecognized header -> fails with UnrecognizedCleanInput
    let header_conflict = b"<<<<<<< HEAD\nGPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n_\n";
    let err_hdr = clean_stream(Cursor::new(header_conflict), &mut out_err, false).unwrap_err();
    assert!(matches!(err_hdr, GpdError::UnrecognizedCleanInput { .. }));

    // 5. Broken GPD (width mismatch) -> fails
    let broken_gpd = b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_\n";
    let err_broken = clean_stream(Cursor::new(broken_gpd), &mut out_err, false).unwrap_err();
    assert!(matches!(err_broken, GpdError::RowWidthMismatch { .. }));

    // 6. CLI `gpd clean` subprocess checks (default v2 + explicit v1 canonicalization + conflicted GPD exit != 0)
    let bin = env!("CARGO_BIN_EXE_gpd");

    let run_cli_clean = |extra_args: &[&str], input: &[u8]| {
        let mut child = Command::new(bin)
            .arg("clean")
            .args(extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        child.wait_with_output().unwrap()
    };

    // Default `gpd clean` targets GPD2 binary
    let cli_default_v2 = run_cli_clean(&[], &png);
    assert!(cli_default_v2.status.success());
    assert!(cli_default_v2.stdout.starts_with(b"GPD2"));
    assert_eq!(decode_gpd2_to_rgba8(&cli_default_v2.stdout).unwrap().2, pixels);

    // Explicit `--gpd-version v1` produces canonical GPD1 text
    let cli_png = run_cli_clean(&["--gpd-version", "v1"], &png);
    assert!(cli_png.status.success());
    assert_eq!(cli_png.stdout, expected_gpd);

    let cli_gpd = run_cli_clean(&["--gpd-version", "v1"], &expected_gpd);
    assert!(cli_gpd.status.success());
    assert_eq!(cli_gpd.stdout, expected_gpd);

    let cli_non_canon = run_cli_clean(&["--gpd-version", "v1"], non_canonical_gpd);
    assert!(cli_non_canon.status.success());
    assert_eq!(cli_non_canon.stdout, canonicalized);

    let cli_conflict = run_cli_clean(&[], conflicted_gpd);
    assert!(!cli_conflict.status.success());
    let stderr_text = String::from_utf8_lossy(&cli_conflict.stderr);
    assert!(
        stderr_text.contains("gpd clean failed"),
        "expected descriptive error on stderr, got: {stderr_text}"
    );
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn oom_crafted_size_rejected_without_allocating() {
    let crafted = b"GPD 1.0\nSIZE 1 1000000000\nCOLOR RGBA8\n---\n_\n";
    assert!(matches!(
        verify_gpd(crafted),
        Err(GpdError::RowCountMismatch { .. })
    ));
    assert!(matches!(
        verify_gpd_strict(crafted),
        Err(GpdError::RowCountMismatch { .. })
    ));
    assert!(matches!(
        decode_gpd_to_rgba8(crafted),
        Err(GpdError::RowCountMismatch { .. })
    ));
}

#[test]
fn public_api_buffer_length_mismatch_returns_error() {
    let short_buf = [0u8; 4]; // expected 16 bytes for 2x2
    assert!(matches!(
        encode_rgba_to_gpd(2, 2, &short_buf, false),
        Err(GpdError::BufferLengthMismatch {
            expected: 16,
            actual: 4
        })
    ));

    let mut out = Vec::new();
    assert!(matches!(
        encode_rgba_to_gpd_writer(2, 2, &short_buf, false, &mut out),
        Err(GpdError::BufferLengthMismatch {
            expected: 16,
            actual: 4
        })
    ));

    assert!(matches!(
        encode_rgba8_to_png(2, 2, &short_buf, CompressionMode::Fast, &mut out),
        Err(GpdError::BufferLengthMismatch {
            expected: 16,
            actual: 4
        })
    ));
}

#[test]
fn verify_strict_vs_permissive_cli_and_lib() {
    let non_canonical_cases: &[(&str, &[u8])] = &[
        ("lowercase_hex", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#ff00aa\n"),
        ("one_star_prefix", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n1*#FF00AA\n"),
        ("zero_alpha_hex", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#00000000\n"),
        ("opaque_eight_hex", b"GPD 1.0\nSIZE 1 1\nCOLOR RGBA8\n---\n#112233FF\n"),
        ("unmerged_adjacent", b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_ _\n"),
    ];

    let bin = env!("CARGO_BIN_EXE_gpd");

    for (name, input) in non_canonical_cases {
        assert!(
            verify_gpd(input).is_ok(),
            "permissive verify should accept `{name}`"
        );
        assert!(
            matches!(
                verify_gpd_strict(input),
                Err(GpdError::NonCanonicalToken { .. })
            ),
            "strict verify must reject `{name}`"
        );

        let mut perm_child = Command::new(bin)
            .args(["verify", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        perm_child.stdin.take().unwrap().write_all(input).unwrap();
        let perm_out = perm_child.wait_with_output().unwrap();
        assert!(perm_out.status.success(), "CLI permissive verify failed for `{name}`");

        let mut strict_child = Command::new(bin)
            .args(["verify", "--strict", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        strict_child.stdin.take().unwrap().write_all(input).unwrap();
        let strict_out = strict_child.wait_with_output().unwrap();
        assert!(!strict_out.status.success(), "CLI strict verify unexpectedly passed for `{name}`");
    }
}

#[test]
fn smudge_passthrough_raw_png_and_legacy_git_repo() {
    let pixels = vec![10, 20, 30, 255, 0, 0, 0, 0];
    let raw_png = build_png(2, 1, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, None, None);

    // 1. Library `smudge_stream` passes raw PNG through byte-for-byte
    let mut out = Vec::new();
    smudge_stream(Cursor::new(&raw_png), &mut out, CompressionMode::Fast).unwrap();
    assert_eq!(out, raw_png);

    // 2. CLI `gpd smudge` passes raw PNG through byte-for-byte
    let bin = env!("CARGO_BIN_EXE_gpd");
    let mut child = Command::new(bin)
        .arg("smudge")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&raw_png).unwrap();
    let cli_out = child.wait_with_output().unwrap();
    assert!(cli_out.status.success());
    assert_eq!(cli_out.stdout, raw_png);

    // 3. Legacy Git repo check: commit raw PNG before filter, then configure filter & checkout legacy commit
    let dir = TempDirGuard::new("gpd_legacy_repo");
    let bin_dir = std::path::Path::new(bin).parent().unwrap();
    let old_path = std::env::var("PATH").unwrap_or_default();
    let test_path = format!("{}:{old_path}", bin_dir.display());

    let run_git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        cmd.args(args).current_dir(&dir.0).env("PATH", &test_path);
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                cmd.env_remove(k);
            }
        }
        cmd.output().unwrap()
    };

    assert!(run_git(&["init"]).status.success());
    assert!(run_git(&["config", "user.email", "test@example.com"]).status.success());
    assert!(run_git(&["config", "user.name", "Tester"]).status.success());

    let legacy_png_path = dir.0.join("legacy.png");
    fs::write(&legacy_png_path, &raw_png).unwrap();
    assert!(run_git(&["add", "legacy.png"]).status.success());
    assert!(run_git(&["commit", "-m", "legacy binary png"]).status.success());

    // Now apply gpd filter via `gpd init-git --apply`
    let mut init_cmd = Command::new(bin);
    init_cmd
        .args(["init-git", "--apply"])
        .current_dir(&dir.0)
        .env("PATH", &test_path);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_cmd.env_remove(k);
        }
    }
    assert!(init_cmd.status().unwrap().success());

    // Delete working-tree legacy.png and restore via `git checkout -- legacy.png` (triggers `gpd smudge` on legacy PNG blob)
    fs::remove_file(&legacy_png_path).unwrap();
    let co = run_git(&["checkout", "--", "legacy.png"]);
    assert!(
        co.status.success(),
        "checkout failed: {}",
        String::from_utf8_lossy(&co.stderr)
    );
    assert_eq!(fs::read(&legacy_png_path).unwrap(), raw_png);
}

#[test]
fn cli_encode_self_overwrite_protection_and_subcommands() {
    let dir = TempDirGuard::new("gpd_cli_tests");
    let bin = env!("CARGO_BIN_EXE_gpd");

    let pixels = vec![0x12, 0x34, 0x56, 0, 255, 0, 0, 255];
    let png = build_png(2, 1, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, None, None);

    // 1. `gpd encode pic.gpd` (non-PNG file whose implicit output equals input) must NOT truncate pic.gpd
    let pic_gpd = dir.0.join("pic.gpd");
    let original_gpd = b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n#12345600 #FF0000\n";
    fs::write(&pic_gpd, original_gpd).unwrap();
    let bad_enc = Command::new(bin).args(["encode"]).arg(&pic_gpd).output().unwrap();
    assert!(!bad_enc.status.success());
    assert_eq!(
        fs::read(&pic_gpd).unwrap(),
        original_gpd,
        "failed `gpd encode pic.gpd` must never truncate input file"
    );

    // 2. `gpd encode a.png a.png` (same input & output path) succeeds without truncating before read (default v2)
    let same_png = dir.0.join("a.png");
    fs::write(&same_png, &png).unwrap();
    let self_enc = Command::new(bin)
        .args(["encode"])
        .arg(&same_png)
        .arg(&same_png)
        .output()
        .unwrap();
    assert!(
        self_enc.status.success(),
        "self-overwrite encode failed: {}",
        String::from_utf8_lossy(&self_enc.stderr)
    );
    let self_enc_bytes = fs::read(&same_png).unwrap();
    assert!(self_enc_bytes.starts_with(b"GPD2"));
    assert_eq!(decode_gpd2_to_rgba8(&self_enc_bytes).unwrap().2, pixels);

    // 3. `gpd encode --gpd-version v1` implicit output + `--zero-transparent`
    let src_png = dir.0.join("sprite.png");
    let implicit_gpd = dir.0.join("sprite.gpd");
    fs::write(&src_png, &png).unwrap();
    let enc_zt = Command::new(bin)
        .args(["encode", "--gpd-version", "v1", "--zero-transparent"])
        .arg(&src_png)
        .output()
        .unwrap();
    assert!(enc_zt.status.success());
    assert_eq!(
        fs::read_to_string(&implicit_gpd).unwrap(),
        "GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n_ #FF0000\n"
    );

    // 4. `gpd decode` with `--compression best` and `--compression default` + implicit output
    for comp in ["best", "default"] {
        let dec = Command::new(bin)
            .args(["decode", "--compression", comp])
            .arg(&implicit_gpd)
            .output()
            .unwrap();
        assert!(dec.status.success());
        let decoded_png = fs::read(&src_png).unwrap();
        let (w, h, rgba) = decode_png_to_rgba8(Cursor::new(&decoded_png)).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(rgba, vec![0, 0, 0, 0, 255, 0, 0, 255]);
    }

    // 5. `gpd init-git --apply` does not duplicate existing `*.png filter=gpd diff=gpd`
    let repo_dir = dir.0.join("attr_repo");
    fs::create_dir_all(&repo_dir).unwrap();
    let run_git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        cmd.args(args).current_dir(&repo_dir);
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                cmd.env_remove(k);
            }
        }
        assert!(cmd.status().unwrap().success());
    };
    run_git(&["init"]);
    let gitattr_path = repo_dir.join(".gitattributes");
    let initial_attr = "# comment *.png filter=gpd\n*.png filter=gpd diff=gpd\n";
    fs::write(&gitattr_path, initial_attr).unwrap();

    let mut init_cmd = Command::new(bin);
    init_cmd.args(["init-git", "--apply"]).current_dir(&repo_dir);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_cmd.env_remove(k);
        }
    }
    assert!(init_cmd.status().unwrap().success());
    assert_eq!(fs::read_to_string(&gitattr_path).unwrap(), initial_attr);
}

#[test]
fn cli_decode_self_overwrite_protection() {
    let dir = TempDirGuard::new("gpd_decode_protect");
    let bin = env!("CARGO_BIN_EXE_gpd");

    let pixels = vec![10, 20, 30, 255, 255, 0, 0, 255];
    let png = build_png(2, 1, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, None, None);

    // 1. `gpd decode photo.png` (already binary PNG, implicit output == input) must NOT truncate
    let photo_png = dir.0.join("photo.png");
    fs::write(&photo_png, &png).unwrap();
    let bad_dec = Command::new(bin).args(["decode"]).arg(&photo_png).output().unwrap();
    assert!(!bad_dec.status.success());
    assert_eq!(
        fs::read(&photo_png).unwrap(),
        png,
        "failed `gpd decode photo.png` must never truncate source PNG"
    );

    // 2. `gpd decode bad.gpd bad.gpd` (conflicted GPD, explicit output == input) must NOT truncate
    let bad_gpd = dir.0.join("bad.gpd");
    let conflicted = b"GPD 1.0\nSIZE 2 1\nCOLOR RGBA8\n---\n<<<<<<< HEAD\n_ #FF0000\n=======\n_ #00FF00\n>>>>>>> main\n";
    fs::write(&bad_gpd, conflicted).unwrap();
    let bad_in_place = Command::new(bin)
        .args(["decode"])
        .arg(&bad_gpd)
        .arg(&bad_gpd)
        .output()
        .unwrap();
    assert!(!bad_in_place.status.success());
    assert_eq!(
        fs::read(&bad_gpd).unwrap(),
        conflicted,
        "failed `gpd decode bad.gpd bad.gpd` must never truncate conflicted GPD"
    );

    // 3. `gpd decode ui.png ui.png` with valid resolved GPD text succeeds in-place
    let resolved_ui = dir.0.join("ui.png");
    let valid_gpd = encode_rgba_to_gpd(2, 1, &pixels, false).unwrap();
    fs::write(&resolved_ui, &valid_gpd).unwrap();
    let ok_in_place = Command::new(bin)
        .args(["decode"])
        .arg(&resolved_ui)
        .arg(&resolved_ui)
        .output()
        .unwrap();
    assert!(
        ok_in_place.status.success(),
        "valid in-place decode failed: {}",
        String::from_utf8_lossy(&ok_in_place.stderr)
    );
    let restored_png = fs::read(&resolved_ui).unwrap();
    let (w, h, got_rgba) = decode_png_to_rgba8(Cursor::new(&restored_png)).unwrap();
    assert_eq!((w, h), (2, 1));
    assert_eq!(got_rgba, pixels);
}

#[test]
fn empty_scanline_and_crlf_stream_errors_are_accurate() {
    // Empty second scanline reports RowWidthMismatch on line 6 (not RowCountMismatch 2 vs 2)
    let empty_row2 = b"GPD 1.0\nSIZE 1 2\nCOLOR RGBA8\n---\n_\n\n";
    assert!(matches!(
        verify_gpd(empty_row2),
        Err(GpdError::RowWidthMismatch {
            line: 6,
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        decode_gpd_to_rgba8(empty_row2),
        Err(GpdError::RowWidthMismatch {
            line: 6,
            expected: 1,
            actual: 0
        })
    ));

    // CRLF GPD in clean_stream and smudge_stream explicitly reports CarriageReturnFound
    let crlf_gpd = b"GPD 1.0\r\nSIZE 1 1\r\nCOLOR RGBA8\r\n---\r\n_\r\n";
    let mut out = Vec::new();
    assert!(matches!(
        clean_stream(Cursor::new(crlf_gpd), &mut out, false),
        Err(GpdError::CarriageReturnFound { line: 1 })
    ));
    assert!(matches!(
        smudge_stream(Cursor::new(crlf_gpd), &mut out, CompressionMode::Fast),
        Err(GpdError::CarriageReturnFound { line: 1 })
    ));

    // CLI clean & smudge stderr mention carriage return
    let bin = env!("CARGO_BIN_EXE_gpd");
    for subcmd in ["clean", "smudge"] {
        let mut child = Command::new(bin)
            .arg(subcmd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(crlf_gpd).unwrap();
        let res = child.wait_with_output().unwrap();
        assert!(!res.status.success());
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("carriage return"),
            "`gpd {subcmd}` stderr should report carriage return, got: {stderr}"
        );
    }
}

fn make_mixed_test_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let mut state: u64 = 0xCAFE_BABE_1234_5678;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 4;
            if y == 0 {
                // UI solid header
                rgba[off..off + 4].copy_from_slice(&[30, 41, 59, 255]);
            } else if y == 1 && x < (w as usize) / 2 {
                // Pure transparent
                rgba[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            } else if y == 1 {
                // Non-zero RGB transparent (#12345600)
                rgba[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]);
            } else if y < 6 {
                // Semi-transparent UI blocks
                let color = if x % 8 < 4 {
                    [37, 99, 235, 180]
                } else {
                    [255, 255, 255, 255]
                };
                rgba[off..off + 4].copy_from_slice(&color);
            } else {
                // Random noise rows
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
        }
    }
    rgba
}

#[test]
fn roundtrip_all_formats_and_cross_format_chain() {
    let w = 64u32;
    let h = 24u32;
    let rgba = make_mixed_test_rgba(w, h);
    let img = RgbaImage {
        width: w,
        height: h,
        rgba: rgba.clone(),
    };

    // 1. Direct roundtrip Format <-> GPD for PNG, QOI, TGA (fast & default), BMP
    let cases = [
        (ImageFormat::Png, CompressionMode::Fast),
        (ImageFormat::Qoi, CompressionMode::Fast),
        (ImageFormat::Tga, CompressionMode::Fast),
        (ImageFormat::Tga, CompressionMode::Default),
        (ImageFormat::Bmp, CompressionMode::Fast),
    ];

    for (fmt, comp) in cases {
        let mut encoded = Vec::new();
        encode_image(&img, fmt, comp, &mut encoded).unwrap();

        let (dec_img, detected) = decode_image(&encoded, Some(fmt)).unwrap();
        assert_eq!(detected, fmt);
        assert_eq!(dec_img, img, "direct codec roundtrip mismatch for {fmt}");

        let gpd = encode_rgba_to_gpd(dec_img.width, dec_img.height, &dec_img.rgba, false).unwrap();
        verify_gpd_strict(&gpd).unwrap();

        let (gw, gh, grgba) = decode_gpd_to_rgba8(&gpd).unwrap();
        let mut re_encoded = Vec::new();
        encode_image(
            &RgbaImage {
                width: gw,
                height: gh,
                rgba: grgba,
            },
            fmt,
            comp,
            &mut re_encoded,
        )
        .unwrap();

        let (final_img, _) = decode_image(&re_encoded, Some(fmt)).unwrap();
        assert_eq!(final_img, img, "GPD roundtrip mismatch for {fmt}");
    }

    // 2. Cross-format chain: PNG -> GPD -> QOI -> GPD -> TGA -> GPD -> BMP -> GPD -> PNG
    let mut cur_bytes = Vec::new();
    encode_image(&img, ImageFormat::Png, CompressionMode::Fast, &mut cur_bytes).unwrap();

    let chain = [
        (ImageFormat::Png, ImageFormat::Qoi, CompressionMode::Fast),
        (ImageFormat::Qoi, ImageFormat::Tga, CompressionMode::Default),
        (ImageFormat::Tga, ImageFormat::Bmp, CompressionMode::Fast),
        (ImageFormat::Bmp, ImageFormat::Png, CompressionMode::Fast),
    ];

    for (in_fmt, out_fmt, comp) in chain {
        let (decoded, det) = decode_image(&cur_bytes, Some(in_fmt)).unwrap();
        assert_eq!(det, in_fmt);
        let gpd = encode_rgba_to_gpd(decoded.width, decoded.height, &decoded.rgba, false).unwrap();
        let (gw, gh, grgba) = decode_gpd_to_rgba8(&gpd).unwrap();
        cur_bytes.clear();
        encode_image(
            &RgbaImage {
                width: gw,
                height: gh,
                rgba: grgba,
            },
            out_fmt,
            comp,
            &mut cur_bytes,
        )
        .unwrap();
    }

    let (end_img, end_fmt) = decode_image(&cur_bytes, None).unwrap();
    assert_eq!(end_fmt, ImageFormat::Png);
    assert_eq!(end_img, img, "cross-format chain was not 100% bit-exact");
}

#[test]
fn git_end_to_end_multi_format_diff_and_legacy_passthrough() {
    let dir = TempDirGuard::new("gpd_multi_git");
    let bin = env!("CARGO_BIN_EXE_gpd");
    let bin_dir = std::path::Path::new(bin).parent().unwrap();
    let old_path = std::env::var("PATH").unwrap_or_default();
    let test_path = format!("{}:{old_path}", bin_dir.display());

    let run_git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        cmd.args(args).current_dir(&dir.0).env("PATH", &test_path);
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                cmd.env_remove(k);
            }
        }
        cmd.output().unwrap()
    };

    assert!(run_git(&["init"]).status.success());
    assert!(run_git(&["config", "user.email", "test@example.com"]).status.success());
    assert!(run_git(&["config", "user.name", "Tester"]).status.success());

    let w = 16u32;
    let h = 8u32;
    let mut v1_rgba = vec![255u8; (w * h * 4) as usize];
    for px in v1_rgba[0..(w as usize * 4)].as_chunks_mut::<4>().0 {
        *px = [0, 0, 0, 0];
    }
    let mut v2_rgba = v1_rgba.clone();
    // Edit row 4 (1-based line 9 in GPD), pixels 3..5
    let edit_off = (4 * w as usize + 3) * 4;
    v2_rgba[edit_off..edit_off + 4].copy_from_slice(&[255, 0, 0, 255]);
    v2_rgba[edit_off + 4..edit_off + 8].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]);

    let img_v1 = RgbaImage {
        width: w,
        height: h,
        rgba: v1_rgba.clone(),
    };
    let img_v2 = RgbaImage {
        width: w,
        height: h,
        rgba: v2_rgba.clone(),
    };

    // Files including a TGA with spaces in filename to test `%f` quoting
    let files = [
        ("legacy.png", "asset.png", ImageFormat::Png, CompressionMode::Fast),
        ("legacy.qoi", "asset.qoi", ImageFormat::Qoi, CompressionMode::Fast),
        ("my legacy.tga", "my sprite.tga", ImageFormat::Tga, CompressionMode::Default),
        ("legacy.bmp", "asset.bmp", ImageFormat::Bmp, CompressionMode::Fast),
    ];

    // 1. Commit legacy binary images BEFORE enabling gpd filter
    let mut legacy_bytes = Vec::new();
    for (legacy_name, _, fmt, comp) in files {
        let mut buf = Vec::new();
        encode_image(&img_v1, fmt, comp, &mut buf).unwrap();
        fs::write(dir.0.join(legacy_name), &buf).unwrap();
        legacy_bytes.push((legacy_name, buf));
        assert!(run_git(&["add", legacy_name]).status.success());
    }
    assert!(run_git(&["commit", "-m", "legacy binary assets"]).status.success());

    // 2. Enable multi-format gpd v1 (text diff) filter via `gpd init-git --apply --gpd-version v1 --no-diff-driver --formats png,qoi,tga,bmp`
    let mut init_cmd = Command::new(bin);
    init_cmd
        .args([
            "init-git",
            "--apply",
            "--gpd-version",
            "v1",
            "--no-diff-driver",
            "--formats",
            "png,qoi,tga,bmp",
        ])
        .current_dir(&dir.0)
        .env("PATH", &test_path);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_cmd.env_remove(k);
        }
    }
    let init_out = init_cmd.output().unwrap();
    assert!(
        init_out.status.success(),
        "init-git failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    // 3. Delete legacy working-tree files and checkout -> verifies smudge passthrough for all 4 formats
    for (legacy_name, expected_raw) in &legacy_bytes {
        let path = dir.0.join(legacy_name);
        fs::remove_file(&path).unwrap();
        let co = run_git(&["checkout", "--", legacy_name]);
        assert!(
            co.status.success(),
            "legacy checkout failed for `{legacy_name}`: {}",
            String::from_utf8_lossy(&co.stderr)
        );
        assert_eq!(
            &fs::read(&path).unwrap(),
            expected_raw,
            "legacy passthrough bytes differed for `{legacy_name}`"
        );
    }

    // 4. Commit v1 images under gpd filter, then overwrite with v2 and check `git diff`
    assert!(run_git(&["add", ".gitattributes"]).status.success());
    for (_, name, fmt, comp) in files {
        let mut buf = Vec::new();
        encode_image(&img_v1, fmt, comp, &mut buf).unwrap();
        fs::write(dir.0.join(name), &buf).unwrap();
        let add = run_git(&["add", name]);
        assert!(
            add.status.success(),
            "git add failed for `{name}`: {}",
            String::from_utf8_lossy(&add.stderr)
        );
    }
    assert!(run_git(&["commit", "-m", "gpd tracked v1"]).status.success());

    for (_, name, fmt, comp) in files {
        let mut buf = Vec::new();
        encode_image(&img_v2, fmt, comp, &mut buf).unwrap();
        fs::write(dir.0.join(name), &buf).unwrap();

        let diff = run_git(&["--no-pager", "diff", "--unified=0", "--", name]);
        assert!(
            diff.status.success(),
            "git diff failed for `{name}`: {}",
            String::from_utf8_lossy(&diff.stderr)
        );
        let diff_str = String::from_utf8_lossy(&diff.stdout);
        assert!(
            diff_str.contains("@@ -9 +9 @@"),
            "expected single-line diff on line 9 for `{name}`, got:\n{diff_str}"
        );
        assert!(
            diff_str.contains("+3*#FFFFFF #FF0000 #12345600 11*#FFFFFF"),
            "unexpected diff content for `{name}`, got:\n{diff_str}"
        );

        // Also test smudge roundtrip via checkout back to v1
        let co = run_git(&["checkout", "--", name]);
        assert!(co.status.success());
        let restored = fs::read(dir.0.join(name)).unwrap();
        let (dec, det_fmt) = decode_image(&restored, Some(fmt)).unwrap();
        assert_eq!(det_fmt, fmt);
        assert_eq!(dec, img_v1, "smudged checkout mismatch for `{name}`");
    }
}

#[test]
fn cli_multi_format_data_loss_guards() {
    let dir = TempDirGuard::new("gpd_multi_guard");
    let bin = env!("CARGO_BIN_EXE_gpd");

    let img = RgbaImage {
        width: 2,
        height: 1,
        rgba: vec![255, 0, 0, 255, 0x12, 0x34, 0x56, 0],
    };

    for (ext, fmt) in [
        ("qoi", ImageFormat::Qoi),
        ("tga", ImageFormat::Tga),
        ("bmp", ImageFormat::Bmp),
    ] {
        let mut raw = Vec::new();
        encode_image(&img, fmt, CompressionMode::Fast, &mut raw).unwrap();

        // 1. `gpd decode image.<ext>` on binary image (implicit output == input) must NOT truncate
        let img_path = dir.0.join(format!("photo.{ext}"));
        fs::write(&img_path, &raw).unwrap();
        let bad_dec = Command::new(bin)
            .args(["decode"])
            .arg(&img_path)
            .arg(&img_path)
            .output()
            .unwrap();
        assert!(!bad_dec.status.success());
        assert_eq!(
            fs::read(&img_path).unwrap(),
            raw,
            "failed decode must not truncate `{ext}` image"
        );

        // 2. `gpd encode image.<ext> image.<ext>` succeeds in-place without truncating before read (default v2)
        let self_enc = Command::new(bin)
            .args(["encode"])
            .arg(&img_path)
            .arg(&img_path)
            .output()
            .unwrap();
        assert!(
            self_enc.status.success(),
            "in-place encode failed for `{ext}`: {}",
            String::from_utf8_lossy(&self_enc.stderr)
        );
        let gpd_bytes = fs::read(&img_path).unwrap();
        assert!(gpd_bytes.starts_with(b"GPD2"));

        // 3. `gpd decode` infers format from output extension (.qoi / .tga / .bmp)
        let out_img = dir.0.join(format!("restored.{ext}"));
        let dec = Command::new(bin)
            .args(["decode"])
            .arg(&img_path)
            .arg(&out_img)
            .output()
            .unwrap();
        assert!(
            dec.status.success(),
            "decode to `{ext}` failed: {}",
            String::from_utf8_lossy(&dec.stderr)
        );
        let (dec_img, det_fmt) = decode_image(&fs::read(&out_img).unwrap(), Some(fmt)).unwrap();
        assert_eq!(det_fmt, fmt);
        assert_eq!(dec_img, img);
    }
}

#[test]
fn gpd2_roundtrip_all_formats_and_noise() {
    let w = 135u32; // non-multiple of 64
    let h = 131u32; // non-multiple of 64, > 16,384 px to exercise parallel Rayon strips
    let rgba = make_mixed_test_rgba(w, h);
    let img = RgbaImage {
        width: w,
        height: h,
        rgba: rgba.clone(),
    };

    for fmt in [
        ImageFormat::Png,
        ImageFormat::Qoi,
        ImageFormat::Tga,
        ImageFormat::Bmp,
    ] {
        let mut raw = Vec::new();
        encode_image(&img, fmt, CompressionMode::Fast, &mut raw).unwrap();

        let (dec_in, det_fmt) = decode_image(&raw, Some(fmt)).unwrap();
        assert_eq!(det_fmt, fmt);

        let gpd2 = encode_rgba_to_gpd2(dec_in.width, dec_in.height, &dec_in.rgba, false).unwrap();
        assert!(gpd2.starts_with(b"GPD2"));
        let hdr = verify_gpd2(&gpd2).unwrap();
        assert_eq!((hdr.width, hdr.height), (w, h));
        let (any_hdr, ver) = verify_any_gpd(&gpd2, true).unwrap();
        assert_eq!(ver, GpdVersion::V2);
        assert_eq!(any_hdr, hdr);

        let (dw, dh, dec_rgba) = decode_any_gpd_to_rgba8(&gpd2).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(dec_rgba, rgba);

        let mut re_encoded = Vec::new();
        encode_image(
            &RgbaImage {
                width: dw,
                height: dh,
                rgba: dec_rgba,
            },
            fmt,
            CompressionMode::Fast,
            &mut re_encoded,
        )
        .unwrap();
        let (final_img, _) = decode_image(&re_encoded, Some(fmt)).unwrap();
        assert_eq!(final_img, img, "GPD2 roundtrip failed for {fmt}");
    }
}

#[test]
fn gpd_clean_migrates_between_v1_and_v2() {
    let rgba = make_mixed_test_rgba(70, 66);
    let gpd1 = encode_rgba_to_gpd(70, 66, &rgba, false).unwrap();

    // Library migration: GPD1 -> GPD2
    let mut migrated_v2 = Vec::new();
    clean_stream_with_options(Cursor::new(&gpd1), &mut migrated_v2, false, None, GpdVersion::V2)
        .unwrap();
    assert!(migrated_v2.starts_with(b"GPD2"));
    let (w2, h2, rgba2) = decode_gpd2_to_rgba8(&migrated_v2).unwrap();
    assert_eq!((w2, h2), (70, 66));
    assert_eq!(rgba2, rgba);

    // Library migration: GPD2 -> GPD1
    let mut migrated_v1 = Vec::new();
    clean_stream_with_options(
        Cursor::new(&migrated_v2),
        &mut migrated_v1,
        false,
        None,
        GpdVersion::V1,
    )
    .unwrap();
    assert_eq!(migrated_v1, gpd1);

    // CLI migration with `--gpd-version binary` alias + `verify -` auto-detect
    let bin = env!("CARGO_BIN_EXE_gpd");
    let mut clean_child = Command::new(bin)
        .args(["clean", "--gpd-version", "binary"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    clean_child.stdin.take().unwrap().write_all(&gpd1).unwrap();
    let clean_out = clean_child.wait_with_output().unwrap();
    assert!(clean_out.status.success());
    assert!(clean_out.stdout.starts_with(b"GPD2"));

    let mut ver_child = Command::new(bin)
        .args(["verify", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    ver_child
        .stdin
        .take()
        .unwrap()
        .write_all(&clean_out.stdout)
        .unwrap();
    let ver_out = ver_child.wait_with_output().unwrap();
    assert!(ver_out.status.success());
    assert!(String::from_utf8_lossy(&ver_out.stdout).contains("GPD2"));
}

#[test]
fn git_end_to_end_default_v2_with_legacy_and_checkout() {
    let dir = TempDirGuard::new("gpd_v2_git");
    let bin = env!("CARGO_BIN_EXE_gpd");
    let bin_dir = std::path::Path::new(bin).parent().unwrap();
    let old_path = std::env::var("PATH").unwrap_or_default();
    let test_path = format!("{}:{old_path}", bin_dir.display());

    let run_git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        cmd.args(args).current_dir(&dir.0).env("PATH", &test_path);
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                cmd.env_remove(k);
            }
        }
        cmd.output().unwrap()
    };

    assert!(run_git(&["init"]).status.success());
    assert!(run_git(&["config", "user.email", "test@example.com"]).status.success());
    assert!(run_git(&["config", "user.name", "Tester"]).status.success());

    let img_v1 = RgbaImage {
        width: 70,
        height: 68,
        rgba: make_mixed_test_rgba(70, 68),
    };
    let mut v2_rgba = img_v1.rgba.clone();
    for px in v2_rgba[0..70 * 4].as_chunks_mut::<4>().0 {
        *px = [200, 100, 50, 255];
    }
    let img_v2 = RgbaImage {
        width: 70,
        height: 68,
        rgba: v2_rgba,
    };

    // 1. Commit legacy binary PNG before enabling gpd filter
    let mut legacy_png = Vec::new();
    encode_image(&img_v1, ImageFormat::Png, CompressionMode::Fast, &mut legacy_png).unwrap();
    fs::write(dir.0.join("legacy.png"), &legacy_png).unwrap();
    assert!(run_git(&["add", "legacy.png"]).status.success());
    assert!(run_git(&["commit", "-m", "legacy binary"]).status.success());

    // 2. Run `gpd init-git --apply` (defaults to GPD2!)
    let mut init_cmd = Command::new(bin);
    init_cmd
        .args(["init-git", "--apply", "--formats", "png,qoi,tga,bmp"])
        .current_dir(&dir.0)
        .env("PATH", &test_path);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_cmd.env_remove(k);
        }
    }
    assert!(init_cmd.status().unwrap().success());

    // Verify legacy passthrough still works under default v2 filter
    fs::remove_file(dir.0.join("legacy.png")).unwrap();
    assert!(run_git(&["checkout", "--", "legacy.png"]).status.success());
    assert_eq!(fs::read(dir.0.join("legacy.png")).unwrap(), legacy_png);

    // 3. Commit v1 then v2 of asset.png under default GPD2 filter
    assert!(run_git(&["add", ".gitattributes"]).status.success());
    let mut png_v1 = Vec::new();
    encode_image(&img_v1, ImageFormat::Png, CompressionMode::Fast, &mut png_v1).unwrap();
    fs::write(dir.0.join("asset.png"), &png_v1).unwrap();
    assert!(run_git(&["add", "asset.png"]).status.success());
    assert!(run_git(&["commit", "-m", "v1"]).status.success());
    let rev_v1 = String::from_utf8(run_git(&["rev-parse", "HEAD"]).stdout)
        .unwrap()
        .trim()
        .to_string();

    // Confirm Git blob is stored as GPD2 binary
    let blob_v1 = run_git(&["show", "HEAD:asset.png"]).stdout;
    assert!(
        blob_v1.starts_with(b"GPD2"),
        "expected Git blob to start with GPD2 magic"
    );

    let mut png_v2 = Vec::new();
    encode_image(&img_v2, ImageFormat::Png, CompressionMode::Fast, &mut png_v2).unwrap();
    fs::write(dir.0.join("asset.png"), &png_v2).unwrap();
    assert!(run_git(&["add", "asset.png"]).status.success());
    assert!(run_git(&["commit", "-m", "v2"]).status.success());

    // 4. Checkout back to rev_v1 and verify bit-exact RGBA8 pixels
    let co_old = run_git(&["checkout", &rev_v1, "--", "asset.png"]);
    assert!(
        co_old.status.success(),
        "checkout rev_v1 failed: {}",
        String::from_utf8_lossy(&co_old.stderr)
    );
    let restored_v1 = fs::read(dir.0.join("asset.png")).unwrap();
    let (dec_v1, _) = decode_image(&restored_v1, Some(ImageFormat::Png)).unwrap();
    assert_eq!(dec_v1, img_v1);
}

#[test]
fn cli_diff_cross_format_styles_exit_code_and_data_loss_guard() {
    let dir = TempDirGuard::new("gpd_diff_cli");
    let bin = env!("CARGO_BIN_EXE_gpd");

    let w = 32u32;
    let h = 16u32;
    let rgba_a = make_mixed_test_rgba(w, h);
    let mut rgba_b = rgba_a.clone();
    // Modify 1 pixel at (10, 5)
    let off = (5 * w as usize + 10) * 4;
    rgba_b[off] = rgba_b[off].wrapping_add(120);

    let img_a = RgbaImage {
        width: w,
        height: h,
        rgba: rgba_a.clone(),
    };
    let img_b = RgbaImage {
        width: w,
        height: h,
        rgba: rgba_b.clone(),
    };

    // Write old as GPD2, identical copy as PNG, modified copy as QOI
    let old_gpd2 = dir.0.join("old.gpd");
    let same_png = dir.0.join("same.png");
    let new_qoi = dir.0.join("new.qoi");

    fs::write(&old_gpd2, encode_rgba_to_gpd2(w, h, &rgba_a, false).unwrap()).unwrap();
    let mut png_buf = Vec::new();
    encode_image(&img_a, ImageFormat::Png, CompressionMode::Fast, &mut png_buf).unwrap();
    fs::write(&same_png, &png_buf).unwrap();
    let mut qoi_buf = Vec::new();
    encode_image(&img_b, ImageFormat::Qoi, CompressionMode::Fast, &mut qoi_buf).unwrap();
    fs::write(&new_qoi, &qoi_buf).unwrap();

    // 1. Cross-format identical (GPD2 vs PNG) with --exit-code -> status 0
    let same_out = Command::new(bin)
        .args(["diff", "--exit-code", "--ansi", "never"])
        .arg(&old_gpd2)
        .arg(&same_png)
        .output()
        .unwrap();
    assert!(same_out.status.success());
    let same_txt = String::from_utf8_lossy(&same_out.stdout);
    assert!(same_txt.contains("Changed:    0 /"));
    assert!(same_txt.contains("identical"));

    // 2. Cross-format different (GPD2 vs QOI) with --exit-code -> status 1 + ANSI always check
    let diff_out = Command::new(bin)
        .args(["diff", "--exit-code", "--ansi", "always", "--width", "32"])
        .arg(&old_gpd2)
        .arg(&new_qoi)
        .output()
        .unwrap();
    assert_eq!(diff_out.status.code(), Some(1));
    let diff_txt = String::from_utf8_lossy(&diff_out.stdout);
    assert!(diff_txt.contains("Changed:    1 /"));
    assert!(diff_txt.contains("Region:     x=10..=10 y=5..=5 (1x1)"));
    assert!(diff_txt.contains("255;0;110")); // #FF006E preserved in ANSI preview

    // 3. Render all 3 visual diff styles via `-o`
    for (style, expected_w) in [
        ("overlay", w),
        ("heatmap", w),
        ("side-by-side", w * 3 + 4),
    ] {
        let out_file = dir.0.join(format!("diff_{style}.png"));
        let res = Command::new(bin)
            .args(["diff", "--quiet", "--style", style, "-o"])
            .arg(&out_file)
            .arg(&old_gpd2)
            .arg(&new_qoi)
            .output()
            .unwrap();
        assert!(res.status.success());
        assert!(res.stdout.is_empty());
        let (dec, _) = decode_image(&fs::read(&out_file).unwrap(), Some(ImageFormat::Png)).unwrap();
        assert_eq!((dec.width, dec.height), (expected_w, h));
    }

    // 4. Data-loss guard: `-o` pointing to corrupt input must NOT truncate that file
    let corrupt_path = dir.0.join("corrupt.png");
    let corrupt_bytes = b"not a valid image at all";
    fs::write(&corrupt_path, corrupt_bytes).unwrap();
    let bad = Command::new(bin)
        .args(["diff", "-o"])
        .arg(&corrupt_path)
        .arg(&old_gpd2)
        .arg(&corrupt_path)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert_eq!(fs::read(&corrupt_path).unwrap(), corrupt_bytes);
}

#[test]
fn git_end_to_end_external_diff_driver() {
    let dir = TempDirGuard::new("gpd_git_ext_diff");
    let bin = env!("CARGO_BIN_EXE_gpd");
    let bin_dir = std::path::Path::new(bin).parent().unwrap();
    let old_path = std::env::var("PATH").unwrap_or_default();
    let test_path = format!("{}:{old_path}", bin_dir.display());

    let run_git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        cmd.args(args)
            .current_dir(&dir.0)
            .env("PATH", &test_path)
            .env("GPD_DIFF_ANSI", "never");
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                cmd.env_remove(k);
            }
        }
        cmd.output().unwrap()
    };

    assert!(run_git(&["init"]).status.success());
    assert!(run_git(&["config", "user.email", "test@example.com"]).status.success());
    assert!(run_git(&["config", "user.name", "Tester"]).status.success());

    // Pre-seed `.gitattributes` with `*.png filter=gpd` (without diff=gpd) to verify in-place upgrade
    fs::write(dir.0.join(".gitattributes"), "*.png filter=gpd\n").unwrap();

    let mut init_cmd = Command::new(bin);
    init_cmd
        .args(["init-git", "--apply"])
        .current_dir(&dir.0)
        .env("PATH", &test_path);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_cmd.env_remove(k);
        }
    }
    assert!(init_cmd.status().unwrap().success());
    assert_eq!(
        fs::read_to_string(dir.0.join(".gitattributes")).unwrap(),
        "*.png filter=gpd diff=gpd\n"
    );

    let img_v1 = RgbaImage {
        width: 40,
        height: 24,
        rgba: make_mixed_test_rgba(40, 24),
    };
    let mut v2_rgba = img_v1.rgba.clone();
    let off = (10 * 40 + 15) * 4;
    v2_rgba[off..off + 4].copy_from_slice(&[255, 0, 110, 255]);
    let img_v2 = RgbaImage {
        width: 40,
        height: 24,
        rgba: v2_rgba,
    };

    let mut png_v1 = Vec::new();
    encode_image(&img_v1, ImageFormat::Png, CompressionMode::Fast, &mut png_v1).unwrap();
    let mut png_v2 = Vec::new();
    encode_image(&img_v2, ImageFormat::Png, CompressionMode::Fast, &mut png_v2).unwrap();

    // 1. Added file -> `git show --ext-diff HEAD` invokes `gpd git-diff` Added branch
    fs::write(dir.0.join("hero.png"), &png_v1).unwrap();
    assert!(run_git(&["add", ".gitattributes", "hero.png"]).status.success());
    assert!(run_git(&["commit", "-m", "add hero"]).status.success());

    let show_added = run_git(&["--no-pager", "show", "--ext-diff", "HEAD", "--", "hero.png"]);
    assert!(show_added.status.success());
    let added_txt = String::from_utf8_lossy(&show_added.stdout);
    assert!(
        added_txt.contains("+++ b/hero.png (new image 40x24)"),
        "expected Added diff header, got:\n{added_txt}"
    );

    // 2. Modified file -> `git diff` invokes `gpd git-diff` Modified branch (NOT `Binary files differ`)
    fs::write(dir.0.join("hero.png"), &png_v2).unwrap();
    let diff_mod = run_git(&["--no-pager", "diff", "--", "hero.png"]);
    assert!(diff_mod.status.success());
    let mod_txt = String::from_utf8_lossy(&diff_mod.stdout);
    assert!(!mod_txt.contains("Binary files"));
    assert!(
        mod_txt.contains("Changed:") && mod_txt.contains("Region:     x=15..=15 y=10..=10 (1x1)"),
        "expected visual diff stats, got:\n{mod_txt}"
    );

    // 3. Deleted file -> `git diff` invokes `gpd git-diff` Deleted branch
    fs::remove_file(dir.0.join("hero.png")).unwrap();
    let diff_del = run_git(&["--no-pager", "diff", "--", "hero.png"]);
    assert!(diff_del.status.success());
    let del_txt = String::from_utf8_lossy(&diff_del.stdout);
    assert!(
        del_txt.contains("--- a/hero.png (deleted image 40x24)"),
        "expected Deleted diff header, got:\n{del_txt}"
    );
}

#[test]
fn gpd1_wide_rle_oom_bomb_and_configurable_max_memory() {
    // 45-byte GPD1 RLE bomb declaring 1,000,000,000 x 1 = 4 GB RGBA must return ImageTooLarge immediately
    let bomb = b"GPD 1.0\nSIZE 1000000000 1\nCOLOR RGBA8\n---\n1000000000*_\n";
    assert!(matches!(
        verify_gpd(bomb),
        Err(GpdError::ImageTooLarge {
            width: 1_000_000_000,
            height: 1,
            ..
        })
    ));
    assert!(matches!(
        decode_gpd_to_rgba8(bomb),
        Err(GpdError::ImageTooLarge {
            width: 1_000_000_000,
            height: 1,
            ..
        })
    ));

    // CLI `--max-memory` and `GPD_MAX_IMAGE_BYTES` enforce symmetric cap on both encode and decode
    let dir = TempDirGuard::new("gpd_max_mem");
    let bin = env!("CARGO_BIN_EXE_gpd");
    // 32x32 = 4096 RGBA bytes -> fails under 1024-byte cap, succeeds under 8K cap
    let img = RgbaImage {
        width: 32,
        height: 32,
        rgba: vec![128u8; 32 * 32 * 4],
    };
    let png_path = dir.0.join("tile.png");
    let gpd_path = dir.0.join("tile.gpd");
    let mut png_buf = Vec::new();
    encode_image(&img, ImageFormat::Png, CompressionMode::Fast, &mut png_buf).unwrap();
    fs::write(&png_path, &png_buf).unwrap();

    // `--max-memory 1024` rejects 4096-byte image
    let fail_cli = Command::new(bin)
        .args(["--max-memory", "1024", "encode"])
        .arg(&png_path)
        .arg(&gpd_path)
        .output()
        .unwrap();
    assert!(!fail_cli.status.success());

    // `GPD_MAX_IMAGE_BYTES=1K` rejects 4096-byte image
    let fail_env = Command::new(bin)
        .env("GPD_MAX_IMAGE_BYTES", "1K")
        .args(["encode"])
        .arg(&png_path)
        .arg(&gpd_path)
        .output()
        .unwrap();
    assert!(!fail_env.status.success());

    // `--max-memory 8K` overrides `GPD_MAX_IMAGE_BYTES=1K` and succeeds
    let ok_override = Command::new(bin)
        .env("GPD_MAX_IMAGE_BYTES", "1K")
        .args(["--max-memory", "8K", "encode"])
        .arg(&png_path)
        .arg(&gpd_path)
        .output()
        .unwrap();
    assert!(
        ok_override.status.success(),
        "expected --max-memory 8K to succeed: {}",
        String::from_utf8_lossy(&ok_override.stderr)
    );
}

#[test]
fn smudge_rejects_corrupt_bm_prefix() {
    let fake_bm = b"BM not actually a valid bitmap file at all";
    let mut out = Vec::new();
    let err = smudge_stream(Cursor::new(fake_bm), &mut out, CompressionMode::Fast).unwrap_err();
    assert!(
        matches!(err, GpdError::CodecError { format: "BMP", .. }),
        "expected BMP codec error for corrupt BM prefix, got: {err:?}"
    );
    assert!(out.is_empty());

    let bin = env!("CARGO_BIN_EXE_gpd");
    let mut child = Command::new(bin)
        .args(["smudge", "--path", "bad.bmp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(fake_bm).unwrap();
    let cli_res = child.wait_with_output().unwrap();
    assert!(!cli_res.status.success());
    assert!(cli_res.stdout.is_empty());
}

#[test]
fn cli_decode_zero_truncation_when_tga_width_exceeds_u16_max() {
    let dir = TempDirGuard::new("gpd_tga_notrunc");
    let bin = env!("CARGO_BIN_EXE_gpd");

    // Valid GPD1 with width = 65536 (> u16::MAX for TGA), height = 1 (256 KiB RGBA)
    let wide_gpd_path = dir.0.join("wide.gpd");
    fs::write(
        &wide_gpd_path,
        b"GPD 1.0\nSIZE 65536 1\nCOLOR RGBA8\n---\n65536*_\n",
    )
    .unwrap();

    // Existing destination `.tga` file with sentinel content
    let out_tga = dir.0.join("existing.tga");
    let sentinel = b"PRESERVE_ME_ORIGINAL_TGA_DATA";
    fs::write(&out_tga, sentinel).unwrap();

    let res = Command::new(bin)
        .args(["decode"])
        .arg(&wide_gpd_path)
        .arg(&out_tga)
        .output()
        .unwrap();
    assert!(
        !res.status.success(),
        "TGA encode must reject width 65536 > u16::MAX"
    );
    assert_eq!(
        fs::read(&out_tga).unwrap(),
        sentinel,
        "failed `gpd decode` to TGA must never truncate existing destination file"
    );
}

#[test]
fn cli_git_diff_handles_conflict_symlink_corrupt_and_legacy_tga_tmp() {
    let dir = TempDirGuard::new("gpd_git_diff_edge");
    let bin = env!("CARGO_BIN_EXE_gpd");

    // 1. 1-arg unmerged conflict -> exit 0 + clear message
    let conflict = Command::new(bin)
        .args(["git-diff", "assets/ui/button.png"])
        .output()
        .unwrap();
    assert!(conflict.status.success());
    let conflict_out = String::from_utf8_lossy(&conflict.stdout);
    assert!(conflict_out.contains("unmerged (merge conflict)"));
    assert!(conflict_out.contains("assets/ui/button.png"));

    // 2. 7-arg symlink (mode 120000) -> exit 0 + symlink summary
    let symlink = Command::new(bin)
        .args([
            "git-diff",
            "assets/link.png",
            "/dev/null",
            "0000000",
            "120000",
            "assets/link.png",
            "1111111",
            "120000",
        ])
        .output()
        .unwrap();
    assert!(symlink.status.success());
    let symlink_out = String::from_utf8_lossy(&symlink.stdout);
    assert!(symlink_out.contains("symlink"));

    // 3. 7-arg corrupt image -> exit 0 (non-fatal!) + warning on stderr
    let corrupt_a = dir.0.join("corrupt_a");
    let corrupt_b = dir.0.join("corrupt_b");
    fs::write(&corrupt_a, b"corrupt bytes A").unwrap();
    fs::write(&corrupt_b, b"corrupt bytes B").unwrap();
    let corrupt = Command::new(bin)
        .args([
            "git-diff",
            "--ansi",
            "never",
            "broken.png",
            corrupt_a.to_str().unwrap(),
            "1111111",
            "100644",
            corrupt_b.to_str().unwrap(),
            "2222222",
            "100644",
        ])
        .output()
        .unwrap();
    assert!(
        corrupt.status.success(),
        "corrupt image in git-diff must exit 0 to avoid aborting `git diff`"
    );
    let corrupt_err = String::from_utf8_lossy(&corrupt.stderr);
    assert!(
        corrupt_err.contains("gpd git-diff warning"),
        "expected warning on stderr, got: {corrupt_err}"
    );

    // 4. 7-arg legacy `.tga` stored in extensionless temp blobs -> inferred from repo_path `.tga`!
    let img_a = RgbaImage {
        width: 8,
        height: 4,
        rgba: vec![10u8; 8 * 4 * 4],
    };
    let mut img_b = img_a.clone();
    img_b.rgba[0..4].copy_from_slice(&[200, 10, 10, 255]); // 1 pixel changed at (0,0)

    let mut tga_a = Vec::new();
    let mut tga_b = Vec::new();
    encode_image(&img_a, ImageFormat::Tga, CompressionMode::Fast, &mut tga_a).unwrap();
    encode_image(&img_b, ImageFormat::Tga, CompressionMode::Fast, &mut tga_b).unwrap();

    let tmp_old = dir.0.join("git_tmp_blob_old");
    let tmp_new = dir.0.join("git_tmp_blob_new");
    fs::write(&tmp_old, &tga_a).unwrap();
    fs::write(&tmp_new, &tga_b).unwrap();

    let tga_diff = Command::new(bin)
        .args([
            "git-diff",
            "--ansi",
            "never",
            "sprites/hero.tga",
            tmp_old.to_str().unwrap(),
            "aaaaaaa",
            "100644",
            tmp_new.to_str().unwrap(),
            "bbbbbbb",
            "100644",
        ])
        .output()
        .unwrap();
    assert!(tga_diff.status.success());
    let tga_out = String::from_utf8_lossy(&tga_diff.stdout);
    assert!(
        tga_out.contains("Changed:    1 / 32 px") && tga_out.contains("x=0..=0 y=0..=0 (1x1)"),
        "expected TGA diff via repo_path extension hint, got stdout:\n{tga_out}\nstderr:\n{}",
        String::from_utf8_lossy(&tga_diff.stderr)
    );
}

#[test]
fn cli_init_git_from_subdirectory_writes_at_repo_root() {
    let dir = TempDirGuard::new("gpd_subdir_init");
    let bin = env!("CARGO_BIN_EXE_gpd");
    let sub = dir.0.join("assets").join("ui");
    fs::create_dir_all(&sub).unwrap();

    let mut init_repo = Command::new("git");
    init_repo.arg("init").current_dir(&dir.0);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_repo.env_remove(k);
        }
    }
    assert!(init_repo.status().unwrap().success());

    let mut cmd = Command::new(bin);
    cmd.args(["init-git", "--apply", "--formats", "png,qoi"])
        .current_dir(&sub);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            cmd.env_remove(k);
        }
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "init-git from subdirectory failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Must write `.gitattributes` at repository root, NOT in `assets/ui/`
    assert!(dir.0.join(".gitattributes").exists());
    assert!(!sub.join(".gitattributes").exists());
    let content = fs::read_to_string(dir.0.join(".gitattributes")).unwrap();
    assert!(content.contains("*.png filter=gpd diff=gpd"));
    assert!(content.contains("*.qoi filter=gpd diff=gpd"));
}

#[test]
fn cli_git_diff_handles_leading_hyphen_filename() {
    let dir = TempDirGuard::new("gpd_hyphen_name");
    let bin = env!("CARGO_BIN_EXE_gpd");

    // 1. 1-arg unmerged conflict with leading hyphen filename `-logo.png`
    let conflict = Command::new(bin)
        .args(["git-diff", "-logo.png"])
        .output()
        .unwrap();
    assert!(
        conflict.status.success(),
        "1-arg git-diff failed for `-logo.png`: {}",
        String::from_utf8_lossy(&conflict.stderr)
    );
    let conflict_out = String::from_utf8_lossy(&conflict.stdout);
    assert!(conflict_out.contains("unmerged (merge conflict)"));
    assert!(conflict_out.contains("-logo.png"));

    // 2. 7-arg modified diff with leading hyphen filename `-logo.png` after `--ansi never`
    let img_a = RgbaImage {
        width: 4,
        height: 4,
        rgba: vec![50u8; 4 * 4 * 4],
    };
    let mut img_b = img_a.clone();
    img_b.rgba[0..4].copy_from_slice(&[250, 50, 50, 255]);

    let mut png_a = Vec::new();
    let mut png_b = Vec::new();
    encode_image(&img_a, ImageFormat::Png, CompressionMode::Fast, &mut png_a).unwrap();
    encode_image(&img_b, ImageFormat::Png, CompressionMode::Fast, &mut png_b).unwrap();

    let file_a = dir.0.join("old.png");
    let file_b = dir.0.join("new.png");
    fs::write(&file_a, &png_a).unwrap();
    fs::write(&file_b, &png_b).unwrap();

    let modified = Command::new(bin)
        .args([
            "git-diff",
            "--ansi",
            "never",
            "-logo.png",
            file_a.to_str().unwrap(),
            "1111111",
            "100644",
            file_b.to_str().unwrap(),
            "2222222",
            "100644",
        ])
        .output()
        .unwrap();
    assert!(
        modified.status.success(),
        "7-arg git-diff failed for `-logo.png`: {}",
        String::from_utf8_lossy(&modified.stderr)
    );
    let mod_out = String::from_utf8_lossy(&modified.stdout);
    assert!(mod_out.contains("--- a/-logo.png"));
    assert!(mod_out.contains("+++ b/-logo.png"));
    assert!(mod_out.contains("Changed:    1 / 16 px"));
}

#[test]
fn decode_png_with_exact_limit_succeeds_for_8bit_and_16bit() {
    let w = 16u32;
    let h = 16u32;
    let exact_rgba_bytes = (w * h * 4) as usize; // 1024 bytes

    // 1. 8-bit RGBA PNG whose decoded RGBA8 size equals `max_bytes` exactly
    let rgba8 = make_mixed_test_rgba(w, h);
    let png8 = build_png(
        w,
        h,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        &rgba8,
        None,
        None,
    );
    let (dw8, dh8, dec8) =
        decode_png_to_rgba8_with_limit(Cursor::new(&png8), exact_rgba_bytes).unwrap();
    assert_eq!((dw8, dh8), (w, h));
    assert_eq!(dec8, rgba8);

    // 1 byte under limit must fail with ImageTooLarge
    assert!(matches!(
        decode_png_to_rgba8_with_limit(Cursor::new(&png8), exact_rgba_bytes - 1),
        Err(GpdError::ImageTooLarge { .. })
    ));

    // 2. 16-bit RGBA PNG (2048 raw bytes before STRIP_16, 1024 bytes RGBA8 after STRIP_16)
    // must succeed when `max_bytes == exact_rgba_bytes` thanks to internal `png::Limits` headroom!
    let data16: Vec<u8> = rgba8
        .iter()
        .flat_map(|&b| [b, b.wrapping_add(1)])
        .collect();
    let png16 = build_png(
        w,
        h,
        png::ColorType::Rgba,
        png::BitDepth::Sixteen,
        &data16,
        None,
        None,
    );
    let (dw16, dh16, dec16) =
        decode_png_to_rgba8_with_limit(Cursor::new(&png16), exact_rgba_bytes).unwrap();
    assert_eq!((dw16, dh16), (w, h));
    assert_eq!(dec16, rgba8);

    assert!(matches!(
        decode_png_to_rgba8_with_limit(Cursor::new(&png16), exact_rgba_bytes - 1),
        Err(GpdError::ImageTooLarge { .. })
    ));
}

#[test]
fn cli_init_git_warns_and_preserves_existing_lfs_rule() {
    let dir = TempDirGuard::new("gpd_lfs_guard");
    let bin = env!("CARGO_BIN_EXE_gpd");

    let mut init_repo = Command::new("git");
    init_repo.arg("init").current_dir(&dir.0);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            init_repo.env_remove(k);
        }
    }
    assert!(init_repo.status().unwrap().success());

    let lfs_attr = "*.png filter=lfs diff=lfs merge=lfs -text\n";
    let attr_path = dir.0.join(".gitattributes");
    fs::write(&attr_path, lfs_attr).unwrap();

    let mut cmd = Command::new(bin);
    cmd.args(["init-git", "--apply", "--formats", "png"])
        .current_dir(&dir.0);
    for (k, _) in std::env::vars() {
        if k.starts_with("GIT_CONFIG_") {
            cmd.env_remove(k);
        }
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        fs::read_to_string(&attr_path).unwrap(),
        lfs_attr,
        "init-git must not overwrite existing filter=lfs rule"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("filter=lfs"),
        "expected stderr warning mentioning filter=lfs, got: {stderr}"
    );
}
