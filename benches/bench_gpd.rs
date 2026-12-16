use std::hint::black_box;
use std::time::{Duration, Instant};

use gpd::{
    CompressionMode, DiffStyle, ImageFormat, RgbaImage, compute_diff, compute_diff_stats,
    decode_gpd_to_rgba8, decode_gpd2_to_rgba8, decode_image, encode_image, encode_rgba_to_gpd,
    encode_rgba_to_gpd_writer, encode_rgba_to_gpd2, encode_rgba_to_gpd2_writer, render_diff_image,
    verify_gpd, verify_gpd2,
};

fn make_ui_1080p() -> RgbaImage {
    let w = 1920usize;
    let h = 1080usize;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            if y < 64 {
                px.copy_from_slice(&[30, 41, 59, 255]);
            } else if x < 260 {
                px.copy_from_slice(&[241, 245, 249, 255]);
            } else if (400..1500).contains(&x) && (200..800).contains(&y) {
                if (420..620).contains(&x) && (240..300).contains(&y) {
                    px.copy_from_slice(&[37, 99, 235, 255]);
                } else {
                    px.copy_from_slice(&[255, 255, 255, 255]);
                }
            } else {
                px.copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    RgbaImage {
        width: w as u32,
        height: h as u32,
        rgba,
    }
}

fn make_high_entropy_1080p() -> RgbaImage {
    let w = 1920usize;
    let h = 1080usize;
    let mut rgba = vec![0u8; w * h * 4];
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        px[0] = (state & 0xFF) as u8;
        px[1] = ((state >> 8) & 0xFF) as u8;
        px[2] = ((state >> 16) & 0xFF) as u8;
        px[3] = ((state >> 24) & 0xFF) as u8;
    }
    RgbaImage {
        width: w as u32,
        height: h as u32,
        rgba,
    }
}

fn measure<F: FnMut()>(warmups: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmups {
        f();
    }

    let mut min_d = Duration::MAX;
    let mut total_d = Duration::ZERO;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        let elapsed = start.elapsed();
        min_d = min_d.min(elapsed);
        total_d += elapsed;
    }
    let avg_ms = (total_d.as_secs_f64() * 1000.0) / (iters as f64);
    let min_ms = min_d.as_secs_f64() * 1000.0;
    (avg_ms, min_ms)
}

fn run_suite(label: &str, img: &RgbaImage, warmups: usize, iters: usize) {
    let gpd1_bytes = encode_rgba_to_gpd(img.width, img.height, &img.rgba, false).unwrap();
    let gpd2_bytes = encode_rgba_to_gpd2(img.width, img.height, &img.rgba, false).unwrap();

    println!(
        "\n=== {label} ({}x{}) | GPD1: {:.2} KB | GPD2: {:.2} KB ({iters} iters, {warmups} warmups) ===",
        img.width,
        img.height,
        gpd1_bytes.len() as f64 / 1024.0,
        gpd2_bytes.len() as f64 / 1024.0
    );

    let (e1_avg, e1_min) = measure(warmups, iters, || {
        let out = encode_rgba_to_gpd(
            black_box(img.width),
            black_box(img.height),
            black_box(img.rgba.as_slice()),
            black_box(false),
        )
        .unwrap();
        black_box(out);
    });
    let (e2_avg, e2_min) = measure(warmups, iters, || {
        let out = encode_rgba_to_gpd2(
            black_box(img.width),
            black_box(img.height),
            black_box(img.rgba.as_slice()),
            black_box(false),
        )
        .unwrap();
        black_box(out);
    });

    let (d1_avg, d1_min) = measure(warmups, iters, || {
        let out = decode_gpd_to_rgba8(black_box(gpd1_bytes.as_slice())).unwrap();
        black_box(out);
    });
    let (d2_avg, d2_min) = measure(warmups, iters, || {
        let out = decode_gpd2_to_rgba8(black_box(gpd2_bytes.as_slice())).unwrap();
        black_box(out);
    });

    let (v1_avg, v1_min) = measure(warmups, iters, || {
        let h = verify_gpd(black_box(gpd1_bytes.as_slice())).unwrap();
        black_box(h);
    });
    let (v2_avg, v2_min) = measure(warmups, iters, || {
        let h = verify_gpd2(black_box(gpd2_bytes.as_slice())).unwrap();
        black_box(h);
    });

    println!("GPD1 Core Encode (RGBA8 -> GPD1)           avg: {e1_avg:7.2} ms | min: {e1_min:7.2} ms");
    println!("GPD2 Core Encode (RGBA8 -> GPD2)           avg: {e2_avg:7.2} ms | min: {e2_min:7.2} ms");
    println!("GPD1 Core Decode (GPD1 -> RGBA8)           avg: {d1_avg:7.2} ms | min: {d1_min:7.2} ms");
    println!("GPD2 Core Decode (GPD2 -> RGBA8)           avg: {d2_avg:7.2} ms | min: {d2_min:7.2} ms");
    println!("GPD1 Verify                                avg: {v1_avg:7.2} ms | min: {v1_min:7.2} ms");
    println!("GPD2 Verify                                avg: {v2_avg:7.3} ms | min: {v2_min:7.3} ms");

    println!(
        "\n{:<16} | {:>9} | {:>15} | {:>15} | {:>15} | {:>15}",
        "Format", "Size(KB)", "Enc->GPD1 (ms)", "Enc->GPD2 (ms)", "Dec<-GPD1 (ms)", "Dec<-GPD2 (ms)"
    );
    println!(
        "{:-<16}-+-{:-<9}-+-{:-<15}-+-{:-<15}-+-{:-<15}-+-{:-<15}",
        "", "", "", "", "", ""
    );

    let format_cases = [
        ("PNG (fast)", ImageFormat::Png, CompressionMode::Fast),
        ("QOI", ImageFormat::Qoi, CompressionMode::Fast),
        ("TGA (RLE)", ImageFormat::Tga, CompressionMode::Fast),
        ("BMP (V4 BGRA)", ImageFormat::Bmp, CompressionMode::Fast),
    ];

    let mut enc_sink1 = Vec::new();
    let mut enc_sink2 = Vec::new();
    let mut dec_sink1 = Vec::new();
    let mut dec_sink2 = Vec::new();

    for (name, fmt, comp) in format_cases {
        let mut encoded_img = Vec::new();
        encode_image(img, fmt, comp, &mut encoded_img).unwrap();

        let (fe1_avg, _) = measure(warmups, iters, || {
            enc_sink1.clear();
            let (decoded, _) = decode_image(black_box(encoded_img.as_slice()), Some(fmt)).unwrap();
            encode_rgba_to_gpd_writer(
                decoded.width,
                decoded.height,
                &decoded.rgba,
                black_box(false),
                &mut enc_sink1,
            )
            .unwrap();
            black_box(enc_sink1.as_slice());
        });

        let (fe2_avg, _) = measure(warmups, iters, || {
            enc_sink2.clear();
            let (decoded, _) = decode_image(black_box(encoded_img.as_slice()), Some(fmt)).unwrap();
            encode_rgba_to_gpd2_writer(
                decoded.width,
                decoded.height,
                &decoded.rgba,
                black_box(false),
                &mut enc_sink2,
            )
            .unwrap();
            black_box(enc_sink2.as_slice());
        });

        let (fd1_avg, _) = measure(warmups, iters, || {
            dec_sink1.clear();
            let (w, h, rgba) = decode_gpd_to_rgba8(black_box(gpd1_bytes.as_slice())).unwrap();
            encode_image(
                &RgbaImage {
                    width: w,
                    height: h,
                    rgba,
                },
                black_box(fmt),
                black_box(comp),
                &mut dec_sink1,
            )
            .unwrap();
            black_box(dec_sink1.as_slice());
        });

        let (fd2_avg, _) = measure(warmups, iters, || {
            dec_sink2.clear();
            let (w, h, rgba) = decode_gpd2_to_rgba8(black_box(gpd2_bytes.as_slice())).unwrap();
            encode_image(
                &RgbaImage {
                    width: w,
                    height: h,
                    rgba,
                },
                black_box(fmt),
                black_box(comp),
                &mut dec_sink2,
            )
            .unwrap();
            black_box(dec_sink2.as_slice());
        });

        println!(
            "{name:<16} | {:>9.2} | {:>15.2} | {:>15.2} | {:>15.2} | {:>15.2}",
            encoded_img.len() as f64 / 1024.0,
            fe1_avg,
            fe2_avg,
            fd1_avg,
            fd2_avg
        );
    }
}

fn bench_diff_1080p(img: &RgbaImage, warmups: usize, iters: usize) {
    let mut modified = img.clone();
    // Mutate a 120x80 region in the middle
    for y in 400..480 {
        for x in 800..920 {
            let off = (y * (img.width as usize) + x) * 4;
            modified.rgba[off] = modified.rgba[off].wrapping_add(90);
            modified.rgba[off + 1] = modified.rgba[off + 1].wrapping_add(40);
        }
    }

    let (cs_avg, cs_min) = measure(warmups, iters, || {
        let stats = compute_diff_stats(black_box(img), black_box(&modified), black_box(0)).unwrap();
        black_box(stats);
    });
    let (cd_avg, cd_min) = measure(warmups, iters, || {
        let out = compute_diff(black_box(img), black_box(&modified), black_box(0)).unwrap();
        black_box(out);
    });
    let diff = compute_diff(img, &modified, 0).unwrap();
    let (ro_avg, ro_min) = measure(warmups, iters, || {
        let rendered = render_diff_image(
            black_box(img),
            black_box(&modified),
            black_box(&diff),
            black_box(DiffStyle::Overlay),
        )
        .unwrap();
        black_box(rendered);
    });

    println!(
        "\n=== 1080p Visual Diff Engine ({}x{}, {iters} iters, {warmups} warmups) ===",
        img.width, img.height
    );
    println!("compute_diff_stats (stats-only, 0 map RAM) avg: {cs_avg:7.2} ms | min: {cs_min:7.2} ms");
    println!("compute_diff (RGBA8 vs RGBA8 + maps)       avg: {cd_avg:7.2} ms | min: {cd_min:7.2} ms");
    println!("render_diff_image (Overlay)                avg: {ro_avg:7.2} ms | min: {ro_min:7.2} ms");
}

fn main() {
    let ui = make_ui_1080p();
    let noise = make_high_entropy_1080p();
    run_suite("1080p UI / Flat Colors", &ui, 3, 15);
    run_suite("1080p High-Entropy Noise", &noise, 3, 10);
    bench_diff_1080p(&ui, 3, 15);
}
