use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand, ValueEnum};

use gpd::{
    AnsiMode, CompressionMode, DiffStyle, GpdVersion, ImageFormat, RgbaImage,
    clean_stream_with_options, compute_diff, compute_diff_stats, decode_any_gpd_to_rgba8,
    decode_image, encode_image, encode_rgba_to_gpd, encode_rgba_to_gpd2, format_diff_stats,
    load_any_image_file, render_ansi_preview, render_diff_image, resolve_max_image_bytes,
    run_git_diff_driver, run_init_git, set_max_image_bytes, should_render_ansi,
    smudge_stream_with_format, verify_any_gpd,
};

#[derive(Parser, Debug)]
#[command(
    name = "gpd",
    version,
    about = "Git Picture Difference (GPD) - Lossless, git-diff-friendly RGBA8 image codec"
)]
struct Cli {
    /// Maximum RGBA8 image memory budget (e.g. 64M, 256M, 512M, 1G; overrides GPD_MAX_IMAGE_BYTES)
    #[arg(long, global = true)]
    max_memory: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CliCompression {
    Fast,
    Default,
    Best,
}

impl From<CliCompression> for CompressionMode {
    fn from(value: CliCompression) -> Self {
        match value {
            CliCompression::Fast => CompressionMode::Fast,
            CliCompression::Default => CompressionMode::Default,
            CliCompression::Best => CompressionMode::Best,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CliImageFormat {
    Png,
    Qoi,
    Tga,
    Bmp,
}

impl From<CliImageFormat> for ImageFormat {
    fn from(value: CliImageFormat) -> Self {
        match value {
            CliImageFormat::Png => ImageFormat::Png,
            CliImageFormat::Qoi => ImageFormat::Qoi,
            CliImageFormat::Tga => ImageFormat::Tga,
            CliImageFormat::Bmp => ImageFormat::Bmp,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CliGpdVersion {
    /// Text-based scanline RLE format (GPD 1.0)
    #[value(alias = "text")]
    V1,
    /// Binary 64x64 tiled planar sub-filter format (GPD2)
    #[value(alias = "binary")]
    V2,
}

impl From<CliGpdVersion> for GpdVersion {
    fn from(value: CliGpdVersion) -> Self {
        match value {
            CliGpdVersion::V1 => GpdVersion::V1,
            CliGpdVersion::V2 => GpdVersion::V2,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CliDiffStyle {
    Overlay,
    Heatmap,
    SideBySide,
}

impl From<CliDiffStyle> for DiffStyle {
    fn from(value: CliDiffStyle) -> Self {
        match value {
            CliDiffStyle::Overlay => DiffStyle::Overlay,
            CliDiffStyle::Heatmap => DiffStyle::Heatmap,
            CliDiffStyle::SideBySide => DiffStyle::SideBySide,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CliAnsiMode {
    Auto,
    Always,
    Never,
}

impl From<CliAnsiMode> for AnsiMode {
    fn from(value: CliAnsiMode) -> Self {
        match value {
            CliAnsiMode::Auto => AnsiMode::Auto,
            CliAnsiMode::Always => AnsiMode::Always,
            CliAnsiMode::Never => AnsiMode::Never,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Encode a lossless image (PNG, QOI, TGA, BMP) to GPD format (defaults to v2 binary)
    Encode {
        /// Input image path, or '-' for stdin
        input: String,
        /// Output GPD path, or '-' for stdout (defaults to <input>.gpd or stdout if input is '-')
        output: Option<String>,
        /// Input image format hint (auto-detected via magic bytes first, then input extension)
        #[arg(long, value_enum)]
        format: Option<CliImageFormat>,
        /// Target GPD format version (`v2`/`binary` default, or `v1`/`text`)
        #[arg(long, value_enum, default_value_t = CliGpdVersion::V2)]
        gpd_version: CliGpdVersion,
        /// Normalize all fully-transparent pixels (A == 0) to 0
        #[arg(long)]
        zero_transparent: bool,
    },
    /// Decode a GPD (v1 or v2, auto-detected) file back to a lossless raster image (PNG, QOI, TGA, BMP)
    Decode {
        /// Input GPD path, or '-' for stdin
        input: String,
        /// Output image path, or '-' for stdout (defaults to <input>.<fmt> or stdout if input is '-')
        output: Option<String>,
        /// Output image format (inferred from output extension if omitted; defaults to png)
        #[arg(long, value_enum)]
        format: Option<CliImageFormat>,
        /// Compression level (applies to PNG output; TGA always uses Type 10 RLE)
        #[arg(long, value_enum, default_value_t = CliCompression::Fast)]
        compression: CliCompression,
    },
    /// Compare two images (GPD1/GPD2/PNG/QOI/TGA/BMP) and display stats, ANSI preview, or diff image
    Diff {
        /// Old / baseline image path
        old: PathBuf,
        /// New / modified image path
        new: PathBuf,
        /// Optional output path to save a visual diff image (.png/.qoi/.tga/.bmp; defaults to png)
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Visual diff rendering style
        #[arg(long, value_enum, default_value_t = CliDiffStyle::Overlay)]
        style: CliDiffStyle,
        /// Ignore per-pixel max channel deltas <= threshold (0..=255)
        #[arg(long, default_value_t = 0)]
        threshold: u8,
        /// ANSI Truecolor terminal preview mode
        #[arg(long, value_enum, default_value_t = CliAnsiMode::Auto)]
        ansi: CliAnsiMode,
        /// Terminal preview width in character columns (minimum 16)
        #[arg(long, default_value_t = 80)]
        width: u32,
        /// Exit with status 1 when images differ, 0 when identical (useful for CI)
        #[arg(long)]
        exit_code: bool,
        /// Suppress statistics and ANSI output (for use with --exit-code or -o)
        #[arg(long)]
        quiet: bool,
    },
    /// Git external diff driver (`diff.gpd.command = "gpd git-diff"`)
    GitDiff {
        /// Visual diff rendering style for ANSI preview
        #[arg(long, value_enum, default_value_t = CliDiffStyle::Overlay)]
        style: CliDiffStyle,
        /// Ignore per-pixel max channel deltas <= threshold (0..=255)
        #[arg(long, default_value_t = 0)]
        threshold: u8,
        /// ANSI Truecolor terminal preview mode (overrides GPD_DIFF_ANSI env var)
        #[arg(long, value_enum)]
        ansi: Option<CliAnsiMode>,
        /// Terminal preview width in columns (overrides GPD_DIFF_WIDTH env var, default 80)
        #[arg(long)]
        width: Option<u32>,
        /// Positional arguments passed by Git: 1 arg (<path>) on unmerged conflict, or 7 standard external diff args
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Git clean filter: encode image or verify/canonicalize/migrate GPD from stdin to stdout
    Clean {
        /// Input image format hint (useful for magic-less formats such as TGA)
        #[arg(long, value_enum)]
        format: Option<CliImageFormat>,
        /// File path passed by Git (`%f`) used to infer format when magic bytes are absent
        #[arg(long)]
        path: Option<PathBuf>,
        /// Target GPD format version (`v2`/`binary` default, or `v1`/`text`)
        #[arg(long, value_enum, default_value_t = CliGpdVersion::V2)]
        gpd_version: CliGpdVersion,
        /// Normalize all fully-transparent pixels (A == 0) to 0
        #[arg(long)]
        zero_transparent: bool,
    },
    /// Git smudge filter: decode GPD (v1/v2 auto-detected) or passthrough legacy binary image
    Smudge {
        /// Target output image format (overrides --path extension; defaults to png)
        #[arg(long, value_enum)]
        format: Option<CliImageFormat>,
        /// File path passed by Git (`%f`) used to infer target output format
        #[arg(long)]
        path: Option<PathBuf>,
        /// Compression level (applies to PNG output; TGA always uses Type 10 RLE)
        #[arg(long, value_enum, default_value_t = CliCompression::Fast)]
        compression: CliCompression,
    },
    /// Verify GPD (v1 or v2, auto-detected) header, structure, and syntax
    Verify {
        /// Input GPD path, or '-' for stdin
        file: String,
        /// Enforce strict 100% canonical tokens and RLE on GPD1 files
        #[arg(long)]
        strict: bool,
    },
    /// Print or apply Git clean/smudge filter and external diff driver configuration
    InitGit {
        /// Write .gitattributes at repository root and run git config commands
        #[arg(long)]
        apply: bool,
        /// Comma-separated list of image formats to bind in .gitattributes (e.g. png,qoi,tga,bmp)
        #[arg(long, value_enum, value_delimiter = ',', default_value = "png")]
        formats: Vec<CliImageFormat>,
        /// GPD storage version for `filter.gpd.clean` (defaults to `v2`)
        #[arg(long, value_enum, default_value_t = CliGpdVersion::V2)]
        gpd_version: CliGpdVersion,
        /// Only configure clean/smudge filter without adding `diff=gpd` external diff driver
        #[arg(long)]
        no_diff_driver: bool,
    },
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("Error: {err:?}");
            ExitCode::from(2)
        }
    }
}

fn run_cli() -> Result<ExitCode> {
    let cli = Cli::parse();

    let max_bytes = resolve_max_image_bytes(cli.max_memory.as_deref()).map_err(|e| anyhow!(e))?;
    set_max_image_bytes(max_bytes);

    match cli.command {
        Commands::Encode {
            input,
            output,
            format,
            gpd_version,
            zero_transparent,
        } => {
            let out_target = resolve_output(&input, output, "gpd");
            let format_hint = format.map(Into::into).or_else(|| {
                if input == "-" {
                    None
                } else {
                    ImageFormat::from_path(Path::new(&input))
                }
            });
            run_encode(
                &input,
                &out_target,
                format_hint,
                gpd_version.into(),
                zero_transparent,
            )?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Decode {
            input,
            output,
            format,
            compression,
        } => {
            let target_format = format
                .map(Into::into)
                .or_else(|| {
                    output
                        .as_deref()
                        .filter(|out| *out != "-")
                        .and_then(|out| ImageFormat::from_path(Path::new(out)))
                })
                .unwrap_or(ImageFormat::Png);
            let out_target = resolve_output(&input, output, target_format.extension());
            run_decode(&input, &out_target, target_format, compression.into())?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Diff {
            old,
            new,
            output,
            style,
            threshold,
            ansi,
            width,
            exit_code,
            quiet,
        } => run_diff(
            &old,
            &new,
            output.as_deref(),
            style.into(),
            threshold,
            ansi.into(),
            width,
            exit_code,
            quiet,
        ),
        Commands::GitDiff {
            style,
            threshold,
            ansi,
            width,
            args,
        } => {
            let stdout = io::stdout();
            let stderr = io::stderr();
            let mut out = stdout.lock();
            let mut err = stderr.lock();
            run_git_diff_driver(
                &args,
                style.into(),
                threshold,
                ansi.map(Into::into),
                width,
                &mut out,
                &mut err,
            )
            .context("failed writing git-diff output")?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Clean {
            format,
            path,
            gpd_version,
            zero_transparent,
        } => {
            let format_hint = format
                .map(Into::into)
                .or_else(|| path.as_deref().and_then(ImageFormat::from_path));
            run_clean(format_hint, gpd_version.into(), zero_transparent)?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Smudge {
            format,
            path,
            compression,
        } => {
            let target_format = format
                .map(Into::into)
                .or_else(|| path.as_deref().and_then(ImageFormat::from_path))
                .unwrap_or(ImageFormat::Png);
            run_smudge(target_format, compression.into())?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Verify { file, strict } => {
            let bytes = read_all_input(&file)?;
            let (header, version) = verify_any_gpd(&bytes, strict)
                .with_context(|| format!("GPD verification failed for `{file}`"))?;
            match version {
                GpdVersion::V1 => {
                    let mode = if strict { "strict" } else { "permissive" };
                    println!(
                        "OK: {}x{} ({} scanlines, RGBA8, GPD1 {mode})",
                        header.width, header.height, header.height
                    );
                }
                GpdVersion::V2 => {
                    println!(
                        "OK: {}x{} (RGBA8, GPD2 binary tiled)",
                        header.width, header.height
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::InitGit {
            apply,
            formats,
            gpd_version,
            no_diff_driver,
        } => {
            let mut deduped = Vec::new();
            for fmt in formats {
                let f: ImageFormat = fmt.into();
                if !deduped.contains(&f) {
                    deduped.push(f);
                }
            }
            if deduped.is_empty() {
                deduped.push(ImageFormat::Png);
            }
            run_init_git(apply, &deduped, gpd_version.into(), !no_diff_driver)
                .context("failed to initialize Git configuration")?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_diff(
    old_path: &Path,
    new_path: &Path,
    output_path: Option<&Path>,
    style: DiffStyle,
    threshold: u8,
    ansi_mode: AnsiMode,
    width: u32,
    exit_code: bool,
    quiet: bool,
) -> Result<ExitCode> {
    let old_img = load_any_image_file(old_path, None)
        .with_context(|| format!("failed to load old image `{}`", old_path.display()))?;
    let new_img = load_any_image_file(new_path, None)
        .with_context(|| format!("failed to load new image `{}`", new_path.display()))?;

    let want_ansi = !quiet && should_render_ansi(ansi_mode);
    let need_maps = output_path.is_some() || want_ansi;

    let changed_pixels = if !need_maps {
        let stats = compute_diff_stats(&old_img, &new_img, threshold)
            .context("failed to compute image diff statistics")?;
        if !quiet {
            print!("{}", format_diff_stats(&stats));
            io::stdout().flush().context("failed to flush stdout")?;
        }
        stats.changed_pixels
    } else {
        let diff = compute_diff(&old_img, &new_img, threshold)
            .context("failed to compute image diff")?;

        if let Some(out_path) = output_path {
            let out_fmt = ImageFormat::from_path(out_path).unwrap_or(ImageFormat::Png);
            let diff_img = render_diff_image(&old_img, &new_img, &diff, style)
                .context("failed to render visual diff image")?;
            // Encode completely in memory BEFORE creating/truncating `out_path` to prevent data loss.
            let mut encoded = Vec::new();
            encode_image(&diff_img, out_fmt, CompressionMode::Fast, &mut encoded)
                .with_context(|| format!("failed to encode diff image as `{out_fmt}`"))?;
            std::fs::write(out_path, &encoded)
                .with_context(|| format!("failed to write diff image `{}`", out_path.display()))?;
        }

        if !quiet {
            print!("{}", format_diff_stats(&diff.stats));
            if want_ansi {
                let preview = render_ansi_preview(&old_img, &new_img, &diff, style, width, 30);
                print!("{preview}");
            }
            io::stdout().flush().context("failed to flush stdout")?;
        }
        diff.stats.changed_pixels
    };

    if exit_code && changed_pixels > 0 {
        Ok(ExitCode::from(1))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn resolve_output(input: &str, output: Option<String>, default_ext: &str) -> String {
    match output {
        Some(out) => out,
        None if input == "-" => "-".to_string(),
        None => Path::new(input)
            .with_extension(default_ext)
            .to_string_lossy()
            .into_owned(),
    }
}

fn read_all_input(source: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    if source == "-" {
        let stdin = io::stdin();
        let mut handle = stdin.lock();
        handle
            .read_to_end(&mut buf)
            .context("failed to read from stdin")?;
    } else {
        let file =
            File::open(source).with_context(|| format!("failed to open input file `{source}`"))?;
        let cap = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
        buf.reserve(cap);
        let mut reader = BufReader::new(file);
        reader
            .read_to_end(&mut buf)
            .with_context(|| format!("failed to read input file `{source}`"))?;
    }
    Ok(buf)
}

fn run_clean(
    format_hint: Option<ImageFormat>,
    version: GpdVersion,
    zero_transparent: bool,
) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::with_capacity(64 * 1024, stdin.lock());
    let mut writer = BufWriter::with_capacity(256 * 1024, stdout.lock());
    clean_stream_with_options(reader, &mut writer, zero_transparent, format_hint, version).context(
        "gpd clean failed: input must be a supported lossless image (PNG/QOI/TGA/BMP) or verified GPD1/GPD2 stream (check for unresolved Git merge conflict markers)",
    )?;
    writer.flush().context("failed to flush stdout")?;
    Ok(())
}

fn run_smudge(target_format: ImageFormat, compression: CompressionMode) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::with_capacity(64 * 1024, stdin.lock());
    let mut writer = BufWriter::with_capacity(256 * 1024, stdout.lock());
    smudge_stream_with_format(reader, &mut writer, target_format, compression).with_context(
        || format!("gpd smudge failed targeting `{target_format}`: input must be valid GPD1/GPD2 or legacy binary image"),
    )?;
    writer.flush().context("failed to flush stdout")?;
    Ok(())
}

fn run_encode(
    input: &str,
    output: &str,
    format_hint: Option<ImageFormat>,
    version: GpdVersion,
    zero_transparent: bool,
) -> Result<()> {
    let raw_bytes = read_all_input(input)?;
    let (img, _) = decode_image(&raw_bytes, format_hint)
        .with_context(|| format!("failed to decode image input `{input}`"))?;

    // Encode completely in memory BEFORE opening/creating `output` to guarantee zero truncation on error.
    let encoded = match version {
        GpdVersion::V1 => encode_rgba_to_gpd(img.width, img.height, &img.rgba, zero_transparent)
            .with_context(|| format!("failed to encode GPD1 from `{input}`"))?,
        GpdVersion::V2 => encode_rgba_to_gpd2(img.width, img.height, &img.rgba, zero_transparent)
            .with_context(|| format!("failed to encode GPD2 from `{input}`"))?,
    };

    if output == "-" {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(&encoded)
            .context("failed to write GPD to stdout")?;
        handle.flush().context("failed to flush stdout")?;
    } else {
        std::fs::write(output, &encoded)
            .with_context(|| format!("failed to write GPD output `{output}`"))?;
    }
    Ok(())
}

fn run_decode(
    input: &str,
    output: &str,
    target_format: ImageFormat,
    compression: CompressionMode,
) -> Result<()> {
    let gpd_bytes = read_all_input(input)?;
    let (width, height, rgba) = decode_any_gpd_to_rgba8(&gpd_bytes)
        .with_context(|| format!("failed to decode GPD input `{input}`"))?;
    let img = RgbaImage {
        width,
        height,
        rgba,
    };

    // Encode completely in memory BEFORE opening/creating `output` to guarantee zero truncation
    // even if encoding fails (e.g. TGA width > u16::MAX).
    let mut encoded = Vec::new();
    encode_image(&img, target_format, compression, &mut encoded)
        .with_context(|| format!("failed to encode `{target_format}` from `{input}`"))?;

    if output == "-" {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(&encoded)
            .with_context(|| format!("failed to write `{target_format}` to stdout"))?;
        handle.flush().context("failed to flush stdout")?;
    } else {
        std::fs::write(output, &encoded)
            .with_context(|| format!("failed to write `{target_format}` output `{output}`"))?;
    }
    Ok(())
}
