<div align="center">

# `gpd` — Git Picture Difference

**Store lossless images in Git up to 95% smaller — and see visual diffs right in your terminal.**

[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![Safe Rust](https://img.shields.io/badge/unsafe-0%25-brightgreen)](#)
[![Formats](https://img.shields.io/badge/formats-PNG%20%7C%20QOI%20%7C%20TGA%20%7C%20BMP-blue)](#supported-formats)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

</div>

---

## Why `gpd`?

Git struggles with normal `.png` files because PNG's internal `zlib` stream changes almost every byte when you edit a single pixel — causing repositories to bloat linearly with every commit and showing only `Binary files differ`.

`gpd` fixes both with a **100% lossless RGBA8** Git clean/smudge filter and visual diff driver written in Pure Safe Rust:

- **Tiny Git History:** Cuts 40-commit 1080p design history by **84%–95%** compared to raw PNGs — without needing Git LFS.
- **Visual `git diff` in Terminal:** Replaces `Binary files differ` with pixel/tile change stats and a **Change-Preserving ANSI Truecolor preview** (even a 1-pixel edit stays visible when downscaled).
- **Multi-Format & Lossless:** Works seamlessly with **PNG, QOI, TGA, and BMP** (`clean → smudge` is bit-exact RGBA8).
- **Millisecond Speed:** Multi-threaded with `rayon` (~1–4 ms per 1080p frame) and zero external C dependencies.

---

## Quick Start

### 1. Install

Requires Rust **1.88+**:

```bash
cargo install --git https://github.com/lipinle/gpd
```

Or build from a local clone:

```bash
cargo install --path .
```

### 2. Enable in your Git repository

```bash
# Bind PNG (or add qoi,tga,bmp) and enable visual `git diff`
gpd init-git --apply --formats png,qoi,tga,bmp
```

> **Existing repository?** Run `git add --renormalize . && git commit -m "Normalize images with gpd"` after setup. Existing legacy binary commits continue to check out untouched automatically.

### 3. Edit an image and run `git diff`

```text
--- a/hero.png
+++ b/hero.png
Dimensions: 1920x1080
Changed:    1284 / 2073600 px (0.0619%) | Tiles (64x64): 4 / 510
Delta:      max=214 | MAE=0.0512
Region:     x=412..=478 y=296..=342 (67x47)
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄  <-- ANSI Truecolor half-block preview
```

---

## CLI Usage

```bash
# Encode / decode any supported format (GPD2 binary by default; v1/v2 auto-detected on decode)
gpd encode design.png design.gpd
gpd decode design.gpd restored.png          # also supports .qoi, .tga, .bmp
gpd verify design.gpd                       # verify integrity (use --strict for canonical GPD1)

# Compare any two images (even across formats: GPD, PNG, QOI, TGA, BMP)
gpd diff before.png after.png
gpd diff before.png after.png -o diff.png --style overlay        # magenta highlight over dimmed image
gpd diff before.png after.png -o heat.png --style heatmap        # 4-stop delta intensity ramp
gpd diff before.png after.png -o sbs.png  --style side-by-side   # [ Old | Diff | New ]

# CI pixel-regression check (exits 0 if identical, 1 if different)
gpd diff expected.png actual.png --threshold 1 --exit-code --quiet
```

---

## Supported Formats

| Format | Extension | Notes |
| :--- | :---: | :--- |
| **PNG** | `.png` | Deterministic RGBA8 output (`--compression fast\|default\|best`), no `tIME` chunk |
| **QOI** | `.qoi` | Pure-Rust 4-channel sRGB QOI encoder & full-spec decoder |
| **TGA** | `.tga` | Decodes types 2, 3, 10, 11; encodes compact 32-bit Type 10 RLE |
| **BMP** | `.bmp` | Decodes 24/32-bit `BI_RGB` & `BI_BITFIELDS`; encodes 32-bit `BITMAPV4HEADER` with alpha |

> **Why no JPEG / lossy WebP?** Git clean/smudge filters must be 100% lossless and idempotent across commits so re-encoding never degrades quality or creates phantom diffs.

---

## Benchmark (40 Designer Commits, 1920×1080)

Measured via `cargo run --release --example git_40_commits_bench` across **40 realistic commits** (moving logos with soft shadows, resizing/recoloring UI buttons, translucent brush strokes, shadow tweaks, and 5 global brightness shifts; baseline PNGs saved at `CompressionLevel::Default`).

### Smooth UI & Gradient Poster (`avg PNG = 237 KB`, `40 raw = 9.26 MB`)

| Strategy | Pre-GC | `git gc` | `git gc --agg` | vs 1× PNG | 40-Commit Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Standard PNG | 8.19 MB | 7.76 MB | 7.76 MB | 33.54× | 2.83s |
| PNG level=0 (`Filter=Sub`) | 19.35 MB | 2.54 MB | 2.33 MB | 10.08× | 11.16s |
| GPD1 (`v1` text) | 13.12 MB | 2.66 MB | 2.41 MB | 10.40× | 5.39s |
| **GPD2 (`v2` default)** | **5.87 MB** | **1.38 MB** | **1.21 MB** | **5.21×** | **5.90s** |

### Textured / Photo-Like Poster (`avg PNG = 3.44 MB`, `40 raw = 137.73 MB`)

| Strategy | Pre-GC | `git gc` | `git gc --agg` | vs 1× PNG | 40-Commit Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Standard PNG | 137.67 MB | 131.65 MB | 131.65 MB | 38.23× | 7.81s |
| PNG level=0 (`Filter=Sub`) | 146.20 MB | 10.67 MB | 7.36 MB | 2.14× | 16.75s |
| GPD1 (`v1` text) | 214.43 MB | 35.99 MB | 31.14 MB | 9.04× | 17.32s |
| **GPD2 (`v2` default)** | **113.97 MB** | **10.11 MB** | **6.95 MB** | **2.02×** | **12.70s** |

> **Trade-off note:** Uncompressed `PNG level=0 (Filter=Sub)` keeps GitHub/GitLab web image previews working natively and comes close on photo-like edits (`7.36 MB` vs `6.95 MB`). **`GPD2`** wins on repository size at every stage (up to **2× smaller** on UI/gradients and **3.3× smaller** loose objects), commits faster, keeps working-tree files compact across PNG/QOI/TGA/BMP, and includes terminal visual diffing.

---

## Configuration

| Option / Env Var | Default | Description |
| :--- | :---: | :--- |
| `--gpd-version v2 \| v1` | `v2` | `v2` (binary tiled, smallest Git storage) or `v1` (line-by-line text for pixel art & manual text merges) |
| `--max-memory` / `GPD_MAX_IMAGE_BYTES` | `256M` | RGBA8 image memory budget (supports up to 8K `8192×8192`; accepts `K`/`M`/`G` suffixes) |
| `GPD_DIFF_ANSI` | `auto` | Control terminal Truecolor preview in `git diff` (`auto`, `always`, `never`; respects `NO_COLOR`) |
| `GPD_DIFF_WIDTH` | `80` | Terminal preview width in character columns (minimum `16`) |
| `gpd init-git --no-diff-driver` | off | Configure only clean/smudge filters without binding `diff=gpd` |

<details>
<summary><strong>Optional: Open side-by-side diffs with <code>git difftool</code></strong></summary>

```bash
git config difftool.gpd.cmd 'gpd diff "$LOCAL" "$REMOTE" --style side-by-side -o /tmp/gpd-diff.png && xdg-open /tmp/gpd-diff.png'
git difftool --tool=gpd path/to/image.png
```

</details>

<details>
<summary><strong>How It Works (GPD2 vs GPD1 format overview)</strong></summary>

- **`GPD2` (Binary, default):** Splits the image into **64×64 tiles** without internal zlib so Git's own `diff-delta` + `zlib` deduplicates untouched tiles across commits. Each tile uses either a 5-byte solid tag, planar RGB/RGBA with a **Single-Anchor 2D Sub-Filter** (so global brightness edits change only 1 anchor byte per plane), or adaptive **PackBits RLE** when it saves > 12.5%.
- **`GPD1` (Text `GPD 1.0`):** Fixed 4-line LF header followed by 1 scanline per text line using canonical hex tokens (`_`, `#RRGGBB`, `#RRGGBBAA`) and horizontal RLE (`k*token`) — zero cascading diffs and editable in any text merge tool.
- **Safety:** `gpd` preserves 100% of RGBA8 bits (including RGB values on transparent pixels unless `--zero-transparent` is set), drops non-pixel metadata (`tIME`, `eXIf`, `iCCP`), strips 16-bit PNGs to 8-bit, never truncates target files on error, and degrades gracefully on merge conflicts or symlinks during `git diff`.

</details>

---

## License

[MIT](LICENSE)
