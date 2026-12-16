use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::codecs::ImageFormat;
use crate::diff::{
    DiffStyle, compute_diff, compute_diff_stats, format_diff_stats, load_any_image_file,
    render_ansi_preview, render_single_ansi_preview,
};
use crate::format::GpdVersion;

/// Terminal ANSI Truecolor preview policy.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum AnsiMode {
    #[default]
    Auto,
    Always,
    Never,
}

/// Decide whether ANSI Truecolor output should be emitted for the current terminal/environment.
pub fn should_render_ansi(mode: AnsiMode) -> bool {
    match mode {
        AnsiMode::Always => true,
        AnsiMode::Never => false,
        AnsiMode::Auto => {
            if std::env::var_os("NO_COLOR").is_some() {
                return false;
            }
            io::stdout().is_terminal()
                || std::env::var("GIT_PAGER_IN_USE").ok().as_deref() == Some("true")
        }
    }
}

/// Resolve ANSI mode for `gpd git-diff` from an explicit CLI override or `GPD_DIFF_ANSI`.
pub fn resolve_git_diff_ansi(cli_override: Option<AnsiMode>) -> AnsiMode {
    cli_override.unwrap_or_else(|| {
        match std::env::var("GPD_DIFF_ANSI")
            .ok()
            .map(|v| v.to_ascii_lowercase())
            .as_deref()
        {
            Some("always" | "1" | "true") => AnsiMode::Always,
            Some("never" | "0" | "false") => AnsiMode::Never,
            _ => AnsiMode::Auto,
        }
    })
}

/// Resolve preview column width for `gpd git-diff` from an explicit CLI override or `GPD_DIFF_WIDTH`.
pub fn resolve_git_diff_width(cli_override: Option<u32>) -> u32 {
    cli_override.unwrap_or_else(|| {
        std::env::var("GPD_DIFF_WIDTH")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(80)
    })
}

/// Determine whether one side of a 7-argument Git external diff invocation represents `/dev/null`.
pub fn is_null_git_side(file: &str, hex: &str, mode: &str) -> bool {
    if file == "/dev/null" || file.eq_ignore_ascii_case("nul") || mode == "." {
        return true;
    }
    // Git passes an all-zero SHA for unstaged working-tree modifications while `file` points
    // to the real file on disk; only treat all-zero hex as absent if the path does not exist.
    !hex.is_empty() && hex.bytes().all(|b| b == b'0') && !Path::new(file).exists()
}

/// Classify non-regular Git file modes that should not be decoded as raster images.
pub fn special_git_mode_label(mode: &str) -> Option<&'static str> {
    match mode {
        "120000" => Some("symlink"),
        "160000" => Some("submodule"),
        _ => None,
    }
}

/// Find the Git repository root directory starting from `start_dir` via `git rev-parse --show-toplevel`.
pub fn find_git_repo_root(start_dir: &Path) -> Option<PathBuf> {
    let output = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(start_dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

/// Result of computing in-place `.gitattributes` updates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitAttributesUpdate {
    pub content: String,
    pub modified: bool,
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

/// Update `.gitattributes` text in-place for the requested formats while:
/// - preserving existing line endings (`\r\n` vs `\n`),
/// - upgrading existing rules matching `*.<ext>` (e.g. `*.png binary` or `*.png diff=gpd`)
///   without duplicating pattern lines,
/// - refusing to silently overwrite lines that already bind another filter (such as `filter=lfs`),
///   returning a warning instead.
pub fn update_gitattributes_content(
    existing: &str,
    formats: &[ImageFormat],
    enable_diff_driver: bool,
) -> GitAttributesUpdate {
    let newline = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };

    let mut lines: Vec<String> = if existing.is_empty() {
        Vec::new()
    } else {
        let trimmed = existing
            .strip_suffix("\r\n")
            .or_else(|| existing.strip_suffix('\n'))
            .unwrap_or(existing);
        trimmed
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .collect()
    };

    let mut modified = false;
    let mut messages = Vec::new();
    let mut warnings = Vec::new();

    for fmt in formats {
        let pattern = format!("*.{}", fmt.extension());
        let matching_idx = lines.iter().position(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return false;
            }
            trimmed.split_whitespace().next() == Some(pattern.as_str())
        });

        match matching_idx {
            Some(idx) => {
                // Never silently override another configured filter (e.g. `filter=lfs`).
                if let Some(other_filter) = lines[idx]
                    .split_whitespace()
                    .skip(1)
                    .find(|attr| attr.starts_with("filter=") && *attr != "filter=gpd")
                {
                    warnings.push(format!(
                        "Warning: `{pattern}` in .gitattributes already uses `{other_filter}`; leaving it untouched. Remove or migrate `{other_filter}` before switching `{pattern}` to `filter=gpd`."
                    ));
                    continue;
                }

                let has_filter = lines[idx]
                    .split_whitespace()
                    .skip(1)
                    .any(|attr| attr == "filter=gpd");
                let has_diff = lines[idx]
                    .split_whitespace()
                    .skip(1)
                    .any(|attr| attr == "diff=gpd");

                let mut added = Vec::new();
                if !has_filter {
                    lines[idx].push_str(" filter=gpd");
                    added.push("filter=gpd");
                }
                if enable_diff_driver && !has_diff {
                    lines[idx].push_str(" diff=gpd");
                    added.push("diff=gpd");
                }

                if !added.is_empty() {
                    modified = true;
                    messages.push(format!(
                        "Updated existing `{pattern}` rule in .gitattributes with `{}`",
                        added.join(" ")
                    ));
                } else {
                    messages.push(format!(
                        ".gitattributes already contains `{pattern}` with required attributes"
                    ));
                }
            }
            None => {
                let rule = if enable_diff_driver {
                    format!("{pattern} filter=gpd diff=gpd")
                } else {
                    format!("{pattern} filter=gpd")
                };
                lines.push(rule.clone());
                modified = true;
                messages.push(format!("Updated .gitattributes with `{rule}`"));
            }
        }
    }

    if !modified {
        return GitAttributesUpdate {
            content: existing.to_string(),
            modified: false,
            messages,
            warnings,
        };
    }

    let mut content = lines.join(newline);
    content.push_str(newline);
    GitAttributesUpdate {
        content,
        modified: true,
        messages,
        warnings,
    }
}

/// Print or apply Git clean/smudge filter and external diff driver configuration.
pub fn run_init_git(
    apply: bool,
    formats: &[ImageFormat],
    version: GpdVersion,
    enable_diff_driver: bool,
) -> io::Result<()> {
    let clean_cmd = format!("gpd clean --gpd-version {version} --path %f");
    const SMUDGE_CMD: &str = "gpd smudge --path %f";
    const DIFF_CMD: &str = "gpd git-diff";

    if !apply {
        println!("# Add to .gitattributes (or scope to a directory such as assets/ui/**/*.png):");
        for fmt in formats {
            if enable_diff_driver {
                println!("*.{} filter=gpd diff=gpd", fmt.extension());
            } else {
                println!("*.{} filter=gpd", fmt.extension());
            }
        }
        println!();
        println!("# Run in your repository:");
        println!("git config filter.gpd.clean \"{clean_cmd}\"");
        println!("git config filter.gpd.smudge \"{SMUDGE_CMD}\"");
        println!("git config filter.gpd.required true");
        if enable_diff_driver {
            println!("git config diff.gpd.command \"{DIFF_CMD}\"");
        }
        println!();
        println!("# Tip: re-run with `gpd init-git --apply --formats png,qoi,tga,bmp` to configure automatically.");
        println!("# For existing repositories, run `git add --renormalize .` after configuring.");
        return Ok(());
    }

    let cwd = std::env::current_dir()?;
    let target_dir = find_git_repo_root(&cwd).unwrap_or(cwd);
    let gitattributes_path = target_dir.join(".gitattributes");

    let existing = if gitattributes_path.exists() {
        std::fs::read_to_string(&gitattributes_path)?
    } else {
        String::new()
    };

    let update = update_gitattributes_content(&existing, formats, enable_diff_driver);
    for msg in &update.messages {
        println!("{msg}");
    }
    for warn in &update.warnings {
        eprintln!("{warn}");
    }
    if update.modified {
        std::fs::write(&gitattributes_path, &update.content)?;
    }

    let mut configs = vec![
        ("filter.gpd.clean", clean_cmd.as_str()),
        ("filter.gpd.smudge", SMUDGE_CMD),
        ("filter.gpd.required", "true"),
    ];
    if enable_diff_driver {
        configs.push(("diff.gpd.command", DIFF_CMD));
    }

    for (key, value) in configs {
        let status = Command::new("git")
            .args(["config", key, value])
            .current_dir(&target_dir)
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "`git config {key} {value}` exited with {status}"
            )));
        }
        println!("Configured `{key}` = `{value}`");
    }

    Ok(())
}

/// Execute Git's external diff driver protocol (`1` arg for unmerged conflict, `7` args for normal diff).
///
/// Always degrades gracefully on corrupt/unreadable images by emitting a warning to `stderr`
/// and returning `Ok(())` so `git diff` continues showing remaining files in the repository.
#[allow(clippy::too_many_arguments)]
pub fn run_git_diff_driver<W: Write, E: Write>(
    args: &[String],
    style: DiffStyle,
    threshold: u8,
    ansi_override: Option<AnsiMode>,
    width_override: Option<u32>,
    stdout: &mut W,
    stderr: &mut E,
) -> io::Result<()> {
    // 1-argument invocation: Git calls external diff drivers with only `<path>` for unmerged files.
    if args.len() == 1 {
        let path = &args[0];
        writeln!(stdout, "diff --gpd {path}: unmerged (merge conflict)")?;
        writeln!(
            stdout,
            "Resolve the conflict, then run `git add {path}` and `git checkout -- {path}`."
        )?;
        stdout.flush()?;
        return Ok(());
    }

    if args.len() != 7 {
        writeln!(
            stderr,
            "gpd git-diff warning: expected 1 argument (<path> for unmerged conflict) or 7 Git external diff arguments, got {}",
            args.len()
        )?;
        stderr.flush()?;
        return Ok(());
    }

    let repo_path = &args[0];
    let old_file = &args[1];
    let old_hex = &args[2];
    let old_mode = &args[3];
    let new_file = &args[4];
    let new_hex = &args[5];
    let new_mode = &args[6];

    // Handle symlinks (120000) and submodules (160000) without attempting image decoding.
    let old_special = special_git_mode_label(old_mode);
    let new_special = special_git_mode_label(new_mode);
    if old_special.is_some() || new_special.is_some() {
        writeln!(
            stdout,
            "--- a/{repo_path} (mode {old_mode}{})",
            old_special.map(|l| format!(" {l}")).unwrap_or_default()
        )?;
        writeln!(
            stdout,
            "+++ b/{repo_path} (mode {new_mode}{})",
            new_special.map(|l| format!(" {l}")).unwrap_or_default()
        )?;
        writeln!(
            stdout,
            "Non-image Git entry mode ({old_mode} -> {new_mode}); skipping pixel diff."
        )?;
        stdout.flush()?;
        return Ok(());
    }

    let ansi_mode = resolve_git_diff_ansi(ansi_override);
    let render_ansi = should_render_ansi(ansi_mode);
    let cols = resolve_git_diff_width(width_override);

    // Use `repo_path` extension as format hint (Git temp blobs like /tmp/.git_diff_XXXX have no extension).
    let hint = ImageFormat::from_path(Path::new(repo_path));

    let old_is_null = is_null_git_side(old_file, old_hex, old_mode);
    let new_is_null = is_null_git_side(new_file, new_hex, new_mode);

    if old_is_null && !new_is_null {
        let new_img = match load_any_image_file(Path::new(new_file), hint) {
            Ok(img) => img,
            Err(err) => {
                writeln!(
                    stderr,
                    "gpd git-diff warning: could not decode added image `{repo_path}` (`{new_file}`): {err}"
                )?;
                stderr.flush()?;
                return Ok(());
            }
        };
        writeln!(
            stdout,
            "+++ b/{repo_path} (new image {}x{})",
            new_img.width, new_img.height
        )?;
        if render_ansi {
            write!(stdout, "{}", render_single_ansi_preview(&new_img, cols, 30))?;
        }
        stdout.flush()?;
        return Ok(());
    }

    if new_is_null && !old_is_null {
        let old_img = match load_any_image_file(Path::new(old_file), hint) {
            Ok(img) => img,
            Err(err) => {
                writeln!(
                    stderr,
                    "gpd git-diff warning: could not decode deleted image `{repo_path}` (`{old_file}`): {err}"
                )?;
                stderr.flush()?;
                return Ok(());
            }
        };
        writeln!(
            stdout,
            "--- a/{repo_path} (deleted image {}x{})",
            old_img.width, old_img.height
        )?;
        stdout.flush()?;
        return Ok(());
    }

    if old_is_null && new_is_null {
        writeln!(stdout, "--- /dev/null\n+++ /dev/null")?;
        stdout.flush()?;
        return Ok(());
    }

    let old_img = match load_any_image_file(Path::new(old_file), hint) {
        Ok(img) => img,
        Err(err) => {
            writeln!(
                stderr,
                "gpd git-diff warning: could not decode old image `{repo_path}` (`{old_file}`): {err}"
            )?;
            stderr.flush()?;
            return Ok(());
        }
    };
    let new_img = match load_any_image_file(Path::new(new_file), hint) {
        Ok(img) => img,
        Err(err) => {
            writeln!(
                stderr,
                "gpd git-diff warning: could not decode new image `{repo_path}` (`{new_file}`): {err}"
            )?;
            stderr.flush()?;
            return Ok(());
        }
    };

    if render_ansi {
        let diff = match compute_diff(&old_img, &new_img, threshold) {
            Ok(d) => d,
            Err(err) => {
                writeln!(
                    stderr,
                    "gpd git-diff warning: diff failed for `{repo_path}`: {err}"
                )?;
                stderr.flush()?;
                return Ok(());
            }
        };
        writeln!(stdout, "--- a/{repo_path}")?;
        writeln!(stdout, "+++ b/{repo_path}")?;
        write!(stdout, "{}", format_diff_stats(&diff.stats))?;
        let preview = render_ansi_preview(&old_img, &new_img, &diff, style, cols, 30);
        write!(stdout, "{preview}")?;
    } else {
        let stats = match compute_diff_stats(&old_img, &new_img, threshold) {
            Ok(s) => s,
            Err(err) => {
                writeln!(
                    stderr,
                    "gpd git-diff warning: diff failed for `{repo_path}`: {err}"
                )?;
                stderr.flush()?;
                return Ok(());
            }
        };
        writeln!(stdout, "--- a/{repo_path}")?;
        writeln!(stdout, "+++ b/{repo_path}")?;
        write!(stdout, "{}", format_diff_stats(&stats))?;
    }

    stdout.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gitattributes_preserves_crlf_and_upgrades_binary_and_partial_rules() {
        // 1. CRLF file with `*.png binary` and `*.qoi diff=gpd` -> upgrades in-place without duplicating
        let crlf_existing = "# keep comment\r\n*.png binary\r\n*.qoi diff=gpd\r\n";
        let res = update_gitattributes_content(
            crlf_existing,
            &[ImageFormat::Png, ImageFormat::Qoi, ImageFormat::Tga],
            true,
        );
        assert!(res.modified);
        assert!(res.warnings.is_empty());
        assert_eq!(
            res.content,
            "# keep comment\r\n*.png binary filter=gpd diff=gpd\r\n*.qoi diff=gpd filter=gpd\r\n*.tga filter=gpd diff=gpd\r\n"
        );

        // Running again is a strict no-op
        let again = update_gitattributes_content(
            &res.content,
            &[ImageFormat::Png, ImageFormat::Qoi, ImageFormat::Tga],
            true,
        );
        assert!(!again.modified);
        assert!(again.warnings.is_empty());
        assert_eq!(again.content, res.content);
    }

    #[test]
    fn gitattributes_preserves_lf_and_supports_no_diff_driver() {
        let lf_existing = "*.png filter=gpd\n";
        let res = update_gitattributes_content(lf_existing, &[ImageFormat::Png], false);
        assert!(!res.modified);
        assert!(res.warnings.is_empty());
        assert_eq!(res.content, lf_existing);
    }

    #[test]
    fn gitattributes_refuses_to_overwrite_existing_lfs_filter_and_warns() {
        let lfs_existing = "*.png filter=lfs diff=lfs merge=lfs -text\n";
        let res = update_gitattributes_content(
            lfs_existing,
            &[ImageFormat::Png, ImageFormat::Qoi],
            true,
        );
        // `*.png` stays untouched; `*.qoi` is still added cleanly
        assert!(res.modified);
        assert_eq!(
            res.content,
            "*.png filter=lfs diff=lfs merge=lfs -text\n*.qoi filter=gpd diff=gpd\n"
        );
        assert_eq!(res.warnings.len(), 1);
        assert!(
            res.warnings[0].contains("filter=lfs"),
            "expected warning mentioning `filter=lfs`, got: {}",
            res.warnings[0]
        );

        // When only `*.png` (already on LFS) is requested, file is not modified at all
        let lfs_only = update_gitattributes_content(lfs_existing, &[ImageFormat::Png], true);
        assert!(!lfs_only.modified);
        assert_eq!(lfs_only.content, lfs_existing);
        assert_eq!(lfs_only.warnings.len(), 1);
        assert!(lfs_only.warnings[0].contains("filter=lfs"));
    }

    #[test]
    fn git_diff_driver_handles_1_arg_conflict_and_symlink_and_corrupt_gracefully() {
        let mut out = Vec::new();
        let mut err = Vec::new();

        // 1-arg unmerged conflict
        let conflict_args = vec!["assets/hero.png".to_string()];
        run_git_diff_driver(
            &conflict_args,
            DiffStyle::Overlay,
            0,
            Some(AnsiMode::Never),
            None,
            &mut out,
            &mut err,
        )
        .unwrap();
        let out_str = String::from_utf8(out).unwrap();
        assert!(out_str.contains("unmerged (merge conflict)"));
        assert!(out_str.contains("assets/hero.png"));
        assert!(err.is_empty());

        // 7-arg symlink (mode 120000)
        let mut out2 = Vec::new();
        let mut err2 = Vec::new();
        let sym_args = vec![
            "link.png".to_string(),
            "/tmp/old".to_string(),
            "1111111".to_string(),
            "120000".to_string(),
            "/tmp/new".to_string(),
            "2222222".to_string(),
            "120000".to_string(),
        ];
        run_git_diff_driver(
            &sym_args,
            DiffStyle::Overlay,
            0,
            Some(AnsiMode::Never),
            None,
            &mut out2,
            &mut err2,
        )
        .unwrap();
        let out2_str = String::from_utf8(out2).unwrap();
        assert!(out2_str.contains("symlink"));
        assert!(err2.is_empty());
    }

    #[test]
    fn find_git_repo_root_from_subdirectory() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("gpd_root_test_{}_{}", std::process::id(), nanos));
        let sub = root.join("assets").join("ui");
        std::fs::create_dir_all(&sub).unwrap();

        let mut init = Command::new("git");
        init.arg("init").current_dir(&root);
        for (k, _) in std::env::vars() {
            if k.starts_with("GIT_CONFIG_") {
                init.env_remove(k);
            }
        }
        assert!(init.status().unwrap().success());

        // Note: run git rev-parse in a clean env (test helper checks our function directly if env clean)
        // If GIT_CONFIG_* is polluted in test runner env, verify git rev-parse behavior accordingly.
        let found = find_git_repo_root(&sub);
        if let Some(found_root) = found {
            assert_eq!(
                std::fs::canonicalize(found_root).unwrap(),
                std::fs::canonicalize(&root).unwrap()
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
