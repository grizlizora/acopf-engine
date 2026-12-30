use crate::network::GridNetwork;
use crate::parser_json::from_json_str;
use crate::parser_matpower::{parse_matpower_file, parse_matpower_str};
use crate::parser_psse_raw::{parse_psse_raw_file, parse_psse_raw_str};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Portable PGLib-OPF directory discovery (`WP6`): checks `$PGLIB_DIR`, repo-local `data/pglib-opf`,
/// and workspace sibling `дослідження_AC-OPF/код_github/pglib-opf`.
pub fn resolve_pglib_dir() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("PGLIB_DIR") {
        let p = PathBuf::from(&env_p);
        if p.is_dir() { return Some(std::fs::canonicalize(&p).unwrap_or(p)); }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for c in [
        cwd.join("data/pglib-opf"),
        cwd.join("../data/pglib-opf"),
        cwd.join("../дослідження_AC-OPF/код_github/pglib-opf"),
        manifest.join("../../data/pglib-opf"),
        manifest.join("../../../дослідження_AC-OPF/код_github/pglib-opf"),
    ] {
        if c.is_dir() { return Some(std::fs::canonicalize(&c).unwrap_or(c)); }
    }
    None
}

/// Resolves a relative path inside the PGLib-OPF dataset (`WP6`).
pub fn pglib_case_path(rel: &str) -> PathBuf {
    resolve_pglib_dir()
        .expect("PGLib-OPF directory not found (set $PGLIB_DIR or clone into data/pglib-opf)")
        .join(rel)
}

/// Unified grid loader supporting `.m` (MATPOWER), `.json` (canonical/PowerModels), `.raw` (PSS/E v33),
/// and `"-"` (`stdin` with automatic format detection).
pub fn load_grid(path_or_stdin: &str) -> Result<GridNetwork, String> {
    if path_or_stdin == "-" {
        let mut raw = String::new();
        std::io::stdin().read_to_string(&mut raw).map_err(|e| format!("read stdin failed: {e}"))?;
        return load_grid_str(&raw, None);
    }
    let p = Path::new(path_or_stdin);
    match p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("json") => {
            let raw = std::fs::read_to_string(p).map_err(|e| format!("read JSON failed: {e}"))?;
            from_json_str(raw.strip_prefix('\u{FEFF}').unwrap_or(&raw))
        }
        Some("raw") => parse_psse_raw_file(p),
        _ => parse_matpower_file(p),
    }
}

/// Unified string grid loader with optional format hint (`"json"`, `"matpower"`, `"raw"`) or auto-detection.
pub fn load_grid_str(raw: &str, hint: Option<&str>) -> Result<GridNetwork, String> {
    let raw = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    let trimmed = raw.trim_start();
    match hint.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("json") => from_json_str(raw),
        Some("raw") | Some("psse") => parse_psse_raw_str(raw, "stdin_raw"),
        Some("m") | Some("matpower") => parse_matpower_str(raw),
        _ => {
            if trimmed.starts_with('{') { from_json_str(raw) }
            else if raw.contains("mpc.") || trimmed.starts_with("function ") { parse_matpower_str(raw) }
            else { parse_psse_raw_str(raw, "stdin_raw") }
        }
    }
}
