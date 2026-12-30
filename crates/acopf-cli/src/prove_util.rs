use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const PGLIB_MATRIX_14: &[(&str, &str)] = &[
    ("pglib_opf_case14_ieee", "pglib_opf_case14_ieee.m"),
    ("pglib_opf_case14_ieee__api", "api/pglib_opf_case14_ieee__api.m"),
    ("pglib_opf_case14_ieee__sad", "sad/pglib_opf_case14_ieee__sad.m"),
    ("pglib_opf_case57_ieee", "pglib_opf_case57_ieee.m"),
    ("pglib_opf_case118_ieee", "pglib_opf_case118_ieee.m"),
    ("pglib_opf_case118_ieee__api", "api/pglib_opf_case118_ieee__api.m"),
    ("pglib_opf_case118_ieee__sad", "sad/pglib_opf_case118_ieee__sad.m"),
    ("pglib_opf_case200_activ", "pglib_opf_case200_activ.m"),
    ("pglib_opf_case300_ieee", "pglib_opf_case300_ieee.m"),
    ("pglib_opf_case300_ieee__api", "api/pglib_opf_case300_ieee__api.m"),
    ("pglib_opf_case300_ieee__sad", "sad/pglib_opf_case300_ieee__sad.m"),
    ("pglib_opf_case1354_pegase", "pglib_opf_case1354_pegase.m"),
    ("pglib_opf_case2869_pegase", "pglib_opf_case2869_pegase.m"),
    ("pglib_opf_case10000_goc", "pglib_opf_case10000_goc.m"),
];

pub fn resolve_pglib_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.join("BASELINE.md").is_file() { return Ok(p.to_path_buf()); }
        return Err(format!("--pglib-dir '{}' missing BASELINE.md", p.display()));
    }
    if let Ok(env_p) = std::env::var("PGLIB_DIR") {
        let p = PathBuf::from(&env_p);
        if p.join("BASELINE.md").is_file() { return Ok(p); }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let candidates = [
        cwd.join("data/pglib-opf"),
        cwd.join("../дослідження_AC-OPF/код_github/pglib-opf"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/pglib-opf"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../дослідження_AC-OPF/код_github/pglib-opf"),
    ];
    for c in candidates {
        if c.join("BASELINE.md").is_file() { return Ok(c); }
    }
    Err(
        "PGLib-OPF dataset not found. Provide --pglib-dir <PATH>, set $PGLIB_DIR, or clone:\n  git clone --depth 1 --branch v23.07 https://github.com/power-grid-lib/pglib-opf.git data/pglib-opf"
            .to_string(),
    )
}

/// Parses official PGLib-OPF `BASELINE.md` Markdown tables (`TYP`, `API`, `SAD`) dynamically.
/// Column layout: `| case | buses | branches | DC | AC ($/h) | ...`.
pub fn parse_baseline_md(path: &Path) -> Result<(String, HashMap<String, f64>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut version = "unknown".to_string();
    let mut map = HashMap::new();
    for line in text.lines() {
        let s = line.trim();
        if version == "unknown" {
            if let Some(pos) = s.find("v2") {
                let tok: String = s[pos..].chars().take_while(|c| !c.is_whitespace() && *c != ')').collect();
                if tok.len() >= 4 { version = tok; }
            }
        }
        if !s.starts_with('|') { continue; }
        let cols: Vec<&str> = s.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
        if cols.len() >= 5 && cols[0].starts_with("pglib_opf_") {
            if let Ok(ac_cost) = cols[4].parse::<f64>() {
                if ac_cost.is_finite() { map.insert(cols[0].to_string(), ac_cost); }
            }
        }
    }
    if map.is_empty() { return Err(format!("no PGLib AC baselines parsed from {}", path.display())); }
    Ok((version, map))
}

pub fn git_sha_short() -> String {
    let out = Command::new("git").args(["rev-parse", "--short", "HEAD"]).output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}
