use acopf_core::{load_grid, SolverConfig, StorageUnit};
use acopf_solver::{solve_acopf_series, solve_acopf_series_with_storage};
use std::fs;
use std::path::Path;

pub fn run_series_cmd(
    grid_paths: &[String], storage_json: Option<&Path>, damped: bool, cfg: &SolverConfig,
) -> Result<String, String> {
    if grid_paths.is_empty() { return Err("provide at least one grid file".into()); }
    let mut grids = Vec::with_capacity(grid_paths.len());
    for p in grid_paths { grids.push(load_grid(p)?); }
    if let Some(sp) = storage_json {
        let raw = fs::read_to_string(sp).map_err(|e| format!("read storage JSON failed: {e}"))?;
        let units: Vec<StorageUnit> = serde_json::from_str(&raw).map_err(|e| format!("parse StorageUnit[] failed: {e}"))?;
        for u in &units { u.validate()?; }
        let traj = solve_acopf_series_with_storage(&grids, &units, cfg, damped)?;
        serde_json::to_string_pretty(&serde_json::json!({
            "ok": true, "converged": traj.converged, "outer_iters": traj.outer_iters,
            "max_soc_violation": traj.max_soc_violation, "p_dispatch": traj.p_dispatch,
            "soc": traj.soc, "solutions": traj.solutions,
        })).map_err(|e| e.to_string())
    } else {
        let sols = solve_acopf_series(&grids, cfg, damped)?;
        serde_json::to_string_pretty(&serde_json::json!({
            "ok": true, "periods": sols.len(), "solutions": sols,
        })).map_err(|e| e.to_string())
    }
}
