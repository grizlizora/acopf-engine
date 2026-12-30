use crate::td_bench_gen::{build_td_million_grid, peak_rss_mb};
use acopf_core::{parse_matpower_file, verify_solution, SolverConfig, VerificationConfig};
use acopf_solver::solve_acopf;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Serialize)]
pub struct BenchRow {
    pub case_name: String,
    pub buses: usize,
    pub branches: usize,
    pub feasible: bool,
    pub cost: f64,
    pub wall_time_ms: f64,
    pub peak_rss_mb: f64,
    pub nnz_l: usize,
    pub p6_reflux_drift_i128: i128,
    pub iterations_ipm: usize,
    pub iterations_pdas: usize,
    pub woodbury_updates: usize,
    pub max_p_mismatch: f64,
    pub max_q_mismatch: f64,
    pub td_compressed_buses: usize,
    pub warmstart_gate: String,
}

pub fn run_bench_suite(pglib_dir: &Path, suite: &str, cfg: &SolverConfig) -> Result<Vec<BenchRow>, String> {
    let vcfg = VerificationConfig::default();
    if suite == "td-1m" {
        let backbone = parse_matpower_file(pglib_dir.join("pglib_opf_case2000_goc.m"))?;
        let net = build_td_million_grid(&backbone, 1_000_000, cfg.seed);
        let sol = solve_acopf(&net, cfg)?;
        let ver = verify_solution(&net, &sol, vcfg);
        return Ok(vec![BenchRow {
            case_name: "td_1m_case2000_goc".to_string(),
            buses: net.buses.len(), branches: net.branches.len(),
            feasible: ver.feasible, cost: ver.total_cost,
            wall_time_ms: sol.metrics.wall_time_ms, peak_rss_mb: peak_rss_mb(),
            nnz_l: sol.metrics.nnz_l, p6_reflux_drift_i128: sol.metrics.p6_reflux_drift_i128,
            iterations_ipm: sol.metrics.iterations_ipm, iterations_pdas: sol.metrics.iterations_pdas,
            woodbury_updates: sol.metrics.woodbury_updates,
            max_p_mismatch: ver.max_p_mismatch, max_q_mismatch: ver.max_q_mismatch,
            td_compressed_buses: sol.metrics.td_compressed_buses,
            warmstart_gate: sol.metrics.warmstart_gate,
        }]);
    }

    let files: Vec<&str> = match suite {
        "pglib-fast" => vec![
            "pglib_opf_case14_ieee.m", "api/pglib_opf_case14_ieee__api.m",
            "sad/pglib_opf_case14_ieee__sad.m", "pglib_opf_case30_ieee.m",
            "pglib_opf_case118_ieee.m", "api/pglib_opf_case118_ieee__api.m",
            "sad/pglib_opf_case118_ieee__sad.m", "pglib_opf_case300_ieee.m",
        ],
        "pglib-tier2" => vec![
            "pglib_opf_case14_ieee.m", "pglib_opf_case118_ieee.m",
            "pglib_opf_case300_ieee.m", "pglib_opf_case1354_pegase.m",
            "pglib_opf_case2869_pegase.m",
        ],
        "pglib-tier3" => vec![
            "pglib_opf_case10000_goc.m", "pglib_opf_case30000_goc.m",
        ],
        "pglib-experimental" => vec![
            "pglib_opf_case78484_epigrids.m",
        ],
        other => vec![other],
    };
    files.iter().map(|rel| {
        let full: PathBuf = pglib_dir.join(rel);
        let net = acopf_core::load_grid(&full.to_string_lossy())?;
        let sol = solve_acopf(&net, cfg)?;
        let ver = verify_solution(&net, &sol, vcfg);
        Ok(BenchRow {
            case_name: net.name, buses: net.buses.len(), branches: net.branches.len(),
            feasible: ver.feasible, cost: ver.total_cost,
            wall_time_ms: sol.metrics.wall_time_ms, peak_rss_mb: peak_rss_mb(),
            nnz_l: sol.metrics.nnz_l, p6_reflux_drift_i128: sol.metrics.p6_reflux_drift_i128,
            iterations_ipm: sol.metrics.iterations_ipm, iterations_pdas: sol.metrics.iterations_pdas,
            woodbury_updates: sol.metrics.woodbury_updates,
            max_p_mismatch: ver.max_p_mismatch, max_q_mismatch: ver.max_q_mismatch,
            td_compressed_buses: sol.metrics.td_compressed_buses,
            warmstart_gate: sol.metrics.warmstart_gate,
        })
    }).collect()
}

pub fn screen_n1_contingencies(
    grid_path: &Path, limit: usize, cfg: &SolverConfig,
) -> Result<serde_json::Value, String> {
    let base = acopf_core::load_grid(&grid_path.to_string_lossy())?;
    let items = acopf_solver::n1_fast_screen::screen_n1_three_tier(&base, limit, cfg, 10_000.0)?;
    let results: Vec<serde_json::Value> = items.iter().map(|it| serde_json::json!({
        "outage_branch": it.branch_idx, "from_id": it.from_id, "to_id": it.to_id,
        "is_bridge": it.is_bridge, "leverage_score": it.leverage_score,
        "predicted_max_loading": it.predicted_max_loading, "n_islands_post": it.n_islands_post,
        "feasible": it.feasible, "cost": it.cost, "voll_cost": it.voll_cost,
        "max_pq_mismatch": it.max_pq_mismatch, "wall_time_ms": it.wall_time_ms,
    })).collect();
    Ok(serde_json::json!({ "case": base.name, "tested_contingencies": results.len(), "results": results }))
}
