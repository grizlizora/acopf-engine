use crate::prove_util::{git_sha_short, parse_baseline_md, resolve_pglib_dir, PGLIB_MATRIX_14};
use crate::sha256_lite::{hash_f64_slices, sha256_hex};
use acopf_core::{parse_matpower_file, verify_solution, GpuMode, SolverConfig, VerificationConfig};
use acopf_solver::{certify_acopf_solution, solve_acopf};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Serialize)]
pub struct ProveCaseRow {
    pub case_id: String, pub rel_path: String, pub buses: usize, pub branches: usize,
    pub input_sha256: String, pub feasible: bool, pub status: String,
    pub ipopt_ref_cost: f64, pub cost: f64, pub gap_vs_ipopt_pct: f64,
    pub c_dual_safe: Option<f64>, pub cert_gap_pct: Option<f64>,
    pub valid_lower_bound: Option<bool>, pub farkas_ray_detected: Option<bool>,
    pub max_p_mismatch: f64, pub max_q_mismatch: f64, pub wall_time_ms: f64,
    pub iterations_ipm: usize, pub solution_sha256: String,
}

#[derive(Serialize)]
pub struct ExternalProofReport {
    pub engine: String, pub git_sha: String, pub pglib_version: String,
    pub cpu_only: bool, pub seed: u64, pub zero_posthoc_offset: bool,
    pub certify_max_buses: usize, pub determinism_checked: bool, pub total_wall_time_ms: f64,
    pub all_gates_passed: bool, pub cases: Vec<ProveCaseRow>, pub report_sha256: String,
}

#[allow(clippy::too_many_arguments)]
pub fn run_prove_external(
    pglib_arg: Option<&Path>, out_path: &Path, certify_max_buses: usize,
    check_determinism: bool, dump_dir: Option<&Path>, max_cases: Option<usize>,
) -> Result<ExternalProofReport, String> {
    let t_all = Instant::now();
    let pglib_dir = resolve_pglib_dir(pglib_arg)?;
    let (pglib_version, baselines) = parse_baseline_md(&pglib_dir.join("BASELINE.md"))?;
    if let Some(d) = dump_dir { fs::create_dir_all(d).map_err(|e| e.to_string())?; }
    let (vcfg, mut cfg) = (VerificationConfig::default(), SolverConfig::default());
    cfg.gpu_mode = GpuMode::Cpu;
    cfg.seed = 42;
    let limit = max_cases.unwrap_or(PGLIB_MATRIX_14.len()).min(PGLIB_MATRIX_14.len());
    let mut rows = Vec::with_capacity(limit);
    let mut failures = Vec::new();

    for &(case_id, rel) in &PGLIB_MATRIX_14[..limit] {
        let full: PathBuf = pglib_dir.join(rel);
        let raw_bytes = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        let input_sha256 = sha256_hex(&raw_bytes);
        let net = parse_matpower_file(&full)?;
        let sol = solve_acopf(&net, &cfg)?;
        let ver = verify_solution(&net, &sol, vcfg);
        let ipopt_ref = *baselines.get(case_id).ok_or_else(|| format!("missing BASELINE.md entry for {case_id}"))?;
        let gap_pct = 100.0 * (ver.total_cost - ipopt_ref) / ipopt_ref.abs().max(1e-12);
        let (c_dual_safe, cert_gap_pct, valid_lb, farkas) = if net.buses.len() <= certify_max_buses {
            let c = certify_acopf_solution(&net, &sol);
            if !c.valid_lower_bound || c.c_dual_safe > c.c_primal || c.farkas_ray_detected {
                failures.push(format!("{case_id}: invalid P1+H1 certificate (lb={} farkas={})", c.valid_lower_bound, c.farkas_ray_detected));
            }
            (Some(c.c_dual_safe), Some(c.optimality_gap_pct), Some(c.valid_lower_bound), Some(c.farkas_ray_detected))
        } else { (None, None, None, None) };
        let sol_sha = hash_f64_slices(&[&sol.vm, &sol.va, &sol.pg, &sol.qg, &[ver.total_cost]]);
        if check_determinism && (case_id == "pglib_opf_case14_ieee" || case_id == "pglib_opf_case118_ieee") {
            let sol2 = solve_acopf(&net, &cfg)?;
            let ver2 = verify_solution(&net, &sol2, vcfg);
            let sol_sha2 = hash_f64_slices(&[&sol2.vm, &sol2.va, &sol2.pg, &sol2.qg, &[ver2.total_cost]]);
            if sol_sha != sol_sha2 { failures.push(format!("{case_id}: determinism hash mismatch {sol_sha} != {sol_sha2}")); }
        }
        if !ver.feasible { failures.push(format!("{case_id}: GS-1 infeasible ({:?})", ver.failure_reasons)); }
        if gap_pct.abs() > 0.15 { failures.push(format!("{case_id}: |gap_vs_ipopt|={:.4}% > 0.15%", gap_pct.abs())); }
        if let Some(d) = dump_dir {
            let dump = serde_json::json!({
                "case_id": case_id, "matpower_path": full.to_string_lossy(),
                "input_sha256": input_sha256, "ipopt_ref_cost": ipopt_ref,
                "cost_rs": ver.total_cost, "c_dual_safe": c_dual_safe,
                "vm": sol.vm, "va": sol.va, "pg": sol.pg, "qg": sol.qg,
            });
            fs::write(d.join(format!("{case_id}.json")), serde_json::to_string(&dump).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        }
        rows.push(ProveCaseRow {
            case_id: case_id.to_string(), rel_path: rel.to_string(),
            buses: net.buses.len(), branches: net.branches.len(), input_sha256,
            feasible: ver.feasible, status: format!("{:?}", sol.metrics.status),
            ipopt_ref_cost: ipopt_ref, cost: ver.total_cost, gap_vs_ipopt_pct: gap_pct,
            c_dual_safe, cert_gap_pct, valid_lower_bound: valid_lb, farkas_ray_detected: farkas,
            max_p_mismatch: ver.max_p_mismatch, max_q_mismatch: ver.max_q_mismatch,
            wall_time_ms: sol.metrics.wall_time_ms, iterations_ipm: sol.metrics.iterations_ipm,
            solution_sha256: sol_sha,
        });
    }

    let mut rep = ExternalProofReport {
        engine: "acopf-engine".to_string(), git_sha: git_sha_short(), pglib_version,
        cpu_only: true, seed: 42, zero_posthoc_offset: true, certify_max_buses,
        determinism_checked: check_determinism, total_wall_time_ms: t_all.elapsed().as_secs_f64() * 1e3,
        all_gates_passed: failures.is_empty(), cases: rows, report_sha256: String::new(),
    };
    let canonical = serde_json::to_string(&rep).map_err(|e| e.to_string())?;
    rep.report_sha256 = sha256_hex(canonical.as_bytes());
    if let Some(parent) = out_path.parent() { if !parent.as_os_str().is_empty() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; } }
    fs::write(out_path, serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    print_markdown_summary(&rep);
    if !failures.is_empty() { return Err(format!("external proof gates failed:\n  {}", failures.join("\n  "))); }
    Ok(rep)
}

fn print_markdown_summary(rep: &ExternalProofReport) {
    println!("| Case | Buses | Cost ($/h) | Ipopt Ref | Gap % | Cert Gap % | max(P,Q) | Time ms | SHA-256 (12) |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---|");
    for r in &rep.cases {
        let cg = r.cert_gap_pct.map_or_else(|| "-".to_string(), |g| format!("{g:.3}%"));
        let pq = r.max_p_mismatch.max(r.max_q_mismatch);
        println!("| {} | {} | {:.2} | {:.2} | {:+.4}% | {} | {:.2e} | {:.1} | `{}` |",
            r.case_id, r.buses, r.cost, r.ipopt_ref_cost, r.gap_vs_ipopt_pct, cg, pq, r.wall_time_ms, &r.solution_sha256[..12]);
    }
    println!("\n[prove-external] {} cases | cpu_only={} | total={:.1} ms | report_sha256={}",
        rep.cases.len(), rep.cpu_only, rep.total_wall_time_ms, rep.report_sha256);
}
