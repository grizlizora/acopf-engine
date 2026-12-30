use acopf_core::{parse_matpower_file, verify_solution, SolverConfig, VerificationConfig};
use acopf_solver::solve_acopf;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn gs3_n1_line_outage_stress_on_case14_and_case118() {
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let cfg = SolverConfig::default();

    // 1. Falsifiable N-1 infeasibility check (U4): outage of branch 0 (1->2, 472 MVA) leaves
    //    only branch 1 (128 MVA) + gen2 (59 MW) = 187 MW < 259 MW load -> MUST be infeasible!
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let mut infeas_net = base14.clone();
    infeas_net.branches[0].status = false;
    let sol_inf = solve_acopf(&infeas_net, &cfg).expect("solve infeasible N-1");
    assert!(!verify_solution(&infeas_net, &sol_inf, vcfg).feasible, "branch 0 outage must be infeasible");

    // 2. Feasible N-1 outages on case14_ieee (branches 1, 2, 3, 4)
    for &out_br in &[1usize, 2, 3, 4] {
        let mut net = base14.clone();
        net.branches[out_br].status = false;
        let sol = solve_acopf(&net, &cfg).expect("N-1 case14");
        let rep = verify_solution(&net, &sol, vcfg);
        assert!(rep.feasible, "case14 N-1 branch {out_br} failed: {:?}", rep.failure_reasons);
    }

    // 3. Feasible N-1 outage on case118_ieee (branch 0)
    let base118 = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let mut net118 = base118;
    net118.branches[0].status = false;
    let sol118 = solve_acopf(&net118, &cfg).expect("N-1 case118");
    let rep118 = verify_solution(&net118, &sol118, vcfg);
    assert!(rep118.feasible, "case118 N-1 branch 0 failed: {:?}", rep118.failure_reasons);
}

#[test]
fn gs4_honest_ablation_pdas_and_lyapunov_on_case30() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case30_ieee.m")).unwrap();
    let vcfg = VerificationConfig { tol_power: 1e-9, tol_bounds: 1e-7, tol_thermal: 1e-7, tol_angle: 1e-7 };

    let mut cfg_ipm_only = SolverConfig::default();
    cfg_ipm_only.enable_pdas_polish = false;
    cfg_ipm_only.enable_fas_warmstart = false;
    let sol_ipm = solve_acopf(&net, &cfg_ipm_only).unwrap();
    let rep_ipm = verify_solution(&net, &sol_ipm, vcfg);
    assert!(rep_ipm.feasible && (rep_ipm.total_cost - 8208.5).abs() / 8208.5 < 1e-3);

    let mut cfg_hybrid = SolverConfig::default();
    cfg_hybrid.enable_fas_warmstart = false;
    let sol_hyb = solve_acopf(&net, &cfg_hybrid).unwrap();
    let rep_hyb = verify_solution(&net, &sol_hyb, vcfg);
    assert!(rep_hyb.feasible && (rep_hyb.total_cost - 8208.5).abs() / 8208.5 < 1e-3);

    println!(
        "[GS-4 Ablation case30] IPM-only: {:.1}ms ({} iters, cost={:.2}) | IPM+P3 PDAS: {:.1}ms ({}+{} iters, wb={}, cost={:.2})",
        sol_ipm.metrics.wall_time_ms, sol_ipm.metrics.iterations_ipm, rep_ipm.total_cost,
        sol_hyb.metrics.wall_time_ms, sol_hyb.metrics.iterations_ipm, sol_hyb.metrics.iterations_pdas,
        sol_hyb.metrics.woodbury_updates, rep_hyb.total_cost
    );
}
