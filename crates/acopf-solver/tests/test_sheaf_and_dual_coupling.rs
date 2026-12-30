use acopf_core::{parse_matpower_file, verify_solution, P6SheafMode, SolverConfig, VerificationConfig};
use acopf_solver::p6_sheaf_solver::run_p6_sheaf_relaxation;
use acopf_solver::{certify_acopf_solution, solve_acopf};
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn phase9d_honest_h4_and_p6_defaults_and_modes() {
    let def = SolverConfig::default();
    assert!(!def.enable_fas_warmstart, "#15: H4 must default off on single machine");
    assert_eq!(def.fas_min_buses, 15_000, "#15: explicit H4 threshold must be 15,000");
    assert_eq!(def.p6_sheaf_mode, P6SheafMode::Off, "#17: P6 must default Off on single machine");

    // #16: Explicit H4 warm-start on case118 converges to exact GS-1 optimal cost
    let net = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let cold = solve_acopf(&net, &def).unwrap();
    let mut h4_cfg = def.clone();
    h4_cfg.enable_fas_warmstart = true;
    h4_cfg.fas_min_buses = 40;
    let warm = solve_acopf(&net, &h4_cfg).unwrap();
    let vcfg = VerificationConfig::default();
    assert!(verify_solution(&net, &cold, vcfg).feasible);
    assert!(verify_solution(&net, &warm, vcfg).feasible);
    let rel_cost = (warm.metrics.objective_cost - cold.metrics.objective_cost).abs() / cold.metrics.objective_cost.abs().max(1.0);
    assert!(rel_cost < 1e-4, "H4 warm-start cost drift {rel_cost:.2e}");

    // #17: DistributedMultiArea ADMM sheaf solver reduces seam mismatch with exact i128 conservation
    let nb = net.buses.len();
    let mut vm0 = cold.vm.clone();
    let mut va0 = cold.va.clone();
    for i in 0..nb {
        vm0[i] = (vm0[i] + if i % 2 == 0 { 0.015 } else { -0.015 }).clamp(net.buses[i].vmin, net.buses[i].vmax);
        va0[i] += if i % 3 == 0 { 0.03 } else { -0.02 };
    }
    let rep = run_p6_sheaf_relaxation(&net, &vm0, &va0, 4, 42, true);
    assert!(rep.activated, "P6 must activate with force_activate=true");
    assert_eq!(rep.reflux_drift_i128, 0, "P6 exact i128 seam flux conservation violated");
    assert!(rep.max_seam_mismatch < rep.initial_seam_mismatch,
        "P6 ADMM must reduce seam mismatch: init={:.3e} final={:.3e}", rep.initial_seam_mismatch, rep.max_seam_mismatch);

    // #18-#20: P1+H1 tight sound certificate on case118
    let cert = certify_acopf_solution(&net, &cold);
    assert!(cert.valid_lower_bound && cert.c_dual_safe <= cert.c_primal);
    assert!(cert.optimality_gap_pct < 2.0, "case118 gap {:.3}% >= 2.0%", cert.optimality_gap_pct);

    // 10D.3: Reactive H4 fallback triggers automatically when cold start hits MaxIterations (enable_fas_warmstart=false!)
    let mut tight_cfg = def.clone();
    tight_cfg.max_ipm_iters = 1;
    tight_cfg.enable_pdas_polish = false;
    let react = solve_acopf(&net, &tight_cfg).unwrap();
    assert_ne!(react.metrics.warmstart_gate, "cold_start", "reactive H4 fallback must trigger on MaxIterations");
    assert!(react.metrics.iterations_coarse_ipm > 0);
}
