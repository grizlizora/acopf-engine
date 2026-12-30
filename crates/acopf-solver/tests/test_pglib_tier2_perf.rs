use acopf_core::{parse_matpower_file, verify_solution, GpuMode, SolveStatus, SolverConfig, VerificationConfig};
use acopf_solver::{
    compute_hv_loss_shift_matrix, compute_hv_loss_shift_vec, detect_radial_feeders, solve_acopf,
};
use rayon::prelude::*;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn p5_om_tree_loss_shift_matches_exact_matrix_and_preserves_kkt() {
    let base = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let mut net = base.clone();
    let mut next_id = net.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let attach: Vec<usize> = (0..base.buses.len()).filter(|&i| i != base.ref_bus_idx).collect();
    for f in 0..12 {
        let mut parent = attach[f % attach.len()];
        for d in 0..5 {
            let (idx, id) = (net.buses.len(), next_id);
            next_id += 1;
            net.bus_id_to_idx.insert(id, idx);
            net.buses.push(acopf_core::Bus {
                id, bus_type: acopf_core::BusType::Pq, pd: 0.002 / ((d + 1) as f64), qd: 0.0005 / ((d + 1) as f64),
                gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66,
            });
            let (g_ser, b_ser) = acopf_core::Branch::series_admittance(0.004, 0.008);
            net.branches.push(acopf_core::Branch {
                from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id,
                r: 0.004, x: 0.008, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0,
                rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
            });
            parent = idx;
        }
    }
    let feeders = detect_radial_feeders(&net);
    assert!(!feeders.is_empty());
    let f0 = &feeders[0];
    let hv = compute_hv_loss_shift_matrix(&net, f0);
    let ell: Vec<f64> = (0..f0.nodes.len()).map(|k| 0.01 * ((k + 1) as f64)).collect();
    let y_fast = compute_hv_loss_shift_vec(&net, &f0.nodes, &ell);
    for r in 0..f0.nodes.len() {
        let y_mat: f64 = (0..f0.nodes.len()).map(|c| hv[r][c] * ell[c]).sum();
        assert!((y_fast[r] - y_mat).abs() < 1e-13, "O(m) tree mismatch at {r}: {} vs {}", y_fast[r], y_mat);
    }
    let sol = solve_acopf(&net, &SolverConfig::default()).expect("p5 solve");
    assert!(sol.metrics.td_compressed_buses >= 60);
    assert!(sol.kkt.is_some(), "P5 reconstructed solution must preserve KktTriple");
    let rep = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(rep.feasible, "GS-1 failed: {:?}", rep.failure_reasons);
}

#[test]
fn append_only_exp_ineqs_runs_nd_once() {
    for name in ["pglib_opf_case118_ieee.m", "pglib_opf_case300_ieee.m", "pglib_opf_case1354_pegase.m", "pglib_opf_case2000_goc.m"] {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let model = acopf_solver::nlp_model::AcOpfModel::new(&net);
        let mut st = model.initial_state();
        let mut bus = acopf_solver::LyapunovBus::default();
        let mut sess = acopf_solver::ipm_handoff::IpmSession::new(&model, 1e-8, 1e-6);
        let out = acopf_solver::elastic_homotopy::run_elastic_ipm(
            &model, &mut st, &mut bus, &mut sess, 80, 0.1, false, 1e-8, 1e-6, true,
        ).unwrap();
        assert!(out.converged, "{name} did not converge");
        assert_eq!(sess.kkt.nd_analyses, 1, "{name} ran ND {} times (expected 1)", sess.kkt.nd_analyses);
    }
}

#[test]
#[ignore = "Release Tier-2 PGLib performance gate"]
fn release_pglib_tier2_perf_gate() {
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let mut cfg = SolverConfig::default();
    cfg.enable_fas_warmstart = false;
    cfg.gpu_mode = GpuMode::Cpu;
    let perf_scale: f64 = std::env::var("ACOPF_PERF_SCALE").ok().and_then(|s| s.parse().ok()).filter(|&v: &f64| v.is_finite() && v >= 1.0).unwrap_or(1.0);
    // Warm up CPU / allocator on case14
    let c14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let _ = solve_acopf(&c14, &cfg).unwrap();

    let run_one = |name: &str, max_ms: f64| {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let sol = solve_acopf(&net, &cfg).expect(name);
        let rep = verify_solution(&net, &sol, vcfg);
        eprintln!(
            "[tier2] {name:30} wall={:6.1}ms ipm={:2} pdas={:2} wb={} pq={:.1e} kkt={:.1e} cost={:.2}",
            sol.metrics.wall_time_ms, sol.metrics.iterations_ipm, sol.metrics.iterations_pdas,
            sol.metrics.woodbury_updates, rep.max_p_mismatch.max(rep.max_q_mismatch),
            sol.metrics.max_kkt_residual, rep.total_cost
        );
        assert!(rep.feasible, "{name} GS-1 failed: {:?}", rep.failure_reasons);
        assert_eq!(sol.metrics.status, SolveStatus::Optimal, "{name} status {:?}", sol.metrics.status);
        assert_eq!(sol.metrics.p7_snb_activations, 0, "{name} triggered P7 SNB");
        let lim = max_ms * perf_scale;
        assert!(sol.metrics.wall_time_ms <= lim, "{name} took {:.1}ms > {lim:.1}ms", sol.metrics.wall_time_ms);
    };
    // Small/medium cases (< 8192 KKT) run concurrently; large rayon-subtree cases run uncontended for honest wall-time gates
    [("pglib_opf_case118_ieee.m", 25.0), ("pglib_opf_case300_ieee.m", 35.0), ("pglib_opf_case1354_pegase.m", 150.0)]
        .par_iter().for_each(|&(n, m)| run_one(n, m));
    for (n, m) in [("pglib_opf_case2000_goc.m", 165.0), ("pglib_opf_case2869_pegase.m", 400.0)] { run_one(n, m); }
}
