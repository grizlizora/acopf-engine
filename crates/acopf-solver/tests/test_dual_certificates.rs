use acopf_core::{parse_matpower_file, verify_solution, Branch, Bus, BusType, Generator, GridNetwork, SolverConfig, VerificationConfig};
use acopf_solver::h1_neg_lmp::DualMoat;
use acopf_solver::p1_edge_cone::{edge_lagrangian_coeffs, min_cs_sector_coeff};
use acopf_solver::p1_hodge_h1::solve_weighted_hodge_h1;
use acopf_solver::p1_safe_dual::{evaluate_safe_dual_bound_opts, SafeDualOpts};
use acopf_solver::p1_tree_cover::build_trw_tree_cover;
use acopf_solver::{certify_acopf_solution, solve_acopf};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn p1_edge_cone_phase_shifter_soundness_and_hodge_h1() {
    let c14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let cover = build_trw_tree_cover(&c14, 6);
    assert!(cover.n_trees >= 2);

    // Exact cone identity
    let br = &c14.branches[0];
    let (vi, vj, ti, tj) = (1.04, 0.98, 0.12, -0.05);
    let fl = acopf_core::branch_flows(br, vi, vj, ti, tj);
    let (lpi, lqi, lpj, lqj) = (35.2, -4.1, 38.7, 2.3);
    let direct = lpi * fl.p_f + lqi * fl.q_f + lpj * fl.p_t + lqj * fl.q_t;
    let coeffs = edge_lagrangian_coeffs(br, lpi, lqi, lpj, lqj);
    let delta = ti - tj - br.shift_rad;
    let via_cone = coeffs.a_i * vi * vi + coeffs.a_j * vj * vj + coeffs.a_c * vi * vj * delta.cos() + coeffs.a_s * vi * vj * delta.sin();
    assert!((direct - via_cone).abs() < 1e-12);

    // C5 + #19: Unwrapped S^1 phase-shifter soundness & 1000-point hyperbola/diagonal soundness
    let (ac, as_) = (1.0, 0.0);
    let (c_min, _) = min_cs_sector_coeff(ac, as_, -std::f64::consts::PI - 0.5, -2.5);
    assert!((c_min - (-1.0)).abs() < 1e-12, "phase-shifter unwrapped arc must include -PI, got {c_min}");
    let (vlo, vhi, pcap, dv_m, tap) = (0.90, 1.10, 1.04_f64, 0.08, 1.02);
    for &(ai, aj, ccs) in &[(10.0, 8.0, -25.0), (5.0, 20.0, -18.0), (-4.0, 12.0, -10.0), (6.0, 6.0, 14.0)] {
        let (lb, _, _, _) = acopf_solver::p1_edge_cone::min_quad_box_constrained(ai, aj, ccs, ccs.abs(), vlo, vhi, vlo, vhi, pcap * pcap, dv_m, tap);
        for k in 0..1000usize {
            let vi = vlo + (vhi - vlo) * ((k % 40) as f64 / 39.0);
            let vj = vlo + (vhi - vlo) * ((k / 40) as f64 / 24.0);
            if vi * vj <= pcap && (vi / tap - vj).abs() <= dv_m {
                let q = ai * vi * vi + aj * vj * vj + ccs * vi * vj;
                assert!(lb <= q + 1e-11, "min_quad_box_constrained unsound: lb={lb} > q={q} at ({vi},{vj})");
            }
        }
    }
    // 10D.1 / 11F: Near-tangent lo = 0.9 > hi = 0.9 - 9.09e-13 (triggers hi < lo <= hi + 1e-11 without panic!)
    let (lb_nt, _, _, _) = acopf_solver::p1_edge_cone::min_quad_box_constrained(1.0, 1.0, -3.0, 3.0, 0.9, 1.1, 0.9, 1.1, (0.9 * 1.1 - 1e-12_f64).powi(2), f64::INFINITY, 1.0);
    assert!(lb_nt.is_finite());
    let (lb_hyp, _, _, _) = acopf_solver::p1_edge_cone::min_quad_box(1.0, 1.0, -3.0, 3.0, 0.9, 1.1, 0.9, 1.1, 1.0);
    assert!(lb_hyp <= -1.0 + 1e-12, "hyperbola soundness regression: lb={lb_hyp} > -1.0");

    // Weighted Hodge H^1 orthogonality
    let theta_true: Vec<f64> = (0..c14.buses.len()).map(|i| 0.02 * (i as f64)).collect();
    let mut delta_grad: Vec<f64> = c14.branches.iter().map(|b| theta_true[b.from_idx] - theta_true[b.to_idx]).collect();
    let weights = vec![1.0; c14.branches.len()];
    assert!(solve_weighted_hodge_h1(&c14, &delta_grad, &weights).h1_harmonic_norm < 1e-8);
    delta_grad[0] += 0.25;
    assert!(solve_weighted_hodge_h1(&c14, &delta_grad, &weights).h1_harmonic_norm > 0.05);
}

#[test]
fn p1_h1_tight_gap_on_pglib_radial_tree_and_negative_lmp_ablation() {
    let vcfg = VerificationConfig::default();
    let mut cfg = SolverConfig::default();
    cfg.enable_p1_certificate = true;

    // C4 + C5: Honest tight optimality gap (< 5.0%, strict C_dual_safe <= C_primal with 0 slack)
    ["pglib_opf_case14_ieee.m", "pglib_opf_case30_ieee.m", "pglib_opf_case118_ieee.m"].par_iter().for_each(|&name| {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let sol = solve_acopf(&net, &cfg).expect(name);
        assert!(verify_solution(&net, &sol, vcfg).feasible);
        let cert = sol.dual_certificate.as_ref().expect("P1 certificate populated");
        eprintln!("[cert] {name}: dual={:.2} primal={:.2} gap={:.3}% valid={} farkas={} neg={}",
            cert.c_dual_safe, cert.c_primal, cert.optimality_gap_pct, cert.valid_lower_bound, cert.farkas_ray_detected, cert.neg_lmp_edges);
        assert!(cert.valid_lower_bound && cert.c_dual_safe <= cert.c_primal, "{name}: {} > {}", cert.c_dual_safe, cert.c_primal);
        assert!(cert.optimality_gap_pct < 5.0, "{name}: gap {:.3}% >= 5%", cert.optimality_gap_pct);
        assert!(!cert.farkas_ray_detected, "{name} false Farkas ray");
    });

    // Radial 2-bus tree with non-zero phase shifter (shift_rad != 0): exact < 1e-4% gap & strict soundness!
    let (r, x) = (0.04, 0.10);
    let (g_ser, b_ser) = Branch::series_admittance(r, x);
    let mut map = HashMap::new(); map.insert(1, 0); map.insert(2, 1);
    let radial = GridNetwork {
        name: "radial_2bus_ps".into(), base_mva: 100.0, ref_bus_idx: 0, bus_id_to_idx: map,
        buses: vec![
            Bus { id: 1, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.95, vmax: 1.05, base_kv: 138.0 },
            Bus { id: 2, bus_type: BusType::Pq, pd: 0.6, qd: 0.2, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.95, vmax: 1.05, base_kv: 138.0 },
        ],
        generators: vec![Generator { bus_idx: 0, bus_id: 1, pg_init: 0.6, qg_init: 0.2, qmin: -2.0, qmax: 2.0, pmin: 0.0, pmax: 3.0, vg_set: 1.0, status: true, c2_pu: 5.0, c1_pu: 30.0, c0: 0.0 }],
        branches: vec![Branch { from_idx: 0, to_idx: 1, from_id: 1, to_id: 2, r, x, b: 0.02, g_ser, b_ser, tap: 1.03, shift_rad: 7.0_f64.to_radians(), rate_a: 3.0, angmin_rad: -0.52, angmax_rad: 0.52, status: true }],
    };
    let sol_r = solve_acopf(&radial, &cfg).unwrap();
    let cert_r = sol_r.dual_certificate.as_ref().unwrap();
    assert!(cert_r.valid_lower_bound && cert_r.c_dual_safe <= cert_r.c_primal);
    assert!(cert_r.optimality_gap_pct < 1e-4, "radial tree gap {:.6}% >= 1e-4%", cert_r.optimality_gap_pct);

    // Negative-LMP ablation: H1 sector cut closes >= 50% of the pure SOCP relaxation gap!
    let mut neg_net = radial.clone();
    neg_net.generators[0].c2_pu = 0.0; neg_net.generators[0].c1_pu = -40.0;
    let sol_neg = solve_acopf(&neg_net, &cfg).unwrap();
    let k = sol_neg.kkt.as_ref().unwrap();
    let lp: Vec<f64> = k.lambda_p.iter().map(|&v| -v).collect();
    let lq: Vec<f64> = k.lambda_q.iter().map(|&v| -v).collect();
    let moat = DualMoat::build(&neg_net, &lp);
    assert!(moat.neg_lmp_count > 0, "negative LMP edge must be detected");
    let ev_socp = evaluate_safe_dual_bound_opts(&neg_net, &lp, &lq, &moat, &SafeDualOpts { v_ref: Some(&sol_neg.vm), th_dual: None, nu_h1: None, mu_w: None, use_h1_sector: false, check_farkas: false });
    let ev_h1 = evaluate_safe_dual_bound_opts(&neg_net, &lp, &lq, &moat, &SafeDualOpts { v_ref: Some(&sol_neg.vm), th_dual: None, nu_h1: None, mu_w: None, use_h1_sector: true, check_farkas: false });
    let c_opt = sol_neg.metrics.objective_cost;
    let (gap_socp, gap_h1) = (c_opt - ev_socp.c_dual_safe, c_opt - ev_h1.c_dual_safe);
    assert!(ev_h1.c_dual_safe <= c_opt && ev_socp.c_dual_safe <= c_opt);
    assert!(gap_socp > 1e-3 && gap_h1 <= 0.5 * gap_socp,
        "H1 must close >= 50% of neg-LMP SOCP gap: socp={gap_socp:.4} h1={gap_h1:.4}");
    let cert_neg = certify_acopf_solution(&neg_net, &sol_neg);
    assert!(cert_neg.valid_lower_bound && cert_neg.neg_lmp_edges > 0);
}

#[test]
#[ignore = "Release P1+H1 certificate verification on case300 and case1354"]
fn release_p1_h1_certificate_tier2() {
    let mut cfg = SolverConfig::default();
    cfg.enable_p1_certificate = true; cfg.enable_fas_warmstart = false;
    [("pglib_opf_case300_ieee.m", 2.5), ("pglib_opf_case1354_pegase.m", 3.5)].par_iter().for_each(|&(name, max_gap)| {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let sol = solve_acopf(&net, &cfg).expect(name);
        assert!(verify_solution(&net, &sol, VerificationConfig::default()).feasible, "{name} GS-1 failed");
        let k = sol.kkt.as_ref().unwrap();
        let lp: Vec<f64> = k.lambda_p.iter().map(|&v| -v).collect();
        let lq: Vec<f64> = k.lambda_q.iter().map(|&v| -v).collect();
        let moat = DualMoat::build(&net, &lp);
        let th = acopf_solver::p1_dual_duals::estimate_thermal_duals(&net, &sol, &lp, &lq);
        let (_, _, div_m) = acopf_solver::p1_dual_duals::build_hodge_cycle_duals(&net, &sol, &lp, &lq, &th, &moat);
        let cert = sol.dual_certificate.as_ref().unwrap();
        eprintln!("[p1+h1] {name:28} C_dual_safe={:.2} <= C_primal={:.2} gap={:.3}% div_m={:.2e} h1={:.3e} valid={}",
            cert.c_dual_safe, cert.c_primal, cert.optimality_gap_pct, div_m, cert.h1_harmonic_norm, cert.valid_lower_bound);
        assert!(div_m < 1e-8 * cert.c_primal.abs(), "{name} div_margin={div_m:.3e} >= 1e-8 * c_primal");
        assert!(cert.valid_lower_bound && cert.c_dual_safe <= cert.c_primal);
        assert!(cert.optimality_gap_pct < max_gap, "{name} gap {:.3}% >= {max_gap}%", cert.optimality_gap_pct);
    });
}
