use crate::h1_neg_lmp::DualMoat;
use crate::p1_dual_duals::{build_hodge_cycle_duals_cached, build_zonal_cutset_seed, estimate_thermal_duals, estimate_thermal_duals_socp, solve_uniform_ed_lmp, SpanningForestKerB};
use crate::p1_hodge_h1::{solve_weighted_hodge_h1, HodgeProjector};
use crate::p1_safe_dual::{evaluate_safe_dual_bound_opts, SafeDualOpts};
use crate::p1_shor_alm::run_p1_shor_dual_alm_cached;
use crate::p1_shor_cuts::extract_angle_hermitian_duals;
use crate::p1_shor_psd::{evaluate_rump_shor_psd_bound_cached, CachedShorSymbolic};
use crate::p1_subgrad_ascent::run_p1_polyak_cfm_ascent;
use crate::p1_subgrad_helpers::run_p1_nu_cycle_polish;
use crate::p1_tree_cover::build_trw_tree_cover;
use crate::p1_tree_dp::run_trw_tree_dp;
use acopf_core::{verify_solution, AcOpfSolution, DualCertificate, GridNetwork, P1AlmCalib, P1Calib, VerificationConfig};

/// Plugin P1+H1 Driver (`#21`):
/// 1. Converts KKT multipliers (`lam_p = -k.lambda_p = +LMP`, `lam_q = -k.lambda_q`).
/// 2. TRW spanning-tree cover + sound Tier-A/B/C `DualMoat` + 2-pass Tree-DP + zero-leak Hodge H^1.
/// 3. Multi-anchor initialization + 5-block coupled Hodge Polyak-CFM ascent + Rump-verified Shor PSD -> `C_dual_safe <= C_primal`.
pub fn certify_acopf_solution(net: &GridNetwork, sol: &AcOpfSolution) -> DualCertificate { certify_acopf_solution_with_profile(net, sol, &P1Calib::baseline_aa4b914(), &P1AlmCalib::default()) }
pub fn certify_acopf_solution_with_calib(net: &GridNetwork, sol: &AcOpfSolution, cal: &P1Calib) -> DualCertificate { certify_acopf_solution_with_profile(net, sol, cal, &P1AlmCalib::default()) }

pub fn certify_acopf_solution_with_profile(net: &GridNetwork, sol: &AcOpfSolution, cal: &P1Calib, alm_cal: &P1AlmCalib) -> DualCertificate {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let vrep = verify_solution(net, sol, VerificationConfig::default());
    let c_primal = if vrep.total_cost.is_finite() { vrep.total_cost } else { sol.metrics.objective_cost };

    let (lam_p, lam_q): (Vec<f64>, Vec<f64>) = match &sol.kkt {
        Some(k) if k.lambda_p.len() == nb && k.lambda_q.len() == nb => (k.lambda_p.iter().map(|&v| -v).collect(), k.lambda_q.iter().map(|&v| -v).collect()),
        _ => (vec![0.0; nb], vec![0.0; nb]),
    };

    let cover = build_trw_tree_cover(net, 6);
    let moat = DualMoat::build(net, &lam_p);
    let dp = run_trw_tree_dp(net, &cover, &lam_p, &lam_q, &moat.v_lo, &moat.v_hi, &moat.d_min, &moat.d_max, &moat.is_neg_lmp);
    let hodge = solve_weighted_hodge_h1(net, &dp.edge_delta_bar, &dp.edge_weights);

    let th_dual = estimate_thermal_duals(net, sol, &lam_p, &lam_q);
    let th_socp = estimate_thermal_duals_socp(net, sol, &lam_p, &lam_q);
    let (hodge_proj, forest) = (HodgeProjector::build(net, None), SpanningForestKerB::build(net, &moat));
    let (nu_h1, c0_ref, div_margin) = build_hodge_cycle_duals_cached(net, sol, &lam_p, &lam_q, &th_dual, &hodge_proj, &forest);
    let (nu_s, c0_s, div_s) = build_hodge_cycle_duals_cached(net, sol, &lam_p, &lam_q, &th_socp, &hodge_proj, &forest);
    let v_sol = (sol.vm.len() == nb).then_some(sol.vm.as_slice());
    let farkas = crate::p1_dual_duals::detect_farkas_ray(net, &lam_p, &lam_q, &moat);

    let (l_ed, zero_q, zero_th) = (solve_uniform_ed_lmp(net), vec![0.0; nb], vec![(0.0, 0.0, 0.0, 0.0); ne]);
    let ed_p = vec![l_ed; nb];

    let mut best = evaluate_safe_dual_bound_opts(
        net, &lam_p, &lam_q, &moat,
        &SafeDualOpts { v_ref: v_sol, th_dual: Some(&th_dual), nu_h1: Some((&nu_h1, &c0_ref, div_margin)), mu_w: None, use_h1_sector: true, check_farkas: false },
    );
    let (mut seed_lp, mut seed_lq, mut seed_th, mut seed_nu) = (lam_p.clone(), lam_q.clone(), th_dual.clone(), nu_h1.clone());
    let (mut best_no_nu, mut best_with_nu) = (f64::NEG_INFINITY, if best.c_dual_safe.is_finite() { best.c_dual_safe } else { f64::NEG_INFINITY });

    let mut try_seed = |cp: &[f64], cq: &[f64], cth: &[(f64, f64, f64, f64)], cnu: Option<(&[f64], &[f64], f64)>, vr: Option<&[f64]>| {
        let ev = evaluate_safe_dual_bound_opts(net, cp, cq, &moat, &SafeDualOpts { v_ref: vr, th_dual: Some(cth), nu_h1: cnu, mu_w: None, use_h1_sector: true, check_farkas: false });
        if !ev.c_dual_safe.is_finite() { return; }
        if ev.c_dual_safe > best.c_dual_safe { best = ev; }
        if let Some((nu_v, _, _)) = cnu {
            if ev.c_dual_safe > best_with_nu { best_with_nu = ev.c_dual_safe; seed_nu.copy_from_slice(nu_v); }
        } else if ev.c_dual_safe > best_no_nu {
            best_no_nu = ev.c_dual_safe;
            seed_lp.copy_from_slice(cp); seed_lq.copy_from_slice(cq); seed_th.copy_from_slice(cth);
        }
    };
    try_seed(&lam_p, &lam_q, &th_socp, Some((&nu_s, &c0_s, div_s)), v_sol);
    try_seed(&lam_p, &lam_q, &th_socp, None, None);
    try_seed(&lam_p, &zero_q, &th_socp, None, None);
    try_seed(&lam_p, &lam_q, &th_dual, Some((&nu_h1, &c0_ref, div_margin)), Some(&dp.v_recovered));
    try_seed(&lam_p, &lam_q, &th_dual, None, v_sol);
    try_seed(&lam_p, &lam_q, &zero_th, None, v_sol);
    try_seed(&ed_p, &zero_q, &zero_th, None, None);
    try_seed(&ed_p, &zero_q, &zero_th, None, v_sol);
    if let Some((zlp, zth)) = build_zonal_cutset_seed(net, sol, &lam_p) { try_seed(&zlp, &zero_q, &zth, None, None); }
    drop(try_seed);
    let seed_th_zero = seed_th.iter().all(|&(a, b, c, d)| a == 0.0 && b == 0.0 && c == 0.0 && d == 0.0);
    let has_th_cong = th_dual.iter().any(|&(a, b, c, d)| a.hypot(b) + c.hypot(d) > 1e-6);
    if seed_th_zero && has_th_cong {
        let blend_lp: Vec<f64> = (0..nb).map(|i| 0.5 * lam_p[i] + 0.5 * ed_p[i]).collect();
        let blend_lq: Vec<f64> = (0..nb).map(|i| 0.5 * lam_q[i]).collect();
        let blend_th: Vec<(f64, f64, f64, f64)> = th_dual.iter().map(|&(a, b, c, d)| (0.5 * a, 0.5 * b, 0.5 * c, 0.5 * d)).collect();
        let ev = evaluate_safe_dual_bound_opts(net, &blend_lp, &blend_lq, &moat, &SafeDualOpts { v_ref: v_sol, th_dual: Some(&blend_th), nu_h1: None, mu_w: None, use_h1_sector: true, check_farkas: false });
        if ev.c_dual_safe.is_finite() {
            if ev.c_dual_safe > best.c_dual_safe { best = ev; }
            if ev.c_dual_safe > best_no_nu { best_no_nu = ev.c_dual_safe; seed_lp = blend_lp; seed_lq = blend_lq; seed_th = blend_th; }
        }
        let _ = best_no_nu;
    }

    let ang_dual = extract_angle_hermitian_duals(net, sol);
    let ang_cong: Vec<bool> = if has_th_cong { Vec::new() } else { ang_dual.iter().map(|&(eh, el)| eh + el > 1e-6).collect() };

    if (c_primal - best.c_dual_safe) > 1e-4 * c_primal.abs().max(1.0) {
        let (st1_best, best_mw) = run_p1_polyak_cfm_ascent(net, c_primal, &moat, v_sol, &mut seed_lp, &mut seed_lq, &mut seed_th, &th_dual, &ang_cong, 350, best, cal);
        best = st1_best;
        if (c_primal - best.c_dual_safe) > 1e-4 * c_primal.abs().max(1.0) {
            best = run_p1_nu_cycle_polish(net, c_primal, &moat, &seed_lp, &seed_lq, &seed_th, &best_mw, Some(&seed_nu), 40, best);
        }
    }
    // Rump-verified Shor Hermitian PSD lower bound + Warm-Started Dual ALM (`#21`/`B6`/`M4`/`GA4`)
    if (c_primal - best.c_dual_safe) > 1e-4 * c_primal.abs().max(1.0) {
        if let Some(mut shor_cache) = CachedShorSymbolic::build(net) {
            for (lp_c, lq_c, th_c) in [(&lam_p, &lam_q, &th_dual), (&lam_p, &lam_q, &th_socp), (&seed_lp, &seed_lq, &seed_th)] {
                for &cur_blend in &[0.0, 0.5] {
                    if let Some(shor) = evaluate_rump_shor_psd_bound_cached(net, sol, lp_c, lq_c, th_c, &moat, &ang_dual, cur_blend, &mut shor_cache) {
                        if shor.c_dual_safe.is_finite() && shor.c_dual_safe > best.c_dual_safe { best = shor; }
                    }
                }
            }
            if (c_primal - best.c_dual_safe) > 5e-4 * c_primal.abs().max(1.0) {
                let alm = run_p1_shor_dual_alm_cached(net, sol, &lam_p, &lam_q, &th_dual, &ang_dual, &moat, alm_cal, &mut shor_cache);
                if let Some(a) = alm { if a.c_dual_safe.is_finite() && a.c_dual_safe > best.c_dual_safe { best = a; } }
                let th_diff: f64 = th_dual.iter().zip(&th_socp).map(|(a, b)| (a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs() + (a.3 - b.3).abs()).sum();
                if (c_primal - best.c_dual_safe) > 2e-2 * c_primal.abs().max(1.0) && (alm.is_none() || th_diff > 1e-3) {
                    if let Some(alm2) = run_p1_shor_dual_alm_cached(net, sol, &lam_p, &lam_q, &th_socp, &ang_dual, &moat, alm_cal, &mut shor_cache) {
                        if alm2.c_dual_safe.is_finite() && alm2.c_dual_safe > best.c_dual_safe { best = alm2; }
                    }
                }
            }
        }
    }

    let c_dual_safe = best.c_dual_safe;
    let valid_lower_bound = vrep.feasible && c_dual_safe.is_finite() && c_dual_safe <= c_primal;
    let optimality_gap_pct = if c_primal.abs() > 1e-12 && c_dual_safe.is_finite() {
        (100.0 * (c_primal - c_dual_safe) / c_primal.abs()).max(0.0)
    } else { 0.0 };

    DualCertificate {
        c_dual_safe, c_primal, optimality_gap_pct,
        h1_harmonic_norm: hodge.h1_harmonic_norm, neg_lmp_edges: moat.neg_lmp_count,
        n_trees: cover.n_trees, farkas_ray_detected: farkas, valid_lower_bound,
    }
}
