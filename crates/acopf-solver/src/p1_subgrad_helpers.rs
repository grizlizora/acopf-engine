use crate::h1_neg_lmp::DualMoat;
use crate::p1_edge_cone::{edge_lagrangian_coeffs, eval_edge_h1_coupled};
use crate::p1_hodge_h1::HodgeProjector;
use crate::p1_ker_b::SpanningForestKerB;
use crate::p1_safe_dual::{evaluate_safe_dual_bound_opts, SafeDualEval, SafeDualOpts};
use acopf_core::GridNetwork;

/// Stage 2: Monotonic cycle-space `nu_h1` polish fixing Stage 1's `(lp, lq, th, mu_w)` (`#23`).
/// Uses its own pure cycle-space Polyak denominator `nu_d` (zero interference with `(lp, lq, th, mu_w)`)
/// and strictly preserves `c_dual_safe >= Stage 1`.
#[allow(clippy::too_many_arguments)]
pub fn run_p1_nu_cycle_polish(
    net: &GridNetwork, c_primal: f64, moat: &DualMoat,
    lp: &[f64], lq: &[f64], th: &[(f64, f64, f64, f64)], mu_w: &[(f64, f64)],
    nu_seed: Option<&[f64]>, max_iters: usize, mut best: SafeDualEval,
) -> SafeDualEval {
    let ne = net.branches.len();
    if ne == 0 || max_iters == 0 { return best; }
    let c0_z = vec![0.0f64; ne];
    let k_nu: Vec<f64> = net.branches.iter().map(|br| {
        if !br.status || br.from_idx == br.to_idx { 1.0 }
        else { (1.0 / br.impedance_norm().max(1e-3)).clamp(1.0, 500.0) }
    }).collect();
    let hodge_proj = HodgeProjector::build(net, Some(&k_nu));
    let forest = SpanningForestKerB::build(net, moat);
    let mut nu = vec![0.0f64; ne];
    let mut div_m = 0.0f64;
    if let Some(seed) = nu_seed.filter(|s| s.len() == ne && s.iter().any(|&x| x != 0.0)) {
        let mut cand = seed.to_vec();
        let d_cand = forest.enforce(net, &mut cand);
        let ev_s = evaluate_safe_dual_bound_opts(
            net, lp, lq, moat,
            &SafeDualOpts { v_ref: None, th_dual: Some(th), nu_h1: Some((&cand, &c0_z, d_cand)), mu_w: Some(mu_w), use_h1_sector: true, check_farkas: false },
        );
        if ev_s.c_dual_safe.is_finite() && ev_s.c_dual_safe > best.c_dual_safe {
            best = ev_s; nu = cand; div_m = d_cand;
        }
    }
    let (mut best_nu, mut best_div_m, mut best_local) = (nu.clone(), div_m, best);
    let mut gnu = vec![0.0f64; ne];
    let (mut alpha, mut stall, mut stall_tot) = (0.5f64, 0usize, 0usize);

    for _ in 0..max_iters {
        let ev = evaluate_safe_dual_bound_opts(
            net, lp, lq, moat,
            &SafeDualOpts { v_ref: None, th_dual: Some(th), nu_h1: Some((&nu, &c0_z, div_m)), mu_w: Some(mu_w), use_h1_sector: true, check_farkas: false },
        );
        if !ev.c_dual_safe.is_finite() {
            alpha *= 0.5; stall = 0; nu.copy_from_slice(&best_nu); div_m = best_div_m;
            if alpha < 1e-4 { break; } else { continue; }
        }
        if ev.c_dual_safe > best.c_dual_safe { best = ev; }
        if ev.c_dual_safe > best_local.c_dual_safe {
            best_local = ev; best_nu.copy_from_slice(&nu); best_div_m = div_m;
            stall = 0; stall_tot = 0; alpha = (alpha * 1.05).min(1.0);
        } else {
            stall += 1; stall_tot += 1;
            if stall >= 4 {
                alpha *= 0.5; stall = 0; nu.copy_from_slice(&best_nu); div_m = best_div_m;
                if alpha < 1e-4 || stall_tot >= 12 { break; } else { continue; }
            }
        }
        let gap = (c_primal - ev.c_dual_safe).max(0.0);
        if gap <= 1e-5 * c_primal.abs().max(1.0) || alpha < 1e-4 || stall_tot >= 12 { break; }

        gnu.fill(0.0);
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.from_idx == br.to_idx { continue; }
            let (u, v, (gpf, gqf, gpt, gqt)) = (br.from_idx, br.to_idx, th[e]);
            let c = edge_lagrangian_coeffs(br, lp[u] - gpf, lq[u] - gqf, lp[v] - gpt, lq[v] - gqt);
            let (du, dv) = mu_w[e];
            let w = eval_edge_h1_coupled(
                c.a_i + du, c.a_j + dv, c.a_c, c.a_s, c.r_cs, nu[e],
                moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v],
                moat.d_min[e] - br.shift_rad, moat.d_max[e] - br.shift_rad,
                moat.tier_c_w_prod_ub[e], moat.tier_b_dv_max[e], br.tap,
            );
            gnu[e] = w.delta + br.shift_rad;
        }
        let (_, d_nu) = hodge_proj.project_ker_b(net, &gnu, Some(&k_nu));
        let nu_d: f64 = (0..ne).map(|e| gnu[e] * d_nu[e] * k_nu[e]).sum::<f64>().max(0.0);
        if nu_d <= 1e-18 { break; }
        let eta = (alpha * gap / nu_d).min(5e2);
        for e in 0..ne { nu[e] += eta * k_nu[e] * d_nu[e]; }
        div_m = forest.enforce(net, &mut nu);
    }
    best
}
