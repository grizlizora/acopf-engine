use crate::h1_neg_lmp::DualMoat;
use crate::p1_edge_cone::{edge_lagrangian_coeffs, min_cs_sector_coeff, min_quad_box_constrained};
use crate::p1_hodge_h1::build_spd_laplacian;
use crate::p1_safe_dual::{evaluate_safe_dual_bound_opts, SafeDualEval, SafeDualOpts};
use acopf_core::{GridNetwork, P1Calib};

#[inline]
fn block_shrink(x: f64, y: f64, thr: f64) -> (f64, f64) { let r = x.hypot(y); if r <= thr { (0.0, 0.0) } else { let s = (r - thr) / r; (s * x, s * y) } }

/// Stage 1: Exact 4-block `(lam_p, lam_q, th_dual, mu_w)` SPD-Laplacian + CFM Polyak Ascent (`nu_h1: None`).
/// Returns `(best_eval, best_mu_w)` so Stage 2 (`run_p1_nu_cycle_polish`) strictly improves monotonically.
#[allow(clippy::too_many_arguments)]
pub fn run_p1_polyak_cfm_ascent(
    net: &GridNetwork, c_primal: f64, moat: &DualMoat, _v_ref: Option<&[f64]>,
    lp: &mut [f64], lq: &mut [f64], th: &mut [(f64, f64, f64, f64)],
    cong_hint: &[(f64, f64, f64, f64)], ang_cong: &[bool], max_iters: usize, mut best: SafeDualEval, cal: &P1Calib,
) -> (SafeDualEval, Vec<(f64, f64)>) {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let mut mu_w = vec![(0.0f64, 0.0f64); ne];
    let (mut best_lp, mut best_lq, mut best_th, mut best_mw) = (lp.to_vec(), lq.to_vec(), th.to_vec(), mu_w.clone());
    let lp_sc = lp.iter().map(|v| v.abs()).fold(10.0f64, f64::max);
    let mut bus_diag = vec![0.03f64; nb];
    for g in &net.generators {
        if g.status { bus_diag[g.bus_idx] += if g.c2_pu > 1e-12 { (0.5 / g.c2_pu).min(10.0) } else { 0.3 }; }
    }
    let mw_sc: Vec<f64> = net.branches.iter().map(|br| if !br.status || br.from_idx == br.to_idx { 0.0 } else { (1.0 / br.impedance_norm().max(1e-3)).clamp(1.0, 250.0) }).collect();
    let edge_w: Vec<f64> = net.branches.iter().enumerate().map(|(e, br)| {
        if !br.status || br.from_idx == br.to_idx { return 0.0; }
        let y = (1.0 / br.impedance_norm().max(1e-4)).min(1e4) / lp_sc.max(1.0);
        let h = cong_hint.get(e).copied().unwrap_or((0.0, 0.0, 0.0, 0.0));
        let cong = ang_cong.get(e).copied().unwrap_or(false) || h.0.hypot(h.1) + h.2.hypot(h.3) > 1e-6 || th[e].0.hypot(th[e].1) + th[e].2.hypot(th[e].3) > 1e-6;
        if cong { (cal.cong_edge_scale * y).max(1e-5) } else { y.max(1e-3) }
    }).collect();
    let precond = build_spd_laplacian(net, &edge_w, &bus_diag);

    let (mut gp, mut gq, mut dp_prev, mut dq_prev) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]);
    let (mut nw, mut w_star) = (vec![0.0; nb], vec![1.0; nb]);
    let mut e_info = vec![(0.0f64, 0.0f64, 0.0f64, 1.0f64, 0.0f64); ne];
    let (mut gth, mut gmw) = (vec![(0.0f64, 0.0, 0.0, 0.0); ne], vec![(0.0f64, 0.0f64); ne]);
    let mut best_local = SafeDualEval { c_dual_safe: f64::NEG_INFINITY, raw_dual: f64::NEG_INFINITY, higham_margin: 0.0, farkas_ray_detected: false };
    let (mut alpha, mut stall, mut stall_tot, mut d_prev_p_norm2) = (cal.alpha_init, 0usize, 0usize, 0.0f64);

    for _it in 0..max_iters {
        let ev = evaluate_safe_dual_bound_opts(net, lp, lq, moat, &SafeDualOpts { v_ref: None, th_dual: Some(th), nu_h1: None, mu_w: Some(&mu_w), use_h1_sector: true, check_farkas: false });
        if !ev.c_dual_safe.is_finite() {
            alpha *= 0.5; stall = 0; dp_prev.fill(0.0); dq_prev.fill(0.0); d_prev_p_norm2 = 0.0;
            if best_local.c_dual_safe.is_finite() && alpha >= 1e-4 { lp.copy_from_slice(&best_lp); lq.copy_from_slice(&best_lq); th.copy_from_slice(&best_th); mu_w.copy_from_slice(&best_mw); continue; }
            break;
        }
        if ev.c_dual_safe > best.c_dual_safe { best = ev; }
        if ev.c_dual_safe > best_local.c_dual_safe {
            best_local = ev; stall = 0; stall_tot = 0; alpha = (alpha * cal.alpha_grow).min(cal.alpha_max);
            best_lp.copy_from_slice(lp); best_lq.copy_from_slice(lq); best_th.copy_from_slice(th); best_mw.copy_from_slice(&mu_w);
        } else {
            stall += 1; stall_tot += 1;
            if stall >= 8 {
                alpha *= cal.alpha_decay; stall = 0;
                if best_local.c_dual_safe.is_finite() {
                    lp.copy_from_slice(&best_lp); lq.copy_from_slice(&best_lq); th.copy_from_slice(&best_th); mu_w.copy_from_slice(&best_mw);
                    dp_prev.fill(0.0); dq_prev.fill(0.0); d_prev_p_norm2 = 0.0;
                }
            }
        }
        let gap = (c_primal - ev.c_dual_safe).max(0.0);
        if gap <= 1e-5 * c_primal.abs().max(1.0) || alpha < 1e-4 || stall_tot >= 48 { break; }

        for i in 0..nb { gp[i] = net.buses[i].pd; gq[i] = net.buses[i].qd; nw[i] = lp[i] * net.buses[i].gs - lq[i] * net.buses[i].bs; }
        for g in &net.generators {
            if !g.status { continue; }
            let lin_p = g.c1_pu - lp[g.bus_idx];
            let p_star = if g.c2_pu > 1e-15 { (-lin_p / (2.0 * g.c2_pu)).clamp(g.pmin, g.pmax) } else if lin_p >= 0.0 { g.pmin } else { g.pmax };
            gp[g.bus_idx] -= p_star; gq[g.bus_idx] -= if lq[g.bus_idx] >= 0.0 { g.qmax } else { g.qmin };
        }
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status { continue; }
            let (u, v, (gpf, gqf, gpt, gqt)) = (br.from_idx, br.to_idx, th[e]);
            let c = edge_lagrangian_coeffs(br, lp[u] - gpf, lq[u] - gqf, lp[v] - gpt, lq[v] - gqt);
            if u == v { let (sd, cd) = (-br.shift_rad).sin_cos(); nw[u] += c.a_i + c.a_j + c.a_c * cd + c.a_s * sd; continue; }
            let (ccs, d_opt) = min_cs_sector_coeff(c.a_c, c.a_s, moat.d_min[e] - br.shift_rad, moat.d_max[e] - br.shift_rad);
            let (du, dv) = mu_w[e]; nw[u] -= du; nw[v] -= dv;
            let (_, _, vi_q, vj_q) = min_quad_box_constrained(c.a_i + du, c.a_j + dv, ccs, c.r_cs, moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v], moat.tier_c_w_prod_ub[e], moat.tier_b_dv_max[e], br.tap);
            let (sd, cd) = d_opt.sin_cos();
            e_info[e] = (vi_q * vi_q, vj_q * vj_q, vi_q * vj_q, cd, sd);
        }
        for i in 0..nb {
            w_star[i] = if nw[i] >= 0.0 { moat.v_lo[i] * moat.v_lo[i] } else { moat.v_hi[i] * moat.v_hi[i] };
            gp[i] += net.buses[i].gs * w_star[i]; gq[i] -= net.buses[i].bs * w_star[i];
        }
        let (mut th_n2, mut mw_d) = (0.0f64, 0.0f64);
        for (e, br) in net.branches.iter().enumerate() {
            gth[e] = (0.0, 0.0, 0.0, 0.0); gmw[e] = (0.0, 0.0);
            if !br.status || br.from_idx == br.to_idx { continue; }
            let (u, v, (wu, wv, p_eff, cd, sd)) = (br.from_idx, br.to_idx, e_info[e]);
            let (g, b, b_sh, inv_t) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b, 1.0 / br.tap.abs().max(1e-12));
            let (pf, qf) = (g * wu * inv_t * inv_t - (p_eff * inv_t) * (g * cd + b * sd), -b_sh * wu * inv_t * inv_t - (p_eff * inv_t) * (g * sd - b * cd));
            let (pt, qt) = (g * wv - (p_eff * inv_t) * (g * cd - b * sd), -b_sh * wv + (p_eff * inv_t) * (g * sd + b * cd));
            gp[u] += pf; gq[u] += qf; gp[v] += pt; gq[v] += qt;
            let (gu, gv) = (wu - w_star[u], wv - w_star[v]); gmw[e] = (gu, gv); mw_d += mw_sc[e] * (gu * gu + gv * gv);
            if br.rate_a > 0.0 {
                gth[e] = (-pf, -qf, -pt, -qt);
                let (gpf, gqf, gpt, gqt) = th[e];
                let (nf, nt) = (gpf.hypot(gqf), gpt.hypot(gqt));
                let ef = if nf > 1e-12 { (-pf - br.rate_a * gpf / nf).hypot(-qf - br.rate_a * gqf / nf) } else { (pf.hypot(qf) - br.rate_a).max(0.0) };
                let et = if nt > 1e-12 { (-pt - br.rate_a * gpt / nt).hypot(-qt - br.rate_a * gqt / nt) } else { (pt.hypot(qt) - br.rate_a).max(0.0) };
                th_n2 += ef * ef + et * et;
            }
        }
        let (mut dp, mut dq) = (precond.as_ref().map_or_else(|| gp.clone(), |f| f.solve(&gp)), precond.as_ref().map_or_else(|| gq.clone(), |f| f.solve(&gq)));
        let g_dpre: f64 = (0..nb).map(|i| gp[i] * dp[i] + gq[i] * dq[i]).sum::<f64>().max(0.0);
        let g_d_prev: f64 = (0..nb).map(|i| gp[i] * dp_prev[i] + gq[i] * dq_prev[i]).sum();
        let beta = if g_d_prev < 0.0 && d_prev_p_norm2 > 1e-24 && g_dpre > 0.0 {
            (-g_d_prev / d_prev_p_norm2).clamp(0.0, cal.cfm_beta_cap).min(cal.cfm_beta_cap * g_dpre / (-g_d_prev))
        } else { 0.0 };
        for i in 0..nb { dp[i] += beta * dp_prev[i]; dq[i] += beta * dq_prev[i]; dp_prev[i] = dp[i]; dq_prev[i] = dq[i]; }
        d_prev_p_norm2 = (g_dpre + 2.0 * beta * g_d_prev + beta * beta * d_prev_p_norm2).max(0.0);
        let (gp_dp, gq_dq) = ((0..nb).map(|i| gp[i] * dp[i]).sum::<f64>().max(0.0), (0..nb).map(|i| gq[i] * dq[i]).sum::<f64>().max(0.0));
        let (wp, wq, wm, wt) = (if gp_dp > 1e-18 { cal.w_p } else { 0.0 }, if gq_dq > 1e-18 { cal.w_q } else { 0.0 }, if mw_d > 1e-18 { cal.w_mw } else { 0.0 }, if th_n2 > 1e-18 { cal.w_th } else { 0.0 });
        let w_sum = (wp + wq + wm + wt).max(1e-12);
        if wp > 0.0 { let eta = alpha * (wp / w_sum) * gap / gp_dp; for i in 0..nb { lp[i] += eta * dp[i]; } }
        if wq > 0.0 { let eta = alpha * (wq / w_sum) * gap / gq_dq; for i in 0..nb { lq[i] += eta * dq[i]; } }
        if wm > 0.0 { let eta = alpha * (wm / w_sum) * gap / mw_d; for e in 0..ne { mu_w[e].0 += eta * mw_sc[e] * gmw[e].0; mu_w[e].1 += eta * mw_sc[e] * gmw[e].1; } }
        if wt > 0.0 {
            let eta_t = (alpha * (wt / w_sum) * gap / th_n2).min(2e3);
            for (e, br) in net.branches.iter().enumerate() {
                if !br.status || br.rate_a <= 0.0 { continue; }
                let (f0, f1) = block_shrink(th[e].0 + eta_t * gth[e].0, th[e].1 + eta_t * gth[e].1, eta_t * br.rate_a);
                let (t0, t1) = block_shrink(th[e].2 + eta_t * gth[e].2, th[e].3 + eta_t * gth[e].3, eta_t * br.rate_a);
                th[e] = (f0, f1, t0, t1);
            }
        }
    }
    lp.copy_from_slice(&best_lp); lq.copy_from_slice(&best_lq); th.copy_from_slice(&best_th);
    (best, best_mw)
}
