use crate::h1_neg_lmp::DualMoat;
use crate::p1_edge_cone::edge_lagrangian_coeffs;
use crate::p1_safe_dual::{higham_gamma, round_down_safe, SafeDualEval};
use crate::p1_shor_cuts::{add_current_secant_cut, add_lnc_cuts, apply_angle_cut};
pub use crate::p1_shor_scale::CachedShorSymbolic;
use acopf_core::{AcOpfSolution, GridNetwork};
use acopf_linalg::factorize_numeric_in_place;

const SCALE_Q40: f64 = 1_099_511_627_776.0;
const INV_SCALE_Q40: f64 = 1.0 / SCALE_Q40;
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_bound(net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], moat: &DualMoat) -> Option<SafeDualEval> { evaluate_rump_shor_psd_bound_with_cuts(net, sol, lam_p, lam_q, th_dual, moat, &[], 0.0) }
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_bound_with_cuts(net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], moat: &DualMoat, ang_dual: &[(f64, f64)], cur_blend: f64) -> Option<SafeDualEval> { evaluate_rump_shor_psd_bound_cached(net, sol, lam_p, lam_q, th_dual, moat, ang_dual, cur_blend, &mut CachedShorSymbolic::build(net)?) }
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_bound_cached(net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], moat: &DualMoat, ang_dual: &[(f64, f64)], cur_blend: f64, cache: &mut CachedShorSymbolic) -> Option<SafeDualEval> {
    let (nb, ne, blend) = (net.buses.len(), net.branches.len(), cur_blend.clamp(0.0, 1.0)); if nb == 0 || nb > 6000 { return None; }
    let (mut th_eff, mut mu_cur) = (vec![(0.0, 0.0, 0.0, 0.0); ne], vec![(0.0, 0.0); ne]);
    let kkt_ref = sol.kkt.as_ref().filter(|k| k.lambda_th_f.len() == ne && k.lambda_th_t.len() == ne && sol.vm.len() == nb);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx || br.rate_a <= 0.0 || !moat.tier_b_smax_sq[e].is_finite() { continue; }
        let (mut gpf, mut gqf, mut gpt, mut gqt) = th_dual.get(e).copied().unwrap_or((0.0, 0.0, 0.0, 0.0));
        if blend > 0.0 { if let Some(k) = kkt_ref { let (lf, lt) = (k.lambda_th_f[e].max(0.0), k.lambda_th_t[e].max(0.0)); if lf > 1e-12 || lt > 1e-12 { mu_cur[e] = (blend * lf * sol.vm[br.from_idx].powi(2), blend * lt * sol.vm[br.to_idx].powi(2)); let keep = 1.0 - blend; gpf *= keep; gqf *= keep; gpt *= keep; gqt *= keep; } } }
        th_eff[e] = (gpf, gqf, gpt, gqt);
    }
    let (node_w, edges_h, _, _, _) = assemble_shor_hermitian_full(net, lam_p, lam_q, &th_eff, ang_dual, &mu_cur, &[], moat);
    let (mut xr, mut yi) = (vec![1.0f64; nb], vec![0.0f64; nb]);
    if sol.vm.len() == nb && sol.va.len() == nb { for i in 0..nb { let (s, c) = sol.va[i].sin_cos(); xr[i] = sol.vm[i] * c; yi[i] = sol.vm[i] * s; } }
    let (mut hr, mut hi): (Vec<f64>, Vec<f64>) = ((0..nb).map(|i| node_w[i] * xr[i]).collect(), (0..nb).map(|i| node_w[i] * yi[i]).collect());
    for &(u, v, h_re, h_im) in &edges_h { hr[u] += h_re * xr[v] - h_im * yi[v]; hi[u] += h_im * xr[v] + h_re * yi[v]; hr[v] += h_re * xr[u] + h_im * yi[u]; hi[v] += -h_im * xr[u] + h_re * yi[u]; }
    let gamma: Vec<f64> = (0..nb).map(|i| (hr[i] * xr[i] + hi[i] * yi[i]) / (xr[i] * xr[i] + yi[i] * yi[i]).max(1e-12)).collect();
    evaluate_rump_shor_psd_cached(net, lam_p, lam_q, &th_eff, ang_dual, &mu_cur, &[], &gamma, None, moat, cache)
}
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn assemble_shor_hermitian(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], mu_cur: &[(f64, f64)], moat: &DualMoat) -> (Vec<f64>, Vec<(usize, usize, f64, f64)>, Vec<f64>, f64, f64) { assemble_shor_hermitian_full(net, lam_p, lam_q, th_dual, ang_dual, mu_cur, &[], moat) }
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn assemble_shor_hermitian_full(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], mu_cur: &[(f64, f64)], lnc_dual: &[(f64, f64)], moat: &DualMoat) -> (Vec<f64>, Vec<(usize, usize, f64, f64)>, Vec<f64>, f64, f64) {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let mut node_w: Vec<f64> = (0..nb).map(|i| lam_p[i] * net.buses[i].gs - lam_q[i] * net.buses[i].bs).collect();
    let (mut mat_err, mut edges_h, mut th_pen_sum, mut th_pen_abs) = (vec![0.0f64; 2 * nb], Vec::with_capacity(ne), 0.0, 0.0);
    for (i, b) in net.buses.iter().enumerate() { let sh = (lam_p[i] * b.gs).abs() + (lam_q[i] * b.bs).abs(); mat_err[i] = sh; mat_err[nb + i] = sh; }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let (gpf, gqf, gpt, gqt) = if u != v && br.rate_a > 0.0 && moat.tier_b_smax_sq[e].is_finite() { th_dual.get(e).copied().unwrap_or((0.0, 0.0, 0.0, 0.0)) } else { (0.0, 0.0, 0.0, 0.0) };
        let c = edge_lagrangian_coeffs(br, lam_p[u] - gpf, lam_q[u] - gqf, lam_p[v] - gpt, lam_q[v] - gqt);
        let (sp, cp) = br.shift_rad.sin_cos();
        let (mut ac_p, mut as_p) = (c.a_c * cp - c.a_s * sp, c.a_c * sp + c.a_s * cp);
        if u == v { node_w[u] += c.a_i + c.a_j + ac_p; let ae = c.a_i.abs() + c.a_j.abs() + c.r_cs; mat_err[u] += ae; mat_err[nb + u] += ae; continue; }
        node_w[u] += c.a_i; node_w[v] += c.a_j;
        let off = 0.5 * (ac_p.abs() + as_p.abs());
        mat_err[u] += c.a_i.abs() + off; mat_err[nb + u] += c.a_i.abs() + off; mat_err[v] += c.a_j.abs() + off; mat_err[nb + v] += c.a_j.abs() + off;
        if let Some(&(eh, el)) = ang_dual.get(e) { let ae = apply_angle_cut(e, br, eh, el, moat, &mut ac_p, &mut as_p); if ae > 0.0 { mat_err[u] += ae; mat_err[nb + u] += ae; mat_err[v] += ae; mat_err[nb + v] += ae; } }
        let (mf, mt) = mu_cur.get(e).copied().unwrap_or((0.0, 0.0)); if mf > 0.0 || mt > 0.0 { let cp_i = add_current_secant_cut(br, mf, mt, moat, &mut node_w, &mut mat_err, &mut ac_p, &mut as_p); th_pen_sum += cp_i; th_pen_abs += cp_i; }
        let (l1, l2) = lnc_dual.get(e).copied().unwrap_or((0.0, 0.0)); if l1 > 0.0 || l2 > 0.0 { let (dp, da) = add_lnc_cuts(e, br, l1, l2, moat, &mut node_w, &mut mat_err, &mut ac_p, &mut as_p); th_pen_sum += dp; th_pen_abs += da; }
        edges_h.push((u, v, 0.5 * ac_p, 0.5 * as_p));
        if br.rate_a > 0.0 && moat.tier_b_smax_sq[e].is_finite() { let p = br.rate_a * (gpf.hypot(gqf) + gpt.hypot(gqt)); th_pen_sum += p; th_pen_abs += p; }
    }
    (node_w, edges_h, mat_err, th_pen_sum, th_pen_abs)
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_explicit(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], mu_cur: &[(f64, f64)], gamma: &[f64], moat: &DualMoat) -> Option<SafeDualEval> { evaluate_rump_shor_psd_explicit_full(net, lam_p, lam_q, th_dual, ang_dual, mu_cur, &[], gamma, None, moat) }
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_explicit_full(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], mu_cur: &[(f64, f64)], lnc_dual: &[(f64, f64)], gamma: &[f64], init_delta: Option<&[f64]>, moat: &DualMoat) -> Option<SafeDualEval> { evaluate_rump_shor_psd_cached(net, lam_p, lam_q, th_dual, ang_dual, mu_cur, lnc_dual, gamma, init_delta, moat, &mut CachedShorSymbolic::build(net)?) }
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rump_shor_psd_cached(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], mu_cur: &[(f64, f64)], lnc_dual: &[(f64, f64)], gamma: &[f64], init_delta: Option<&[f64]>, moat: &DualMoat, cache: &mut CachedShorSymbolic) -> Option<SafeDualEval> {
    let (nb, ng, ne, n2) = (net.buses.len(), net.generators.len(), net.branches.len(), 2 * net.buses.len()); if nb == 0 || nb > 6000 || gamma.len() != nb || cache.nb != nb { return None; }
    let (node_w, edges_h, mat_err, th_pen_sum, th_pen_abs) = assemble_shor_hermitian_full(net, lam_p, lam_q, th_dual, ang_dual, mu_cur, lnc_dual, moat);
    let h_scale = node_w.iter().map(|v| v.abs()).fold(1.0f64, f64::max).max(edges_h.iter().map(|e| e.2.abs() + e.3.abs()).fold(0.0f64, f64::max));
    cache.csc.values.fill(0.0);
    for &(u, v, h_re, h_im) in &edges_h { cache.add_sym(u, v, h_re); cache.add_sym(nb + u, nb + v, h_re); cache.add_sym(nb + u, v, h_im); cache.add_sym(u, nb + v, -h_im); }
    let (csc, diag_slots, sym, ws) = (&mut cache.csc, &cache.diag_slots, &cache.sym, &mut cache.ws);
    let mut delta_bus: Vec<f64> = (0..nb).map(|i| init_delta.and_then(|d| d.get(i).copied()).unwrap_or(0.0).max(1e-9 * h_scale)).collect();
    let (mut ok, mut v_buf) = (false, vec![0.0f64; n2]);
    for _ in 0..16 {
        for i in 0..nb { let d = node_w[i] - gamma[i] + delta_bus[i]; csc.values[diag_slots[i]] = d; csc.values[diag_slots[nb + i]] = d; }
        sym.pattern.scatter_unscaled_into(&csc.values, &mut ws.ap_vals);
        let Ok(inh) = factorize_numeric_in_place(sym, ws, 1e-14) else { break; };
        if inh.pos == n2 && inh.neg == 0 && inh.zero == 0 && ws.d.iter().all(|&dk| dk.is_finite() && dk > 1e-14) { ok = true; break; }
        let mut negs: Vec<(usize, f64)> = ws.d.iter().enumerate().filter_map(|(k, &dk)| (!dk.is_finite() || dk <= 1e-14).then_some((k, if dk.is_finite() { dk } else { -h_scale }))).collect();
        negs.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (mut seen_b, mut solved) = ([usize::MAX; 8], 0usize);
        for &(k_star, dk) in &negs {
            let b_star = sym.perm[k_star] % nb;
            if solved < 8 && !seen_b[..solved].contains(&b_star) {
                seen_b[solved] = b_star; solved += 1; v_buf[..=k_star].fill(0.0); v_buf[k_star] = 1.0;
                for j in (0..k_star).rev() { let mut s = 0.0; for p in sym.l_p[j]..sym.l_p[j + 1] { let r = sym.l_i_u32[p] as usize; if r <= k_star { s -= ws.l_x[p] * v_buf[r]; } } v_buf[j] = s; }
                let v4: f64 = v_buf[..=k_star].iter().map(|v| { let v2 = v * v; v2 * v2 }).sum::<f64>().max(1e-30);
                let bump = ((-dk).max(1e-7 * h_scale) * 1.15 / v4).min(2.0 * h_scale);
                for k in 0..=k_star { delta_bus[sym.perm[k] % nb] += bump * v_buf[k] * v_buf[k]; }
            } else if !seen_b[..solved].contains(&b_star) { delta_bus[b_star] += ((-dk).max(1e-7 * h_scale) * 1.15).min(2.0 * h_scale); }
        }
    }
    if !ok {
        let (mut lo, mut hi, max_hi, mut bi) = (0.0f64, 2.0 * h_scale, 1e6 * h_scale, 0usize);
        while bi < 14 && hi <= max_hi {
            let mid = if !ok { hi } else { 0.5 * (lo + hi) };
            for i in 0..nb { let d = node_w[i] - gamma[i] + delta_bus[i] + mid; csc.values[diag_slots[i]] = d; csc.values[diag_slots[nb + i]] = d; }
            sym.pattern.scatter_unscaled_into(&csc.values, &mut ws.ap_vals);
            if factorize_numeric_in_place(sym, ws, 1e-14).is_ok_and(|inh| inh.pos == n2 && inh.neg == 0 && inh.zero == 0 && ws.d.iter().all(|&dk| dk.is_finite() && dk > 1e-14)) { ok = true; hi = mid; bi += 1; } else if !ok { lo = hi; hi *= 2.0; } else { lo = mid; bi += 1; }
        }
        if !ok { return None; }
        for i in 0..nb { delta_bus[i] += hi; let d = node_w[i] - gamma[i] + delta_bus[i]; csc.values[diag_slots[i]] = d; csc.values[diag_slots[nb + i]] = d; }
        sym.pattern.scatter_unscaled_into(&csc.values, &mut ws.ap_vals);
        if !factorize_numeric_in_place(sym, ws, 1e-14).is_ok_and(|inh| inh.pos == n2 && inh.neg == 0 && inh.zero == 0 && ws.d.iter().all(|&dk| dk.is_finite() && dk > 1e-14)) { return None; }
    }
    let (mut l_col_abs, mut row_rump) = (vec![1.0f64; n2], vec![0.0f64; n2]);
    for j in 0..n2 { let mut s = 1.0; for p in sym.l_p[j]..sym.l_p[j + 1] { s += ws.l_x[p].abs(); } l_col_abs[j] = s; }
    for j in 0..n2 { let (wj, oj) = (ws.d[j].abs() * l_col_abs[j], sym.perm[j]); row_rump[oj] += wj; for p in sym.l_p[j]..sym.l_p[j + 1] { row_rump[sym.perm[sym.l_i_u32[p] as usize]] += ws.l_x[p].abs() * wj; } }
    let (g_fac, g_asm, mut acc_q40, mut raw_abs_sum, mut n_terms, mut overflow) = (higham_gamma(n2.min(65_536) + 8), higham_gamma(16), 0i128, 0.0f64, 0usize, false);
    let mut push_lb = |val: f64, pre_abs: f64| {
        if !val.is_finite() || !pre_abs.is_finite() { overflow = true; return; }
        let safe = round_down_safe(val); let scaled = (safe * SCALE_Q40).floor();
        if !scaled.is_finite() || scaled.abs() > 1e35 { overflow = true; return; }
        if let Some(s) = acc_q40.checked_add(scaled as i128) { acc_q40 = s; raw_abs_sum += pre_abs.max(safe.abs()); n_terms += 1; } else { overflow = true; }
    };
    for g in &net.generators {
        if !g.status { continue; }
        let (lp, lq, lin_p, pm) = (lam_p[g.bus_idx], lam_q[g.bus_idx], g.c1_pu - lam_p[g.bus_idx], g.pmin.abs().max(g.pmax.abs()));
        let p_opt = if g.c2_pu > 1e-15 { (-lin_p / (2.0 * g.c2_pu)).clamp(g.pmin, g.pmax) } else if lin_p >= 0.0 { g.pmin } else { g.pmax };
        let gp = (g.c2_pu * p_opt * p_opt + lin_p * p_opt + g.c0).min(g.c2_pu * g.pmin * g.pmin + lin_p * g.pmin + g.c0).min(g.c2_pu * g.pmax * g.pmax + lin_p * g.pmax + g.c0);
        push_lb(gp + (-lq * g.qmin).min(-lq * g.qmax), g.c2_pu.abs() * pm * pm + (g.c1_pu.abs() + lp.abs()) * pm + g.c0.abs() + lq.abs() * g.qmin.abs().max(g.qmax.abs()));
    }
    if th_pen_abs > 0.0 { push_lb(-th_pen_sum, th_pen_abs); }
    for (i, b) in net.buses.iter().enumerate() {
        let (w_lo, w_hi, di) = (moat.v_lo[i].powi(2), moat.v_hi[i].powi(2), delta_bus[i]);
        let err_i = (g_fac * row_rump[i].max(row_rump[nb + i]) + g_asm * (mat_err[i] + node_w[i].abs() + gamma[i].abs() + di)).next_up();
        let g_safe = round_down_safe(gamma[i] - (di + err_i));
        push_lb(lam_p[i] * b.pd + lam_q[i] * b.qd + (g_safe * w_lo).min(g_safe * w_hi), (lam_p[i] * b.pd).abs() + (lam_q[i] * b.qd).abs() + (gamma[i].abs() + di + err_i) * w_hi);
    }
    if overflow { return None; }
    let (raw_dual, margin) = ((acc_q40 as f64) * INV_SCALE_Q40, (higham_gamma(n_terms.max(nb + ng + ne)) * raw_abs_sum + 1e-11 * raw_abs_sum.max(1.0)).next_up());
    Some(SafeDualEval { c_dual_safe: round_down_safe(raw_dual - margin), raw_dual, higham_margin: margin, farkas_ray_detected: false })
}
