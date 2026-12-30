//! Chordal Clique-Tree Dual ALM (`WP-C`/`WP-3`/`GA4`, `0 unsafe`): Schur-init + LNC + Scaled L-BFGS + Cached Rump PSD.
use crate::h1_neg_lmp::DualMoat;
use crate::p1_chordal::ChordalTree;
use crate::p1_chordal_init::{init_alm_s_bar_and_th, init_chordal_separators, proj_ball};
use crate::p1_safe_dual::SafeDualEval;
use crate::p1_shor_alm_eval::{assemble_clique_matrices, eval_chordal_alm, AlmLayout, CliqueWs};
use crate::p1_shor_cuts::lnc_params;
use crate::p1_shor_eig::hermitian_neg_part_sq_in_place;
use crate::p1_shor_psd::{assemble_shor_hermitian, evaluate_rump_shor_psd_cached, CachedShorSymbolic};
use crate::p1_shor_scale::compute_shor_col_scales;
use acopf_core::{AcOpfSolution, GridNetwork, P1AlmCalib};

fn top_k_edges(cands: &mut Vec<(usize, f64, f64)>, cap: usize) -> Vec<usize> {
    if cands.len() > cap { cands.sort_by(|a, b| (b.1 > 1e-6).cmp(&(a.1 > 1e-6)).then_with(|| b.1.total_cmp(&a.1)).then_with(|| b.2.total_cmp(&a.2)).then_with(|| a.0.cmp(&b.0))); cands.truncate(cap); cands.sort_unstable_by_key(|x| x.0); }
    cands.iter().map(|x| x.0).collect()
}

fn build_layout(net: &GridNetwork, sol: &AcOpfSolution, tree: &ChordalTree, th_dual: &[(f64, f64, f64, f64)], ang_dual: &[(f64, f64)], moat: &DualMoat, cal: &P1AlmCalib) -> AlmLayout {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let (mut c_th, mut c_ang, mut c_cur, mut act_lnc, mut lnc_cached) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let (has_th, (d_lo, d_hi)) = (br.rate_a > 0.0 && moat.tier_b_smax_sq[e].is_finite(), (moat.d_min[e], moat.d_max[e]));
        let (has_ang, active_small) = (d_lo.is_finite() && d_hi.is_finite() && (d_hi - d_lo) < std::f64::consts::PI - 1e-6, ne <= 300);
        let (th_sig, ang_sig, flow_ratio) = (th_dual.get(e).map_or(0.0, |&(a, b, c, d)| a.hypot(b) + c.hypot(d)), ang_dual.get(e).map_or(0.0, |&(a, b)| a + b), sol.branch_flows.get(e).map_or(0.0, |f| f.loading_pct * 0.01));
        let ang_ratio = if sol.va.len() == nb && has_ang { (sol.va[br.from_idx] - sol.va[br.to_idx] - br.shift_rad).abs() / d_hi.abs().max(d_lo.abs()).max(1e-6) } else { 0.0 };
        if has_th && (th_sig > 1e-6 || flow_ratio > cal.flow_thr) { c_th.push((e, th_sig, flow_ratio)); }
        if has_th && (active_small || th_sig > 1e-6 || flow_ratio > 0.70) { c_cur.push((e, th_sig, flow_ratio)); }
        if has_ang && (active_small || ang_sig > 1e-6 || ang_ratio > cal.ang_thr) { c_ang.push((e, ang_sig, ang_ratio)); }
        let want_lnc = ne <= 300 || (ne <= 2500 && (ang_ratio > 0.35 || flow_ratio > 0.50 || moat.is_neg_lmp[e]));
        if want_lnc { if let Some(lp) = lnc_params(e, br, moat) { act_lnc.push(e); lnc_cached.push(lp); } }
    }
    let cap = if ne > 300 { 256 } else { usize::MAX };
    let (act_th, act_cur, act_ang) = (top_k_edges(&mut c_th, cap), top_k_edges(&mut c_cur, cap), top_k_edges(&mut c_ang, cap));
    let mk_pos = |v: &[usize]| { let mut p = vec![None; ne]; for (k, &e) in v.iter().enumerate() { p[e] = Some(k); } p };
    let (th_pos, ang_pos, cur_pos, lnc_pos) = (mk_pos(&act_th), mk_pos(&act_ang), mk_pos(&act_cur), mk_pos(&act_lnc));
    let (o_lq, o_gl, o_gh, o_th) = (nb, 2 * nb, 3 * nb, 4 * nb);
    let (o_a, o_c, o_l, o_s) = (o_th + 4 * act_th.len(), o_th + 4 * act_th.len() + 2 * act_ang.len(), o_th + 4 * act_th.len() + 2 * act_ang.len() + 2 * act_cur.len(), o_th + 4 * act_th.len() + 2 * act_ang.len() + 2 * act_cur.len() + 2 * act_lnc.len());
    let (mut sep_off, mut cur) = (vec![o_s; tree.cliques.len()], o_s);
    for c in 1..tree.cliques.len() { sep_off[c] = cur; let s = tree.seps[c].len(); cur += s * s; }
    AlmLayout { o_lq, o_gl, o_gh, o_th, o_a, o_c, o_l, o_s, dim: cur, act_th, act_ang, act_cur, act_lnc, lnc_cached, th_pos, ang_pos, cur_pos, lnc_pos, sep_off }
}

#[allow(clippy::too_many_arguments)]
pub fn run_p1_shor_dual_alm(net: &GridNetwork, sol: &AcOpfSolution, lam_p0: &[f64], lam_q0: &[f64], th_dual0: &[(f64, f64, f64, f64)], ang_dual0: &[(f64, f64)], moat: &DualMoat, cal: &P1AlmCalib) -> Option<SafeDualEval> {
    run_p1_shor_dual_alm_cached(net, sol, lam_p0, lam_q0, th_dual0, ang_dual0, moat, cal, &mut CachedShorSymbolic::build(net)?)
}
#[allow(clippy::too_many_arguments)]
pub fn run_p1_shor_dual_alm_cached(net: &GridNetwork, sol: &AcOpfSolution, lam_p0: &[f64], lam_q0: &[f64], th_dual0: &[(f64, f64, f64, f64)], ang_dual0: &[(f64, f64)], moat: &DualMoat, cal: &P1AlmCalib, shor_cache: &mut CachedShorSymbolic) -> Option<SafeDualEval> {
    let (nb, ne) = (net.buses.len(), net.branches.len()); if nb == 0 { return None; }
    let tree = ChordalTree::build(net); if tree.sum_k3 > 500_000 || tree.k_max > 32 { return None; }
    let lay = build_layout(net, sol, &tree, th_dual0, ang_dual0, moat, cal);
    let s_c = (sol.metrics.objective_cost.abs() / nb.max(1) as f64).max(1.0); let inv_s = 1.0 / s_c;
    let (mut y, mut xr, mut yi) = (vec![0.0f64; lay.dim], vec![1.0; nb], vec![0.0; nb]);
    for i in 0..nb { y[i] = lam_p0[i] * inv_s; y[lay.o_lq + i] = lam_q0[i] * inv_s; }
    let (nw0, eh0, _, _, _) = assemble_shor_hermitian(net, lam_p0, lam_q0, th_dual0, ang_dual0, &[], moat);
    if sol.vm.len() == nb && sol.va.len() == nb { for i in 0..nb { let (s, c) = sol.va[i].sin_cos(); xr[i] = sol.vm[i] * c; yi[i] = sol.vm[i] * s; } }
    let (mut hr, mut hi): (Vec<f64>, Vec<f64>) = ((0..nb).map(|i| nw0[i] * xr[i]).collect(), (0..nb).map(|i| nw0[i] * yi[i]).collect());
    for &(u, v, re, im) in &eh0 { hr[u] += re * xr[v] - im * yi[v]; hi[u] += im * xr[v] + re * yi[v]; hr[v] += re * xr[u] + im * yi[u]; hi[v] += -im * xr[u] + re * yi[u]; }
    for i in 0..nb { let g = inv_s * (hr[i] * xr[i] + hi[i] * yi[i]) / (xr[i] * xr[i] + yi[i] * yi[i]).max(1e-12); if g >= 0.0 { y[lay.o_gl + i] = g; } else { y[lay.o_gh + i] = -g; } }
    let mut s_bar = init_alm_s_bar_and_th(net, sol, &lay, th_dual0, inv_s, &mut y);
    for (k, &e) in lay.act_ang.iter().enumerate() { let (eh, el) = ang_dual0.get(e).copied().unwrap_or((0.0, 0.0)); y[lay.o_a + 2 * k] = eh.max(0.0) * inv_s; y[lay.o_a + 2 * k + 1] = el.max(0.0) * inv_s; }
    let (mut x_re, mut x_im): (Vec<Vec<f64>>, Vec<Vec<f64>>) = tree.cliques.iter().map(|clq| { let k = clq.len(); let (mut re, mut im) = (vec![0.0; k * k], vec![0.0; k * k]); for a in 0..k { let ba = clq[a]; for b in 0..k { let bb = clq[b]; re[a * k + b] = xr[ba] * xr[bb] + yi[ba] * yi[bb]; im[a * k + b] = yi[ba] * xr[bb] - xr[ba] * yi[bb]; } } (re, im) }).unzip();
    let (mut ws, mut grad, mut gt, mut u, mut ut, mut dir, mut q) = (CliqueWs::new(&tree), vec![0.0; lay.dim], vec![0.0; lay.dim], vec![0.0; lay.dim], vec![0.0; lay.dim], vec![0.0; lay.dim], vec![0.0; lay.dim]);
    init_chordal_separators(net, &tree, &lay, moat, &mut y, &mut ws); let _ = assemble_clique_matrices(net, &tree, &lay, moat, &y, &mut ws);
    let norm_x0: f64 = x_re.iter().zip(&x_im).flat_map(|(a, b)| a.iter().zip(b)).map(|(r, i)| r * r + i * i).sum::<f64>().sqrt();
    let neg_m0: f64 = (2.0 * (0..tree.cliques.len()).map(|c| hermitian_neg_part_sq_in_place(tree.cliques[c].len(), &ws.m_re[c], &ws.m_im[c], &mut ws.g_re[c], &mut ws.g_im[c], &mut ws.eig).0).sum::<f64>()).sqrt();
    let (rho0, (mut p_bar, mut q_bar)): (f64, (Vec<f64>, Vec<f64>)) = ((0.25 * norm_x0 / neg_m0.max(1.0) * cal.rho_init_scale).clamp(0.05, 5.0), net.generators.iter().enumerate().map(|(i, g)| (sol.pg.get(i).copied().unwrap_or(0.5 * (g.pmin + g.pmax)).clamp(g.pmin, g.pmax), sol.qg.get(i).copied().unwrap_or(0.0).clamp(g.qmin, g.qmax))).unzip());
    let (mut rho, rho_max, mut prev_r_feas, mut best_cert) = (rho0, (20.0 * rho0).max(15.0), f64::INFINITY, None::<SafeDualEval>);
    let d_scale = compute_shor_col_scales(net, &tree, &lay, moat); let inv_d: Vec<f64> = d_scale.iter().map(|&v| 1.0 / v).collect();
    for j in 0..lay.dim { u[j] = y[j] * d_scale[j]; }
    let (outer_lim, inner_lim): (usize, usize) = if tree.sum_k3 <= 30_000 { (24, 60) } else if tree.sum_k3 <= 120_000 { (16, 45) } else { (14, 35) };
    let ((mut lp_b, mut lq_b, mut gam_b, mut init_d), (mut th_b, mut ang_b, mut cur_b, mut lnc_b)) = ((vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]), (vec![(0.0, 0.0, 0.0, 0.0); ne], vec![(0.0, 0.0); ne], vec![(0.0, 0.0); ne], vec![(0.0, 0.0); ne]));
    for outer in 0..outer_lim {
        let (eps_g, mut s_hist, mut y_hist, mut r_hist): (f64, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) = ((cal.eps_g_init * cal.eps_g_decay.powi(outer as i32)).max(5e-3), Vec::new(), Vec::new(), Vec::new());
        for j in 0..lay.dim { y[j] = u[j] * inv_d[j]; }
        let mut f_val = eval_chordal_alm(net, &tree, &lay, moat, &y, &x_re, &x_im, &p_bar, &q_bar, &s_bar, rho, s_c, eps_g, &mut ws, &mut grad);
        for j in 0..lay.dim { grad[j] *= inv_d[j]; }
        for _ in 0..inner_lim {
            let free = |j: usize| !(lay.is_nonneg(j) && u[j] <= 1e-15 && grad[j] > 0.0);
            for j in 0..lay.dim { q[j] = if free(j) { grad[j] } else { 0.0 }; }
            let mut alphas = vec![0.0; s_hist.len()];
            for i in (0..s_hist.len()).rev() { alphas[i] = r_hist[i] * (0..lay.dim).filter(|&j| free(j)).map(|j| s_hist[i][j] * q[j]).sum::<f64>(); for j in 0..lay.dim { if free(j) { q[j] -= alphas[i] * y_hist[i][j]; } } }
            let h0 = if let Some(ls) = s_hist.last() { let ly = y_hist.last().unwrap(); let yy: f64 = ly.iter().map(|v| v * v).sum(); if yy > 1e-24 { (ls.iter().zip(ly).map(|(a, b)| a * b).sum::<f64>() / yy).clamp(1e-6, 1e4) } else { 1.0 } } else { 1.0 / q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0) };
            for j in 0..lay.dim { dir[j] = if free(j) { h0 * q[j] } else { 0.0 }; }
            for i in 0..s_hist.len() { let b = r_hist[i] * (0..lay.dim).filter(|&j| free(j)).map(|j| y_hist[i][j] * dir[j]).sum::<f64>(); for j in 0..lay.dim { if free(j) { dir[j] += s_hist[i][j] * (alphas[i] - b); } } }
            for j in 0..lay.dim { dir[j] = if !free(j) || (lay.is_nonneg(j) && u[j] <= 1e-15 && dir[j] > 0.0) { 0.0 } else { -dir[j] }; }
            let mut dg: f64 = grad.iter().zip(&dir).map(|(a, b)| a * b).sum();
            if dg >= 0.0 || !dg.is_finite() { for j in 0..lay.dim { dir[j] = if free(j) { -grad[j] } else { 0.0 }; } dg = grad.iter().zip(&dir).map(|(a, b)| a * b).sum(); }
            if dg.abs() <= 1e-9 * (nb as f64) { break; }
            let (mut step, mut accepted) = (1.0f64, false);
            for _ in 0..15 {
                for j in 0..lay.dim { let v = u[j] + step * dir[j]; ut[j] = if lay.is_nonneg(j) { v.max(0.0) } else { v }; y[j] = ut[j] * inv_d[j]; }
                let ft = eval_chordal_alm(net, &tree, &lay, moat, &y, &x_re, &x_im, &p_bar, &q_bar, &s_bar, rho, s_c, eps_g, &mut ws, &mut gt); for j in 0..lay.dim { gt[j] *= inv_d[j]; }
                if ft.is_finite() && ft <= f_val + 1e-4 * step * dg {
                    let sv: Vec<f64> = (0..lay.dim).map(|j| ut[j] - u[j]).collect();
                    let yv: Vec<f64> = (0..lay.dim).map(|j| if sv[j] == 0.0 && lay.is_nonneg(j) { 0.0 } else { gt[j] - grad[j] }).collect();
                    let sy: f64 = sv.iter().zip(&yv).map(|(a, b)| a * b).sum();
                    if sy > 1e-18 { if s_hist.len() == 12 { s_hist.remove(0); y_hist.remove(0); r_hist.remove(0); } s_hist.push(sv); y_hist.push(yv); r_hist.push(1.0 / sy); }
                    std::mem::swap(&mut u, &mut ut); f_val = ft; std::mem::swap(&mut grad, &mut gt); accepted = true; break;
                }
                step *= cal.lbfgs_bt;
            }
            if !accepted { break; }
        }
        for j in 0..lay.dim { y[j] = u[j] * inv_d[j]; } eval_chordal_alm(net, &tree, &lay, moat, &y, &x_re, &x_im, &p_bar, &q_bar, &s_bar, rho, s_c, eps_g, &mut ws, &mut grad);
        let (mut r_feas2, inv_r, do_eval) = (0.0f64, 1.0 / rho, outer + 1 == outer_lim || (outer >= 4 && outer % 2 == 1)); if do_eval { init_d.fill(0.0); }
        for (c, clq) in tree.cliques.iter().enumerate() {
            let k = clq.len();
            for idx in 0..k * k { ws.m_re[c][idx] += inv_r * x_re[c][idx]; ws.m_im[c][idx] += inv_r * x_im[c][idx]; x_re[c][idx] = -rho * ws.g_re[c][idx]; x_im[c][idx] = -rho * ws.g_im[c][idx]; }
            let (sq_m, lmin_m) = hermitian_neg_part_sq_in_place(k, &ws.m_re[c], &ws.m_im[c], &mut ws.g_re[c], &mut ws.g_im[c], &mut ws.eig);
            r_feas2 += 2.0 * sq_m;
            if do_eval && tree.cliques.len() > 1 { let neg_e = (-lmin_m).max(0.0) * s_c * 1.001; if neg_e > 0.0 { for &b in clq { init_d[b] += neg_e; } } }
        }
        for (gi, g) in net.generators.iter().enumerate() { if !g.status { continue; } p_bar[gi] = ((y[g.bus_idx] - g.c1_pu * inv_s + eps_g * p_bar[gi]) / (2.0 * g.c2_pu * inv_s + eps_g)).clamp(g.pmin, g.pmax); q_bar[gi] = (q_bar[gi] + y[lay.o_lq + g.bus_idx] / eps_g).clamp(g.qmin, g.qmax); }
        for (kt, &e) in lay.act_th.iter().enumerate() { let r = net.branches[e].rate_a; let ((pf, qf), (pt, qt)) = (proj_ball(s_bar[kt][0], s_bar[kt][1], y[lay.o_th + 4 * kt], y[lay.o_th + 4 * kt + 1], eps_g, r), proj_ball(s_bar[kt][2], s_bar[kt][3], y[lay.o_th + 4 * kt + 2], y[lay.o_th + 4 * kt + 3], eps_g, r)); s_bar[kt] = [pf, qf, pt, qt]; }
        let r_feas = r_feas2.sqrt();
        rho = if r_feas > 0.5 * prev_r_feas { (rho * cal.rho_grow_hi.min(1.5)).min(rho_max) } else { (rho * cal.rho_grow_lo.min(1.1)).min(rho_max) }; prev_r_feas = r_feas;
        if do_eval {
            for i in 0..nb { lp_b[i] = y[i] * s_c; lq_b[i] = y[lay.o_lq + i] * s_c; gam_b[i] = (y[lay.o_gl + i] - y[lay.o_gh + i]) * s_c; }
            th_b.fill((0.0, 0.0, 0.0, 0.0)); ang_b.fill((0.0, 0.0)); cur_b.fill((0.0, 0.0)); lnc_b.fill((0.0, 0.0));
            for (k, &e) in lay.act_th.iter().enumerate() { th_b[e] = (y[lay.o_th + 4 * k] * s_c, y[lay.o_th + 4 * k + 1] * s_c, y[lay.o_th + 4 * k + 2] * s_c, y[lay.o_th + 4 * k + 3] * s_c); }
            for (k, &e) in lay.act_ang.iter().enumerate() { ang_b[e] = (y[lay.o_a + 2 * k] * s_c, y[lay.o_a + 2 * k + 1] * s_c); }
            for (k, &e) in lay.act_cur.iter().enumerate() { cur_b[e] = (y[lay.o_c + 2 * k] * s_c, y[lay.o_c + 2 * k + 1] * s_c); } for (k, &e) in lay.act_lnc.iter().enumerate() { lnc_b[e] = (y[lay.o_l + 2 * k] * s_c, y[lay.o_l + 2 * k + 1] * s_c); }
            let mut take = |ev: SafeDualEval| { if ev.c_dual_safe.is_finite() && best_cert.as_ref().map_or(true, |b| ev.c_dual_safe > b.c_dual_safe) { best_cert = Some(ev); } };
            let ev0 = evaluate_rump_shor_psd_cached(net, &lp_b, &lq_b, &th_b, &ang_b, &cur_b, &lnc_b, &gam_b, None, moat, shor_cache);
            let try_init = ev0.is_none() || tree.cliques.len() > 1; if let Some(ev) = ev0 { take(ev); }
            if try_init { if let Some(ev) = evaluate_rump_shor_psd_cached(net, &lp_b, &lq_b, &th_b, &ang_b, &cur_b, &lnc_b, &gam_b, Some(&init_d), moat, shor_cache) { take(ev); } }
            if best_cert.is_some_and(|b| b.c_dual_safe.is_finite() && (sol.metrics.objective_cost - b.c_dual_safe) / sol.metrics.objective_cost.abs().max(1.0) < 5e-4) { break; }
        }
    }
    best_cert
}
