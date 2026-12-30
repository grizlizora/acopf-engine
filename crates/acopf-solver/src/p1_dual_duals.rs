pub use crate::p1_ker_b::{build_hodge_cycle_duals, build_hodge_cycle_duals_cached, detect_farkas_ray, enforce_spanning_forest_ker_b, SpanningForestKerB};
use acopf_core::{branch_flows, AcOpfSolution, GridNetwork};
use std::collections::VecDeque;

/// Exact 1D Economic-Dispatch marginal price L* solving `sum_g p_g*(L) = sum_i pd_i` via bisection.
pub fn solve_uniform_ed_lmp(net: &GridNetwork) -> f64 {
    let pd_tot: f64 = net.buses.iter().map(|b| b.pd + b.gs).sum();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for g in &net.generators {
        if !g.status { continue; }
        let (mc_lo, mc_hi) = (g.c1_pu + 2.0 * g.c2_pu * g.pmin, g.c1_pu + 2.0 * g.c2_pu * g.pmax);
        lo = lo.min(mc_lo.min(mc_hi)); hi = hi.max(mc_lo.max(mc_hi));
    }
    if !lo.is_finite() || !hi.is_finite() { return 0.0; }
    let pad = (hi - lo).abs().max(10.0);
    lo -= pad; hi += pad;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let pg_sum: f64 = net.generators.iter().filter(|g| g.status).map(|g| {
            if g.c2_pu > 1e-15 { ((mid - g.c1_pu) / (2.0 * g.c2_pu)).clamp(g.pmin, g.pmax) }
            else if mid >= g.c1_pu { g.pmax } else { g.pmin }
        }).sum();
        if pg_sum < pd_tot { lo = mid; } else { hi = mid; }
    }
    0.5 * (lo + hi)
}

/// Builds a piecewise-constant zonal `(lam_p, th_dual)` seed across congested (`>= 98%` loading)
/// cutsets: each isolated export/import zone keeps its mean KKT LMP while exact `gpf/gpt` cancels
/// `lam_p[u] - lam_p[v]` on every cutset edge (`a_s == 0`, `q_e >= 0`), with main-zone ED centering.
pub fn build_zonal_cutset_seed(
    net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64],
) -> Option<(Vec<f64>, Vec<(f64, f64, f64, f64)>)> {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    if sol.vm.len() != nb || sol.va.len() != nb || nb < 4 { return None; }
    let (mut is_cong, mut adj, mut n_cong) = (vec![false; ne], vec![Vec::new(); nb], 0usize);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let fl = branch_flows(br, sol.vm[u], sol.vm[v], sol.va[u], sol.va[v]);
        let smax = fl.p_f.hypot(fl.q_f).max(fl.p_t.hypot(fl.q_t));
        if br.rate_a > 0.0 && smax >= 0.98 * br.rate_a { is_cong[e] = true; n_cong += 1; }
        else { adj[u].push(v); adj[v].push(u); }
    }
    if n_cong == 0 { return None; }
    let (mut comp, mut comps, mut q) = (vec![usize::MAX; nb], Vec::<Vec<usize>>::new(), VecDeque::new());
    for i in 0..nb {
        if comp[i] != usize::MAX { continue; }
        let cid = comps.len();
        comp[i] = cid; q.push_back(i);
        let mut nodes = Vec::new();
        while let Some(u) = q.pop_front() {
            nodes.push(u);
            for &v in &adj[u] { if comp[v] == usize::MAX { comp[v] = cid; q.push_back(v); } }
        }
        comps.push(nodes);
    }
    if comps.len() <= 1 { return None; }
    let main_c = (0..comps.len()).max_by_key(|&c| comps[c].len()).unwrap_or(0);
    let l_ed = solve_uniform_ed_lmp(net);
    let mut lp = vec![0.0f64; nb];
    for (cid, nodes) in comps.iter().enumerate() {
        let val = if cid == main_c { l_ed } else { nodes.iter().map(|&i| lam_p[i]).sum::<f64>() / (nodes.len().max(1) as f64) };
        for &i in nodes { lp[i] = val; }
    }
    let mut th = vec![(0.0, 0.0, 0.0, 0.0); ne];
    for (e, br) in net.branches.iter().enumerate() {
        if !is_cong[e] || !br.status || br.from_idx == br.to_idx { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        if (lp[u] - lp[v]).abs() <= 1e-12 { continue; }
        if lp[u] < lp[v] { th[e] = (lp[u] - lp[v], 0.0, 0.0, 0.0); }
        else { th[e] = (0.0, 0.0, lp[v] - lp[u], 0.0); }
    }
    Some((lp, th))
}

pub fn estimate_thermal_duals_socp(net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64]) -> Vec<(f64, f64, f64, f64)> {
    let ne = net.branches.len();
    let mut out = vec![(0.0, 0.0, 0.0, 0.0); ne];
    if sol.vm.len() != net.buses.len() || sol.va.len() != net.buses.len() { return out; }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.rate_a <= 0.0 || br.from_idx == br.to_idx { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let fl = branch_flows(br, sol.vm[u], sol.vm[v], sol.va[u], sol.va[v]);
        let (sf, st) = (fl.p_f.hypot(fl.q_f), fl.p_t.hypot(fl.q_t));
        if sf.max(st) < 0.98 * br.rate_a { continue; }
        let (dlp, dlq) = (lam_p[v] - lam_p[u], lam_q[v] - lam_q[u]);
        if sf >= st && sf > 1e-12 {
            let mu = ((dlp * fl.p_f + dlq * fl.q_f) / (sf * sf)).max(0.0);
            out[e] = (-mu * fl.p_f, -mu * fl.q_f, 0.0, 0.0);
        } else if st > 1e-12 {
            let mu = ((-dlp * fl.p_t - dlq * fl.q_t) / (st * st)).max(0.0);
            out[e] = (0.0, 0.0, -mu * fl.p_t, -mu * fl.q_t);
        }
    }
    out
}

pub fn estimate_thermal_duals(net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64]) -> Vec<(f64, f64, f64, f64)> {
    let ne = net.branches.len();
    let mut out = estimate_thermal_duals_socp(net, sol, lam_p, lam_q);
    if sol.vm.len() != net.buses.len() || sol.va.len() != net.buses.len() { return out; }
    if let Some(k) = sol.kkt.as_ref().filter(|k| k.lambda_th_f.len() == ne && k.lambda_th_t.len() == ne) {
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.rate_a <= 0.0 || br.from_idx == br.to_idx { continue; }
            let (mf, mt) = (2.0 * k.lambda_th_f[e].max(0.0), 2.0 * k.lambda_th_t[e].max(0.0));
            if mf > 1e-12 || mt > 1e-12 {
                let fl = branch_flows(br, sol.vm[br.from_idx], sol.vm[br.to_idx], sol.va[br.from_idx], sol.va[br.to_idx]);
                out[e] = (-mf * fl.p_f, -mf * fl.q_f, -mt * fl.p_t, -mt * fl.q_t);
            }
        }
    }
    out
}
