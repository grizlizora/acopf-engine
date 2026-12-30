use crate::h1_neg_lmp::DualMoat;
use crate::p1_edge_cone::{edge_lagrangian_coeffs, min_edge_cone_box};
use crate::p1_hodge_h1::HodgeProjector;
use crate::p1_safe_dual::{higham_gamma, round_down_safe};
use acopf_core::{AcOpfSolution, GridNetwork};
use std::collections::VecDeque;

/// Reusable BFS spanning-forest structure for O(V + E) divergence elimination (`M4`, 1 CSR + BFS per cert).
pub struct SpanningForestKerB {
    nb: usize, parent: Vec<usize>, p_edge: Vec<usize>, order: Vec<usize>, theta_ub: Vec<f64>,
}

impl SpanningForestKerB {
    pub fn build(net: &GridNetwork, moat: &DualMoat) -> Self {
        let (nb, csr) = (net.buses.len(), net.build_csr());
        let (mut vis, mut parent, mut p_edge, mut order) = (vec![false; nb], vec![usize::MAX; nb], vec![usize::MAX; nb], Vec::with_capacity(nb));
        let mut theta_ub = vec![f64::INFINITY; nb];
        let mut q = VecDeque::new();
        let mut visit_root = |root: usize| {
            if root >= nb || vis[root] { return; }
            vis[root] = true; theta_ub[root] = 0.0; q.push_back(root);
            while let Some(u) = q.pop_front() {
                order.push(u);
                for pos in csr.row_ptr[u]..csr.row_ptr[u + 1] {
                    let (v, e) = (csr.col_idx[pos], csr.edge_idx[pos]);
                    let step = moat.d_min[e].abs().max(moat.d_max[e].abs());
                    if theta_ub[u] + step < theta_ub[v] { theta_ub[v] = theta_ub[u] + step; }
                    if !vis[v] { vis[v] = true; parent[v] = u; p_edge[v] = e; q.push_back(v); }
                }
            }
        };
        visit_root(net.ref_bus_idx);
        for i in 0..nb { if i != net.ref_bus_idx { visit_root(i); } }
        Self { nb, parent, p_edge, order, theta_ub }
    }

    pub fn enforce(&self, net: &GridNetwork, nu: &mut [f64]) -> f64 {
        let mut div = vec![0.0f64; self.nb];
        for (e, br) in net.branches.iter().enumerate() {
            if br.status && br.from_idx != br.to_idx { div[br.from_idx] += nu[e]; div[br.to_idx] -= nu[e]; }
        }
        for &c in self.order.iter().rev() {
            let p = self.parent[c];
            if p == usize::MAX { continue; }
            let (e, d) = (self.p_edge[c], div[c]);
            if net.branches[e].from_idx == c { nu[e] -= d; } else { nu[e] += d; }
            div[p] += d; div[c] = 0.0;
        }
        div.fill(0.0);
        let (mut abs_div, mut deg) = (vec![0.0f64; self.nb], vec![0usize; self.nb]);
        for (e, br) in net.branches.iter().enumerate() {
            if br.status && br.from_idx != br.to_idx {
                let (v, av) = (nu[e], nu[e].abs());
                div[br.from_idx] += v; div[br.to_idx] -= v;
                abs_div[br.from_idx] += av; abs_div[br.to_idx] += av;
                deg[br.from_idx] += 1; deg[br.to_idx] += 1;
            }
        }
        (0..self.nb).filter(|&i| self.parent[i] != usize::MAX).map(|i| {
            let ub = if self.theta_ub[i].is_finite() { self.theta_ub[i] } else { (self.nb as f64) * std::f64::consts::PI };
            (div[i].abs() + higham_gamma(deg[i]) * abs_div[i]).next_up() * ub
        }).sum()
    }
}

pub fn enforce_spanning_forest_ker_b(net: &GridNetwork, moat: &DualMoat, nu: &mut [f64]) -> f64 {
    SpanningForestKerB::build(net, moat).enforce(net, nu)
}

pub fn build_hodge_cycle_duals_cached(
    net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64],
    th_dual: &[(f64, f64, f64, f64)], proj: &HodgeProjector, forest: &SpanningForestKerB,
) -> (Vec<f64>, Vec<f64>, f64) {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    if sol.vm.len() != nb || sol.va.len() != nb { return (vec![0.0; ne], vec![0.0; ne], 0.0); }
    let (mut nu_raw, mut c0_ref) = (vec![0.0; ne], vec![0.0; ne]);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let (gpf, gqf, gpt, gqt) = th_dual.get(e).copied().unwrap_or((0.0, 0.0, 0.0, 0.0));
        let c = edge_lagrangian_coeffs(br, lam_p[u] - gpf, lam_q[u] - gqf, lam_p[v] - gpt, lam_q[v] - gqt);
        let (sd, cd) = (sol.va[u] - sol.va[v] - br.shift_rad).sin_cos();
        c0_ref[e] = c.a_c * cd + c.a_s * sd;
        nu_raw[e] = sol.vm[u] * sol.vm[v] * (c.a_c * sd - c.a_s * cd);
    }
    let (_, mut nu_h1) = proj.project_ker_b(net, &nu_raw, None);
    let margin = forest.enforce(net, &mut nu_h1);
    (nu_h1, c0_ref, margin)
}

pub fn build_hodge_cycle_duals(
    net: &GridNetwork, sol: &AcOpfSolution, lam_p: &[f64], lam_q: &[f64],
    th_dual: &[(f64, f64, f64, f64)], moat: &DualMoat,
) -> (Vec<f64>, Vec<f64>, f64) {
    let proj = HodgeProjector::build(net, None);
    let forest = SpanningForestKerB::build(net, moat);
    build_hodge_cycle_duals_cached(net, sol, lam_p, lam_q, th_dual, &proj, &forest)
}

pub fn detect_farkas_ray(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], moat: &DualMoat) -> bool {
    let (nb, mut rec, mut abs_s, mut scale) = (net.buses.len(), 0.0f64, 0.0f64, 0.0f64);
    for i in 0..nb { scale += lam_p[i].abs() + lam_q[i].abs(); }
    if scale < 1e-12 { return false; }
    for g in &net.generators {
        if !g.status { continue; }
        let (lp, lq) = (lam_p[g.bus_idx], lam_q[g.bus_idx]);
        rec += round_down_safe((-lp * g.pmin).min(-lp * g.pmax) + (-lq * g.qmin).min(-lq * g.qmax));
        abs_s += lp.abs() * g.pmin.abs().max(g.pmax.abs()) + lq.abs() * g.qmin.abs().max(g.qmax.abs());
    }
    let mut nw: Vec<f64> = (0..nb).map(|i| lam_p[i] * net.buses[i].gs - lam_q[i] * net.buses[i].bs).collect();
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let c = edge_lagrangian_coeffs(br, lam_p[u], lam_q[u], lam_p[v], lam_q[v]);
        if u == v {
            let (sd, cd) = (-br.shift_rad).sin_cos();
            nw[u] += c.a_i + c.a_j + c.a_c * cd + c.a_s * sd;
            abs_s += (c.a_i.abs() + c.a_j.abs() + c.r_cs) * moat.v_hi[u] * moat.v_hi[u];
            continue;
        }
        let eb = min_edge_cone_box(c.a_i, c.a_j, c.a_c, c.a_s, moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v], moat.d_min[e] - br.shift_rad, moat.d_max[e] - br.shift_rad, true, moat.tier_c_w_prod_ub[e]);
        rec += round_down_safe(eb.lower_bound); abs_s += eb.abs_bound;
    }
    for (i, b) in net.buses.iter().enumerate() {
        let (w_lo, w_hi) = (moat.v_lo[i] * moat.v_lo[i], moat.v_hi[i] * moat.v_hi[i]);
        rec += round_down_safe(lam_p[i] * b.pd + lam_q[i] * b.qd + (nw[i] * w_lo).min(nw[i] * w_hi));
        abs_s += (lam_p[i] * b.pd).abs() + (lam_q[i] * b.qd).abs() + nw[i].abs() * w_hi;
    }
    round_down_safe(rec - higham_gamma(nb + net.branches.len() + net.generators.len()) * abs_s) > 1e-4 * scale
}
