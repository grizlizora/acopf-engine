use crate::p1_edge_cone::{edge_lagrangian_coeffs, min_cs_sector_coeff};
use crate::p1_tree_cover::TrwTreeCover;
use acopf_core::GridNetwork;

const N_GRID: usize = 5;

/// O(N) 2-pass Tree-DP voltage & angle recovery across a TRW spanning-tree cover (`#19`: removed unsound `trw_voltage_lb`).
#[derive(Debug, Clone)]
pub struct TreeDpResult {
    pub v_recovered: Vec<f64>,
    pub edge_delta_bar: Vec<f64>,
    pub edge_weights: Vec<f64>,
}

/// Runs O(N) 2-pass Tree-DP (Pass 1 bottom-up postorder + Pass 2 top-down voltage recovery)
/// across every spanning tree in `cover` to compute TRW voltage potentials & angle targets.
#[allow(clippy::too_many_arguments)]
pub fn run_trw_tree_dp(
    net: &GridNetwork, cover: &TrwTreeCover, lam_p: &[f64], lam_q: &[f64],
    v_lo: &[f64], v_hi: &[f64], d_min: &[f64], d_max: &[f64], is_neg_lmp: &[bool],
) -> TreeDpResult {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let (mut delta_sum, mut weight_sum) = (vec![0.0f64; ne], vec![0.0f64; ne]);
    let mut v_acc = vec![0.0f64; nb];
    if cover.n_trees == 0 || nb == 0 {
        return TreeDpResult { v_recovered: vec![1.0; nb], edge_delta_bar: delta_sum, edge_weights: weight_sum };
    }

    let mut v_pts = vec![[1.0f64; N_GRID]; nb];
    let mut node_shunt_c = vec![0.0f64; nb];
    for i in 0..nb {
        let (lo, hi) = (v_lo[i], v_hi[i].max(v_lo[i]));
        for k in 0..N_GRID { v_pts[i][k] = lo + (hi - lo) * (k as f64) / ((N_GRID - 1) as f64); }
        node_shunt_c[i] = lam_p[i] * net.buses[i].gs - lam_q[i] * net.buses[i].bs;
    }

    let (mut e_ai, mut e_aj, mut e_ccs) = (vec![0.0; ne], vec![0.0; ne], vec![0.0; ne]);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let c = edge_lagrangian_coeffs(br, lam_p[u], lam_q[u], lam_p[v], lam_q[v]);
        let (d_lo, d_hi) = (d_min[e] - br.shift_rad, d_max[e] - br.shift_rad);
        let (ccs, d_opt) = if is_neg_lmp[e] || (d_hi - d_lo < std::f64::consts::PI) {
            min_cs_sector_coeff(c.a_c, c.a_s, d_lo, d_hi)
        } else { (-c.r_cs, (-c.a_s).atan2(-c.a_c)) };
        e_ai[e] = c.a_i; e_aj[e] = c.a_j; e_ccs[e] = ccs;
        weight_sum[e] = c.r_cs.max(1e-6);
        delta_sum[e] = d_opt + br.shift_rad;
    }

    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nb];
    for tree in &cover.trees {
        for a in &mut adj { a.clear(); }
        for &e in tree {
            let br = &net.branches[e];
            adj[br.from_idx].push((br.to_idx, e));
            adj[br.to_idx].push((br.from_idx, e));
        }
        let (mut parent, mut parent_edge) = (vec![usize::MAX; nb], vec![usize::MAX; nb]);
        let (mut order, mut vis, mut stack) = (Vec::with_capacity(nb), vec![false; nb], Vec::with_capacity(nb));
        for root in 0..nb {
            if vis[root] { continue; }
            vis[root] = true; stack.push(root);
            while let Some(u) = stack.pop() {
                order.push(u);
                for &(v, e) in &adj[u] {
                    if !vis[v] { vis[v] = true; parent[v] = u; parent_edge[v] = e; stack.push(v); }
                }
            }
        }
        let mut dp = vec![[0.0f64; N_GRID]; nb];
        let mut choice = vec![[0usize; N_GRID]; nb];
        for i in 0..nb { for k in 0..N_GRID { dp[i][k] = node_shunt_c[i] * v_pts[i][k] * v_pts[i][k]; } }
        for &u in order.iter().rev() {
            let p = parent[u];
            if p == usize::MAX { continue; }
            let e = parent_edge[u];
            let inv_rho = 1.0 / cover.edge_prob[e].max(1e-6);
            let br = &net.branches[e];
            let (ap, au) = if br.from_idx == p { (e_ai[e], e_aj[e]) } else { (e_aj[e], e_ai[e]) };
            let ccs = e_ccs[e];
            for kp in 0..N_GRID {
                let vp = v_pts[p][kp];
                let (mut best, mut best_ku) = (f64::INFINITY, 0usize);
                for ku in 0..N_GRID {
                    let vu = v_pts[u][ku];
                    let val = dp[u][ku] + inv_rho * (ap * vp * vp + au * vu * vu + ccs * vp * vu);
                    if val < best { best = val; best_ku = ku; }
                }
                choice[u][kp] = best_ku;
                dp[p][kp] += best;
            }
        }
        let mut k_opt = vec![0usize; nb];
        for &u in &order {
            let p = parent[u];
            k_opt[u] = if p == usize::MAX {
                (0..N_GRID).min_by(|&a, &b| dp[u][a].total_cmp(&dp[u][b])).unwrap_or(0)
            } else { choice[u][k_opt[p]] };
            v_acc[u] += v_pts[u][k_opt[u]];
        }
    }
    let inv_t = 1.0 / (cover.n_trees as f64);
    TreeDpResult { v_recovered: v_acc.into_iter().map(|s| s * inv_t).collect(), edge_delta_bar: delta_sum, edge_weights: weight_sum }
}
