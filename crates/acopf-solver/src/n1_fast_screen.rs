use crate::island_solver::solve_islanded_acopf_warm;
use crate::leverage_spectral::compute_spectral_leverage;
use crate::n1_lodf_rank::score_non_bridge_lodf;
use crate::registry::{solve_acopf, solve_acopf_warm};
#[cfg(not(feature = "wgpu-gpu"))]
use acopf_core::branch_flows;
use acopf_core::{verify_solution, CsrGraph, GridNetwork, SolverConfig, VerificationConfig};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct ContingencyScreenItem {
    pub branch_idx: usize, pub from_id: u32, pub to_id: u32, pub is_bridge: bool,
    pub leverage_score: f64, pub predicted_max_loading: f64, pub n_islands_post: usize,
    pub feasible: bool, pub cost: f64, pub voll_cost: f64, pub max_pq_mismatch: f64, pub wall_time_ms: f64,
}

/// Single-pass `O(V + E)` iterative Tarjan bridge detection + DFS subtree weights + exact per-component
/// total weight (`#24` — replaces `O(E(V+E))` bridge BFS and fixes disconnected-grid `comp_wt`!).
fn tarjan_bridges_with_weights(csr: &CsrGraph, nb: usize, ne: usize, bus_wt: &[f64]) -> (Vec<bool>, Vec<f64>) {
    let (mut disc, mut low, mut sub_wt) = (vec![usize::MAX; nb], vec![0usize; nb], bus_wt.to_vec());
    let (mut bridges, mut br_sub_wt, mut br_comp) = (vec![false; ne], vec![0.0f64; ne], vec![0usize; ne]);
    let mut comp_wt: Vec<f64> = Vec::new();
    let mut stack: Vec<(usize, usize, usize)> = Vec::with_capacity(nb);
    let mut timer = 0usize;
    for root in 0..nb {
        if disc[root] != usize::MAX { continue; }
        let cid = comp_wt.len();
        disc[root] = timer; low[root] = timer; timer += 1;
        stack.push((root, usize::MAX, csr.row_ptr[root]));
        while let Some((u, in_e, pos)) = stack.last_mut() {
            let (u_val, in_e_val) = (*u, *in_e);
            if *pos < csr.row_ptr[u_val + 1] {
                let p = *pos; *pos += 1;
                let (v, e) = (csr.col_idx[p], csr.edge_idx[p]);
                if e == in_e_val { continue; }
                if disc[v] == usize::MAX {
                    disc[v] = timer; low[v] = timer; timer += 1;
                    stack.push((v, e, csr.row_ptr[v]));
                } else { low[u_val] = low[u_val].min(disc[v]); }
            } else {
                stack.pop();
                if let Some(&(par, _, _)) = stack.last() {
                    low[par] = low[par].min(low[u_val]);
                    sub_wt[par] += sub_wt[u_val];
                    if low[u_val] > disc[par] && in_e_val < ne {
                        bridges[in_e_val] = true; br_sub_wt[in_e_val] = sub_wt[u_val]; br_comp[in_e_val] = cid;
                    }
                }
            }
        }
        comp_wt.push(sub_wt[root]);
    }
    let iso_wt = (0..ne).map(|e| if bridges[e] {
        let w = br_sub_wt[e];
        w.min((comp_wt[br_comp[e]] - w).max(0.0))
    } else { 0.0 }).collect();
    (bridges, iso_wt)
}

/// 3-Tier `O(V + E)` N-1 Contingency Screening with single-pass Tarjan bridge weights,
/// parallel zero-alloc Tier-2 LODF, and parallel warm-started Tier-3 AC-OPF (`#24`).
pub fn screen_n1_three_tier(
    base: &GridNetwork, limit: usize, cfg: &SolverConfig, voll_per_pu: f64,
) -> Result<Vec<ContingencyScreenItem>, String> {
    let base_sol = solve_acopf(base, cfg)?;
    let spec = compute_spectral_leverage(base, 0.15, cfg.seed);

    #[cfg(feature = "wgpu-gpu")]
    let base_pf: Vec<f64> = acopf_gpu::gpu_batch_branch_flows(base, &base_sol.vm, &base_sol.va, cfg.gpu_mode).into_iter().map(|f| f.p_f).collect();
    #[cfg(not(feature = "wgpu-gpu"))]
    let base_pf: Vec<f64> = base.branches.iter().map(|br| if !br.status { 0.0 } else {
        branch_flows(br, base_sol.vm[br.from_idx], base_sol.vm[br.to_idx], base_sol.va[br.from_idx], base_sol.va[br.to_idx]).p_f
    }).collect();

    let (csr, nb, ne) = (base.build_csr(), base.buses.len(), base.branches.len());
    let mut bus_wt: Vec<f64> = base.buses.iter().map(|b| b.pd.abs()).collect();
    for g in &base.generators { if g.status { bus_wt[g.bus_idx] += g.pmax.abs(); } }
    let (bridges, iso_wt) = tarjan_bridges_with_weights(&csr, nb, ne, &bus_wt);

    let (mut ranked, mut non_bridge_cands): (Vec<(usize, bool, f64)>, Vec<(usize, f64)>) = (Vec::new(), Vec::new());
    let pf_scale = base_pf.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
    for (e, br) in base.branches.iter().enumerate() {
        if !br.status { continue; }
        if bridges[e] {
            ranked.push((e, true, if iso_wt[e] > 1e-6 { 1e9 + iso_wt[e] } else { 0.0 }));
        } else {
            let flow_ratio = if br.rate_a > 0.0 { base_pf[e].abs() / br.rate_a } else { base_pf[e].abs() / pf_scale };
            let pre_score = flow_ratio * (1.0 + spec.leverage_scores[e]) + 0.1 * spec.leverage_scores[e];
            non_bridge_cands.push((e, pre_score));
        }
    }
    let k_cand = non_bridge_cands.len().min((limit.saturating_mul(4)).max(64));
    if k_cand < non_bridge_cands.len() {
        non_bridge_cands.select_nth_unstable_by(k_cand, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        non_bridge_cands.truncate(k_cand);
    }

    score_non_bridge_lodf(base, &spec, &base_pf, &non_bridge_cands, cfg, &mut ranked);
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let top_k: Vec<(usize, bool, f64)> = ranked.into_iter().take(limit).collect();

    let vcfg = VerificationConfig::default();
    let mut sub_cfg = cfg.clone();
    sub_cfg.enable_p7_load_shed_escalation = false;

    let out: Vec<ContingencyScreenItem> = top_k.into_par_iter().map(|(e, is_br, pred_load)| {
        let (mut net, br, t0) = (base.clone(), &base.branches[e], std::time::Instant::now());
        net.branches[e].status = false;
        let lev = spec.leverage_scores[e];
        if is_br {
            let (n_isl, feas, cost, voll, mis) = match solve_islanded_acopf_warm(&net, Some(&base_sol), &sub_cfg, voll_per_pu) {
                Ok(isl) => (isl.islands.len(), isl.all_live_feasible, isl.total_cost, isl.total_voll_cost, isl.max_pq_mismatch),
                Err(_) => (2, false, 0.0, 0.0, f64::INFINITY),
            };
            ContingencyScreenItem { branch_idx: e, from_id: br.from_id, to_id: br.to_id, is_bridge: true, leverage_score: lev, predicted_max_loading: 1.0, n_islands_post: n_isl, feasible: feas, cost, voll_cost: voll, max_pq_mismatch: mis, wall_time_ms: t0.elapsed().as_secs_f64() * 1e3 }
        } else {
            let (feas, cost, mis) = match solve_acopf_warm(&net, &base_sol, &sub_cfg) {
                Ok(sol) => { let v = verify_solution(&net, &sol, vcfg); (v.feasible, v.total_cost, v.max_p_mismatch.max(v.max_q_mismatch)) }
                Err(_) => (false, 0.0, f64::INFINITY),
            };
            ContingencyScreenItem { branch_idx: e, from_id: br.from_id, to_id: br.to_id, is_bridge: false, leverage_score: lev, predicted_max_loading: pred_load, n_islands_post: 1, feasible: feas, cost, voll_cost: 0.0, max_pq_mismatch: mis, wall_time_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
    }).collect();
    Ok(out)
}
