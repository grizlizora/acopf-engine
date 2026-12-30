use crate::leverage_spectral::SpectralLeverageReport;
use acopf_core::{GridNetwork, SolverConfig};
use acopf_linalg::PrecondSolve;
use rayon::prelude::*;

/// Evaluates Tier-2 N-1 post-outage worst thermal loading across `non_bridge_cands`:
/// GPU batch when `calibrate_compute_gate(GpuOp::N1Lodf, ...)` wins, else zero-alloc parallel CPU LODF (`#24`).
pub fn score_non_bridge_lodf(
    base: &GridNetwork, spec: &SpectralLeverageReport, base_pf: &[f64],
    non_bridge_cands: &[(usize, f64)], cfg: &SolverConfig, ranked: &mut Vec<(usize, bool, f64)>,
) {
    let Some(ref fac) = spec.laplacian_fac else {
        for &(e, pre_score) in non_bridge_cands { ranked.push((e, false, pre_score)); }
        return;
    };
    let (nb, ne) = (base.buses.len(), base.branches.len());
    #[cfg(feature = "wgpu-gpu")]
    let use_gpu = acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::N1Lodf, non_bridge_cands.len() * ne, cfg.gpu_mode);
    #[cfg(not(feature = "wgpu-gpu"))]
    let use_gpu = { let _ = cfg; false };
    if use_gpu && !non_bridge_cands.is_empty() {
        #[cfg(feature = "wgpu-gpu")]
        {
            let inv_rate: Vec<f64> = base.branches.iter().map(|bf| if bf.status && bf.rate_a > 0.0 { 1.0 / bf.rate_a } else { 0.0 }).collect();
            let from_idx: Vec<usize> = base.branches.iter().map(|bf| bf.from_idx).collect();
            let to_idx: Vec<usize> = base.branches.iter().map(|bf| bf.to_idx).collect();
            let solved: Vec<(usize, Vec<f64>, f64)> = non_bridge_cands.par_iter().map_init(
                || (vec![0.0; nb], vec![0.0; nb]),
                |(rhs, buf), &(e, _)| {
                    let mut phi = vec![0.0; nb];
                    let w_e = spec.edge_weights[e];
                    if e >= ne || w_e <= 0.0 { return (e, phi, 0.0); }
                    let br_e = &base.branches[e];
                    if !spec.comp_refs[br_e.from_idx] { rhs[br_e.from_idx] = 1.0; }
                    if !spec.comp_refs[br_e.to_idx] { rhs[br_e.to_idx] = -1.0; }
                    fac.solve_in_place(rhs, &mut phi, buf);
                    rhs[br_e.from_idx] = 0.0; rhs[br_e.to_idx] = 0.0;
                    let lev_e = w_e * (phi[br_e.from_idx] - phi[br_e.to_idx]);
                    let scale = if lev_e >= 1.0 - 1e-9 { 0.0 } else { base_pf[e] / (1.0 - lev_e).max(1e-9) };
                    (e, phi, scale)
                },
            ).collect();
            let (mut phi_flat, mut scales, mut out_edges) = (Vec::with_capacity(solved.len() * nb), Vec::with_capacity(solved.len()), Vec::with_capacity(solved.len()));
            for (e, phi, sc) in solved { phi_flat.extend_from_slice(&phi); scales.push(sc); out_edges.push(e); }
            let mut res = acopf_gpu::gpu_batch_n1_lodf_phi(base_pf, &spec.edge_weights, &inv_rate, &from_idx, &to_idx, nb, &phi_flat, &scales, &out_edges, cfg.gpu_mode);
            // Exact f64 CPU recomputation on top-K conservative GPU candidates (0 false negatives, `WP-G`).
            let mut order: Vec<usize> = (0..res.len()).collect();
            order.sort_by(|&a, &b| res[b].0.total_cmp(&res[a].0));
            for &k in order.iter().take(32) {
                let (phi, sc, oe) = (&phi_flat[k * nb..(k + 1) * nb], scales[k], out_edges[k]);
                let mut best = 0.0f64;
                for l in 0..ne {
                    if l == oe || inv_rate[l] <= 0.0 || spec.edge_weights[l] <= 0.0 { continue; }
                    best = best.max((base_pf[l] + spec.edge_weights[l] * (phi[from_idx[l]] - phi[to_idx[l]]) * sc).abs() * inv_rate[l]);
                }
                res[k].0 = best;
            }
            for (&e, &(ratio, _)) in out_edges.iter().zip(&res) { ranked.push((e, false, ratio)); }
            return;
        }
    }
    let scored: Vec<(usize, bool, f64)> = non_bridge_cands.par_iter().map_init(
        || (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]),
        |(rhs, phi, buf), &(e, _)| {
            let w_e = spec.edge_weights[e];
            if e >= ne || w_e <= 0.0 { return (e, false, 0.0); }
            let br_e = &base.branches[e];
            if !spec.comp_refs[br_e.from_idx] { rhs[br_e.from_idx] = 1.0; }
            if !spec.comp_refs[br_e.to_idx] { rhs[br_e.to_idx] = -1.0; }
            fac.solve_in_place(rhs, phi, buf);
            rhs[br_e.from_idx] = 0.0; rhs[br_e.to_idx] = 0.0;
            let lev_e = w_e * (phi[br_e.from_idx] - phi[br_e.to_idx]);
            if lev_e >= 1.0 - 1e-9 { return (e, false, 0.0); }
            let scale = base_pf[e] / (1.0 - lev_e).max(1e-9);
            let mut pred = 0.0f64;
            for (f, bf) in base.branches.iter().enumerate() {
                if f == e || !bf.status || bf.rate_a <= 0.0 { continue; }
                let w_f = spec.edge_weights[f];
                if w_f <= 0.0 { continue; }
                let post = base_pf[f] + w_f * (phi[bf.from_idx] - phi[bf.to_idx]) * scale;
                pred = pred.max(post.abs() / bf.rate_a);
            }
            (e, false, pred)
        },
    ).collect();
    ranked.extend(scored);
}
