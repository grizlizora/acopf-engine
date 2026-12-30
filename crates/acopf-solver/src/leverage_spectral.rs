use acopf_core::GridNetwork;
use acopf_linalg::{PrecondSolve, SqdFactor, TripletBuilder};
use rayon::prelude::*;

/// Spectral 2-connectivity leverage score & fast LODF report (reuses single factored Laplacian!).
pub struct SpectralLeverageReport {
    pub edge_weights: Vec<f64>, pub leverage_scores: Vec<f64>, pub smooth_cutoff: Vec<f64>,
    pub jl_dim: usize, pub used_exact: bool, pub embedding: Vec<Vec<f64>>,
    pub laplacian_fac: Option<SqdFactor>, pub comp_refs: Vec<bool>,
}

/// C^2 quintic smoothstep `phi_beta(z) = 1 - 10 u^3 + 15 u^4 - 6 u^5` on `u = clamp(z / beta, 0, 1)`.
#[inline]
pub fn quintic_smooth_cutoff(z: f64, beta: f64) -> f64 {
    let u = (z / beta.max(1e-12)).clamp(0.0, 1.0);
    1.0 - u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
}

fn component_ref_mask(net: &GridNetwork) -> Vec<bool> {
    let nb = net.buses.len();
    let mut is_ref = vec![false; nb];
    if nb == 0 { return is_ref; }
    let (csr, mut vis, mut stack) = (net.build_csr(), vec![false; nb], Vec::with_capacity(nb));
    for first in std::iter::once(net.ref_bus_idx.min(nb - 1)).chain(0..nb) {
        if vis[first] { continue; }
        is_ref[first] = true; vis[first] = true; stack.push(first);
        while let Some(u) = stack.pop() {
            for &v in &csr.col_idx[csr.row_ptr[u]..csr.row_ptr[u + 1]] {
                if !vis[v] { vis[v] = true; stack.push(v); }
            }
        }
    }
    is_ref
}

/// Computes median-normalized branch weights `w_e`, deterministic parallel leverage scores `l_e in [0, 1]`,
/// and C^2 quintic cutoffs using 1 per-component grounded Laplacian (`#24`).
pub fn compute_spectral_leverage(net: &GridNetwork, beta: f64, seed: u64) -> SpectralLeverageReport {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let mut raw_w: Vec<f64> = net.branches.iter().filter(|b| b.status && b.from_idx != b.to_idx)
        .map(|b| b.b_ser.abs().max(1.0 / b.impedance_norm().max(1e-6))).collect();
    raw_w.sort_unstable_by(f64::total_cmp);
    let med = raw_w.get(raw_w.len() / 2).copied().unwrap_or(1.0).max(1e-9);
    let edge_weights: Vec<f64> = net.branches.iter().map(|br| {
        if br.status && br.from_idx != br.to_idx {
            (br.b_ser.abs().max(1.0 / br.impedance_norm().max(1e-6)) / med).clamp(1e-4, 1e4)
        } else { 0.0 }
    }).collect();
    let comp_refs = component_ref_mask(net);
    let empty_rep = |exact: bool, ew: Vec<f64>, cr: Vec<bool>| SpectralLeverageReport {
        edge_weights: ew, leverage_scores: vec![0.0; ne], smooth_cutoff: vec![1.0; ne],
        jl_dim: 0, used_exact: exact, embedding: Vec::new(), laplacian_fac: None, comp_refs: cr,
    };
    if nb <= 1 { return empty_rep(true, edge_weights, comp_refs); }
    let diag_reg = 1e-11 * edge_weights.iter().copied().fold(0.0f64, f64::max).max(1.0);
    let (mut tb, mut diag) = (TripletBuilder::new(nb), vec![diag_reg; nb]);
    for (e, br) in net.branches.iter().enumerate() {
        let w = edge_weights[e];
        if w <= 0.0 { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        if !comp_refs[u] { diag[u] += w; }
        if !comp_refs[v] { diag[v] += w; }
        if !comp_refs[u] && !comp_refs[v] { tb.add(u, v, -w); }
    }
    for i in 0..nb { if comp_refs[i] { diag[i] = 1.0; } tb.add(i, i, diag[i]); }
    let Ok(fac) = SqdFactor::factorize(&tb.build(), 1e-14) else { return empty_rep(false, edge_weights, comp_refs); };

    let (mut emb, used_exact, mut jl_dim) = (Vec::new(), ne <= 600, 0usize);
    let lev: Vec<f64> = if used_exact {
        (0..ne).into_par_iter().map_init(|| (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]), |(rhs, sol, buf), e| {
            let w = edge_weights[e];
            if w <= 0.0 { return 0.0; }
            let (u, v) = (net.branches[e].from_idx, net.branches[e].to_idx);
            if !comp_refs[u] { rhs[u] = 1.0; }
            if !comp_refs[v] { rhs[v] = -1.0; }
            fac.solve_in_place(rhs, sol, buf);
            rhs[u] = 0.0; rhs[v] = 0.0;
            (w * (sol[u] - sol[v]).max(0.0)).clamp(0.0, 1.0)
        }).collect()
    } else {
        jl_dim = ((16.0 * ((nb + 2) as f64).ln()).ceil() as usize).max(16);
        let inv_sqrt_k = 1.0 / (jl_dim as f64).sqrt();
        let w_sqrt: Vec<f64> = edge_weights.iter().map(|&w| w.sqrt() * inv_sqrt_k).collect();
        emb = (0..jl_dim).into_par_iter().map_init(|| (vec![0.0; nb], vec![0.0; nb]), |(rhs, buf), r| {
            rhs.fill(0.0);
            let mut rng = seed.wrapping_add(((r as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            for (e, br) in net.branches.iter().enumerate() {
                let ws = w_sqrt[e];
                if ws <= 0.0 { continue; }
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = if (rng >> 63) == 0 { ws } else { -ws };
                if !comp_refs[br.from_idx] { rhs[br.from_idx] += val; }
                if !comp_refs[br.to_idx] { rhs[br.to_idx] -= val; }
            }
            let mut out = vec![0.0; nb];
            fac.solve_in_place(rhs, &mut out, buf);
            out
        }).collect();
        (0..ne).into_par_iter().map(|e| {
            let w = edge_weights[e];
            if w <= 0.0 { return 0.0; }
            let br = &net.branches[e];
            (w * (0..jl_dim).map(|r| (emb[r][br.from_idx] - emb[r][br.to_idx]).powi(2)).sum::<f64>()).clamp(0.0, 1.0)
        }).collect()
    };
    let smooth_cutoff = lev.iter().map(|&l| quintic_smooth_cutoff(1.0 - l, beta)).collect();
    SpectralLeverageReport { edge_weights, leverage_scores: lev, smooth_cutoff, jl_dim, used_exact, embedding: emb, laplacian_fac: Some(fac), comp_refs }
}

/// Computes exact `LODF_{f,e}` using exact `lev_e_exact = w_e * (phi[u] - phi[v])`.
pub fn compute_lodf_column(
    net: &GridNetwork, weights: &[f64], comp_refs: &[bool], outage_e: usize, fac: &SqdFactor,
) -> Vec<f64> {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let mut lodf = vec![0.0; ne];
    if outage_e >= ne || weights[outage_e] <= 0.0 { return lodf; }
    let br_e = &net.branches[outage_e];
    let mut rhs = vec![0.0; nb];
    if !comp_refs[br_e.from_idx] { rhs[br_e.from_idx] = 1.0; }
    if !comp_refs[br_e.to_idx] { rhs[br_e.to_idx] = -1.0; }
    let phi = fac.solve(&rhs);
    let lev_e_exact = weights[outage_e] * (phi[br_e.from_idx] - phi[br_e.to_idx]);
    if lev_e_exact >= 1.0 - 1e-9 { return lodf; }
    let inv_denom = 1.0 / (1.0 - lev_e_exact).max(1e-9);
    for (f, br_f) in net.branches.iter().enumerate() {
        if f == outage_e || weights[f] <= 0.0 { continue; }
        lodf[f] = weights[f] * (phi[br_f.from_idx] - phi[br_f.to_idx]) * inv_denom;
    }
    lodf
}
