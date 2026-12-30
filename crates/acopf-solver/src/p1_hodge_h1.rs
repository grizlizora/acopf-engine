use acopf_core::GridNetwork;
use acopf_linalg::{SqdFactor, TripletBuilder};
use std::collections::VecDeque;

/// Weighted Hodge H^1 cycle-space decomposition: `(B W B^T) theta_hat = B W delta_bar`.
#[derive(Debug, Clone)]
pub struct HodgeH1Result {
    pub theta_hat: Vec<f64>,
    pub harmonic_residual: Vec<f64>,
    pub h1_harmonic_norm: f64,
}

/// Cached unweighted graph Laplacian factor `B B^T` (zero diagonal leak, `#20`) for fast `Pi_{ker(B)}`.
pub struct HodgeProjector {
    pub is_ref: Vec<bool>,
    pub fac: Option<SqdFactor>,
}

impl HodgeProjector {
    pub fn build(net: &GridNetwork, weights: Option<&[f64]>) -> Self {
        let nb = net.buses.len();
        if nb <= 1 { return Self { is_ref: vec![true; nb], fac: None }; }
        let csr = net.build_csr();
        let (mut vis, mut is_ref) = (vec![false; nb], vec![false; nb]);
        let mut order: Vec<usize> = Vec::with_capacity(nb);
        if net.ref_bus_idx < nb { order.push(net.ref_bus_idx); }
        for i in 0..nb { if i != net.ref_bus_idx { order.push(i); } }
        let mut q = VecDeque::new();
        for root in order {
            if vis[root] { continue; }
            is_ref[root] = true; vis[root] = true; q.push_back(root);
            while let Some(u) = q.pop_front() {
                for pos in csr.row_ptr[u]..csr.row_ptr[u + 1] {
                    let v = csr.col_idx[pos];
                    if !vis[v] { vis[v] = true; q.push_back(v); }
                }
            }
        }
        let mut tb = TripletBuilder::new(nb);
        let mut diag = vec![0.0f64; nb]; // #20: zero diagonal leak!
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.from_idx == br.to_idx { continue; }
            let (u, v) = (br.from_idx, br.to_idx);
            let w = weights.and_then(|ws| ws.get(e).copied()).unwrap_or(1.0).clamp(1e-6, 1e6);
            if !is_ref[u] { diag[u] += w; }
            if !is_ref[v] { diag[v] += w; }
            if !is_ref[u] && !is_ref[v] { tb.add(u, v, -w); }
        }
        for i in 0..nb { tb.add(i, i, if is_ref[i] || diag[i] == 0.0 { 1.0 } else { diag[i] }); }
        Self { is_ref, fac: SqdFactor::factorize(&tb.build(), 1e-14).ok() }
    }

    pub fn project_ker_b(&self, net: &GridNetwork, delta: &[f64], weights: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
        let (nb, ne) = (net.buses.len(), net.branches.len());
        let mut rhs = vec![0.0f64; nb];
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.from_idx == br.to_idx { continue; }
            let (u, v) = (br.from_idx, br.to_idx);
            let w = weights.and_then(|ws| ws.get(e).copied()).unwrap_or(1.0).clamp(1e-6, 1e6);
            let d = delta.get(e).copied().unwrap_or(0.0);
            if !self.is_ref[u] { rhs[u] += w * d; }
            if !self.is_ref[v] { rhs[v] -= w * d; }
        }
        let mut theta = self.fac.as_ref().map_or_else(|| vec![0.0; nb], |f| f.solve(&rhs));
        for i in 0..nb { if self.is_ref[i] || !theta[i].is_finite() { theta[i] = 0.0; } }
        let mut harm = vec![0.0f64; ne];
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.from_idx == br.to_idx { continue; }
            harm[e] = delta.get(e).copied().unwrap_or(0.0) - (theta[br.from_idx] - theta[br.to_idx]);
        }
        (theta, harm)
    }
}

pub fn build_spd_laplacian(net: &GridNetwork, edge_w: &[f64], bus_diag: &[f64]) -> Option<SqdFactor> {
    let nb = net.buses.len();
    if nb == 0 { return None; }
    let mut tb = TripletBuilder::new(nb);
    let mut diag: Vec<f64> = bus_diag.iter().map(|&d| d.max(1e-6)).collect();
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let w = edge_w.get(e).copied().unwrap_or(1.0).clamp(1e-6, 1e6);
        let (u, v) = (br.from_idx, br.to_idx);
        diag[u] += w; diag[v] += w;
        tb.add(u, v, -w);
    }
    for (i, &d) in diag.iter().enumerate() { tb.add(i, i, d); }
    SqdFactor::factorize(&tb.build(), 1e-14).ok()
}

pub fn solve_weighted_hodge_h1(net: &GridNetwork, delta_bar: &[f64], weights: &[f64]) -> HodgeH1Result {
    let proj = HodgeProjector::build(net, Some(weights));
    let (theta_hat, harmonic_residual) = proj.project_ker_b(net, delta_bar, Some(weights));
    let h1_harmonic_norm = harmonic_residual.iter().map(|v| v * v).sum::<f64>().sqrt();
    HodgeH1Result { theta_hat, harmonic_residual, h1_harmonic_norm }
}
