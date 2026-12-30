use acopf_core::{CsrGraph, GridNetwork};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandClass {
    Dead,
    Deficit,
    Surplus,
    QDeficit,
    Balanced,
}

#[derive(Debug, Clone)]
pub struct IslandInfo {
    pub id: usize,
    pub buses: Vec<usize>,
    pub ref_bus: usize,
    pub class: IslandClass,
    pub total_pd: f64,
    pub total_qd: f64,
    pub total_pmin: f64,
    pub total_pmax: f64,
    pub total_qmin: f64,
    pub total_qmax: f64,
    pub active_gens: usize,
}

#[derive(Debug, Clone)]
pub struct IslandTopologyReport {
    pub bridges: Vec<bool>,
    pub n_bridges: usize,
    pub bus_island: Vec<usize>,
    pub islands: Vec<IslandInfo>,
}

/// Fast O(V + E) single-DFS connectivity check reusing an existing `CsrGraph` (`#25`).
pub fn is_grid_connected_csr(nb: usize, csr: &CsrGraph) -> bool {
    if nb <= 1 { return true; }
    let (mut vis, mut stack, mut seen) = (vec![false; nb], Vec::with_capacity(nb), 1usize);
    vis[0] = true; stack.push(0);
    while let Some(u) = stack.pop() {
        for &v in &csr.col_idx[csr.row_ptr[u]..csr.row_ptr[u + 1]] {
            if !vis[v] { vis[v] = true; seen += 1; stack.push(v); }
        }
    }
    seen == nb
}

pub fn is_grid_connected(net: &GridNetwork) -> bool {
    is_grid_connected_csr(net.buses.len(), &net.build_csr())
}

/// Iterative O(V + E) Tarjan bridge detection + connected-component island diagnosis
/// (`Dead`, `Deficit`, `Surplus`, `QDeficit`, `Balanced`) with deterministic per-island `ref_bus`.
pub fn diagnose_islands(net: &GridNetwork) -> IslandTopologyReport {
    let nb = net.buses.len();
    let csr = net.build_csr();
    let bridges = csr.find_bridges(net.branches.len());
    let n_bridges = bridges.iter().filter(|&&b| b).count();

    let mut bus_island = vec![usize::MAX; nb];
    let mut comp_buses: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::with_capacity(nb);

    for start in 0..nb {
        if bus_island[start] != usize::MAX { continue; }
        let cid = comp_buses.len();
        let mut members = Vec::new();
        bus_island[start] = cid;
        stack.push(start);
        while let Some(u) = stack.pop() {
            members.push(u);
            for &v in &csr.col_idx[csr.row_ptr[u]..csr.row_ptr[u + 1]] {
                if bus_island[v] == usize::MAX {
                    bus_island[v] = cid;
                    stack.push(v);
                }
            }
        }
        members.sort_unstable();
        comp_buses.push(members);
    }

    let n_isl = comp_buses.len();
    let mut sum_pd = vec![0.0; n_isl];
    let mut sum_qd = vec![0.0; n_isl];
    let mut sum_pmin = vec![0.0; n_isl];
    let mut sum_pmax = vec![0.0; n_isl];
    let mut sum_qmin = vec![0.0; n_isl];
    let mut sum_qmax = vec![0.0; n_isl];
    let mut n_gens = vec![0usize; n_isl];
    let mut best_ref: Vec<(usize, f64)> = (0..n_isl).map(|c| (comp_buses[c][0], f64::NEG_INFINITY)).collect();

    for (i, b) in net.buses.iter().enumerate() {
        let c = bus_island[i];
        sum_pd[c] += b.pd;
        sum_qd[c] += b.qd;
    }
    for g in &net.generators {
        if !g.status { continue; }
        let c = bus_island[g.bus_idx];
        n_gens[c] += 1;
        sum_pmin[c] += g.pmin;
        sum_pmax[c] += g.pmax;
        sum_qmin[c] += g.qmin;
        sum_qmax[c] += g.qmax;
        if g.pmax > best_ref[c].1 { best_ref[c] = (g.bus_idx, g.pmax); }
    }
    if net.ref_bus_idx < nb {
        best_ref[bus_island[net.ref_bus_idx]].0 = net.ref_bus_idx;
    }

    let islands: Vec<IslandInfo> = (0..n_isl).map(|c| {
        let class = if n_gens[c] == 0 {
            IslandClass::Dead
        } else if sum_pmax[c] < sum_pd[c] - 1e-9 {
            IslandClass::Deficit
        } else if sum_pmin[c] > sum_pd[c] + 1e-9 {
            IslandClass::Surplus
        } else if sum_qmax[c] < sum_qd[c] - 1e-6 || sum_qmin[c] > sum_qd[c] + 1e-6 {
            IslandClass::QDeficit
        } else {
            IslandClass::Balanced
        };
        IslandInfo {
            id: c, buses: comp_buses[c].clone(), ref_bus: best_ref[c].0, class,
            total_pd: sum_pd[c], total_qd: sum_qd[c],
            total_pmin: sum_pmin[c], total_pmax: sum_pmax[c],
            total_qmin: sum_qmin[c], total_qmax: sum_qmax[c], active_gens: n_gens[c],
        }
    }).collect();

    IslandTopologyReport { bridges, n_bridges, bus_island, islands }
}
