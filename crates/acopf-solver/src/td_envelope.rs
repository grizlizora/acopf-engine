use acopf_core::{CsrGraph, GridNetwork};
use rayon::prelude::*;
use std::collections::VecDeque;

pub use crate::td_sweep::{forward_backward_exact_ac, sweep_in_place, FeederSweepResult, SweepWorkspace};

#[derive(Debug, Clone)]
pub struct RadialNode { pub bus_idx: usize, pub parent_bus: usize, pub parent_local_idx: Option<usize>, pub branch_idx: usize }
#[derive(Debug, Clone)]
pub struct RadialFeeder {
    pub root_bus: usize, pub nodes: Vec<RadialNode>, pub p_eq_lin: f64, pub q_eq_lin: f64,
    pub v_in_min: f64, pub v_in_max: f64, pub v_out_min: f64, pub v_out_max: f64,
}
#[derive(Default)]
pub(crate) struct EnvelopeScratch { pub p_sub: Vec<f64>, pub q_sub: Vec<f64>, pub dv_lin: Vec<f64>, pub ell: Vec<f64>, pub sub_r: Vec<f64>, pub sub_x: Vec<f64>, pub y: Vec<f64> }
impl EnvelopeScratch {
    pub(crate) fn reset(&mut self, m: usize) {
        for v in [&mut self.p_sub, &mut self.q_sub, &mut self.dv_lin, &mut self.ell, &mut self.sub_r, &mut self.sub_x, &mut self.y] { v.clear(); v.resize(m, 0.0); }
    }
}
pub fn detect_radial_feeders(net: &GridNetwork) -> Vec<RadialFeeder> { detect_radial_feeders_csr(net, &net.build_csr()) }

/// Shared-CSR P5 radial feeder detection with reusable `EnvelopeScratch` (`#25`, 0 per-feeder allocs).
pub fn detect_radial_feeders_csr(net: &GridNetwork, csr: &CsrGraph) -> Vec<RadialFeeder> {
    let nb = net.buses.len();
    let mut has_gen = vec![false; nb];
    for g in &net.generators { has_gen[g.bus_idx] = true; }
    let mut deg: Vec<usize> = (0..nb).map(|i| csr.row_ptr[i + 1] - csr.row_ptr[i]).collect();

    let (mut is_rad, mut p_bus, mut p_br) = (vec![false; nb], vec![usize::MAX; nb], vec![usize::MAX; nb]);
    let mut queue: VecDeque<usize> = (0..nb)
        .filter(|&i| deg[i] == 1 && !has_gen[i] && i != net.ref_bus_idx).collect();
    let mut peeled = Vec::with_capacity(nb);
    while let Some(u) = queue.pop_front() {
        if is_rad[u] || deg[u] != 1 { continue; }
        let p_opt = (csr.row_ptr[u]..csr.row_ptr[u + 1])
            .find(|&p| !is_rad[csr.col_idx[p]]).map(|p| (csr.col_idx[p], csr.edge_idx[p]));
        let Some((par, br_idx)) = p_opt else { continue };
        let br = &net.branches[br_idx];
        if (br.tap - 1.0).abs() >= 1e-9 || br.shift_rad.abs() >= 1e-9 || br.r < 0.0 || br.x < 0.0 { continue; }
        is_rad[u] = true; p_bus[u] = par; p_br[u] = br_idx;
        peeled.push(u); deg[u] = 0; deg[par] = deg[par].saturating_sub(1);
        if deg[par] == 1 && !has_gen[par] && par != net.ref_bus_idx { queue.push_back(par); }
    }
    if peeled.is_empty() { return Vec::new(); }

    let (mut root_of, mut root_to_fid, mut local_idx) = (vec![usize::MAX; nb], vec![usize::MAX; nb], vec![usize::MAX; nb]);
    let (mut roots, mut groups) = (Vec::new(), Vec::new());
    for &u in peeled.iter().rev() {
        let p = p_bus[u];
        let r = if is_rad[p] { root_of[p] } else { p };
        root_of[u] = r;
        let fid = if root_to_fid[r] == usize::MAX {
            let id = roots.len(); root_to_fid[r] = id; roots.push(r); groups.push(Vec::with_capacity(12)); id
        } else { root_to_fid[r] };
        let parent_local_idx = if is_rad[p] { Some(local_idx[p]) } else { None };
        local_idx[u] = groups[fid].len();
        groups[fid].push(RadialNode { bus_idx: u, parent_bus: p, parent_local_idx, branch_idx: p_br[u] });
    }
    if roots.len() >= 1024 {
        roots.into_par_iter().zip(groups).map_init(EnvelopeScratch::default, |sc, (root, nodes)| {
            build_feeder_envelope(net, root, nodes, sc)
        }).collect()
    } else {
        let mut sc = EnvelopeScratch::default();
        roots.into_iter().zip(groups).map(|(root, nodes)| build_feeder_envelope(net, root, nodes, &mut sc)).collect()
    }
}

pub(crate) fn compute_hv_into(net: &GridNetwork, nodes: &[RadialNode], ell: &[f64], sub_r: &mut [f64], sub_x: &mut [f64], y: &mut [f64]) {
    let m = nodes.len();
    for k in (0..m).rev() {
        let br = &net.branches[nodes[k].branch_idx];
        let (sr, sx) = (sub_r[k] + br.r.abs() * ell[k], sub_x[k] + br.x.abs() * ell[k]);
        if let Some(pk) = nodes[k].parent_local_idx { sub_r[pk] += sr; sub_x[pk] += sx; }
    }
    for k in 0..m {
        let br = &net.branches[nodes[k].branch_idx];
        let (ra, xa) = (br.r.abs(), br.x.abs());
        let delta_k = (ra * ra + xa * xa) * ell[k] + 2.0 * (ra * sub_r[k] + xa * sub_x[k]);
        y[k] = nodes[k].parent_local_idx.map_or(0.0, |pk| y[pk]) + delta_k;
    }
}

/// Exact zero-subtraction O(m) 2-pass tree computation of `y = H_v * ell`.
pub fn compute_hv_loss_shift_vec(net: &GridNetwork, nodes: &[RadialNode], ell: &[f64]) -> Vec<f64> {
    let m = nodes.len();
    let (mut sub_r, mut sub_x, mut y) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    compute_hv_into(net, nodes, ell, &mut sub_r, &mut sub_x, &mut y);
    y
}

pub fn compute_hv_loss_shift_matrix(net: &GridNetwork, feeder: &RadialFeeder) -> Vec<Vec<f64>> {
    let m = feeder.nodes.len();
    let (mut hv, mut e_l) = (vec![vec![0.0; m]; m], vec![0.0; m]);
    for l in 0..m {
        e_l[l] = 1.0;
        let col = compute_hv_loss_shift_vec(net, &feeder.nodes, &e_l);
        for k in 0..m { hv[k][l] = col[k]; }
        e_l[l] = 0.0;
    }
    hv
}

fn build_feeder_envelope(net: &GridNetwork, root_bus: usize, nodes: Vec<RadialNode>, sc: &mut EnvelopeScratch) -> RadialFeeder {
    let m = nodes.len();
    sc.reset(m);
    for k in (0..m).rev() {
        let b = &net.buses[nodes[k].bus_idx];
        sc.p_sub[k] += b.pd + b.gs; sc.q_sub[k] += b.qd - b.bs;
        if let Some(pk) = nodes[k].parent_local_idx { sc.p_sub[pk] += sc.p_sub[k]; sc.q_sub[pk] += sc.q_sub[k]; }
    }
    let (mut p_eq, mut q_eq) = (0.0, 0.0);
    for k in 0..m {
        let br = &net.branches[nodes[k].branch_idx];
        sc.dv_lin[k] = nodes[k].parent_local_idx.map_or(0.0, |pk| sc.dv_lin[pk]) + 2.0 * (br.r * sc.p_sub[k] + br.x * sc.q_sub[k]);
        let vmin_k = net.buses[nodes[k].bus_idx].vmin.max(0.5);
        sc.ell[k] = (sc.p_sub[k] * sc.p_sub[k] + sc.q_sub[k] * sc.q_sub[k]) / (vmin_k * vmin_k);
        if nodes[k].parent_local_idx.is_none() { p_eq += sc.p_sub[k]; q_eq += sc.q_sub[k]; }
    }
    compute_hv_into(net, &nodes, &sc.ell, &mut sc.sub_r, &mut sc.sub_x, &mut sc.y);
    let (mut v_out_min, mut v_out_max) = (net.buses[root_bus].vmin, net.buses[root_bus].vmax);
    let (mut v_in_min, mut v_in_max) = (v_out_min, v_out_max);
    for (k, nd) in nodes.iter().enumerate() {
        let b = &net.buses[nd.bus_idx];
        v_out_min = v_out_min.max((b.vmin * b.vmin + sc.dv_lin[k]).max(0.25).sqrt());
        v_out_max = v_out_max.min((b.vmax * b.vmax + sc.dv_lin[k] + sc.y[k]).max(0.25).sqrt());
        v_in_min = v_in_min.max((b.vmin * b.vmin + sc.dv_lin[k] + sc.y[k]).max(0.25).sqrt());
        v_in_max = v_in_max.min((b.vmax * b.vmax + sc.dv_lin[k]).max(0.25).sqrt());
    }
    RadialFeeder { root_bus, nodes, p_eq_lin: p_eq, q_eq_lin: q_eq, v_in_min, v_in_max, v_out_min, v_out_max }
}
