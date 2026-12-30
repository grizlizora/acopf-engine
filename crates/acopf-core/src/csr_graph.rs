use crate::network::GridNetwork;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsrGraph {
    pub n_nodes: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub edge_idx: Vec<usize>,
}

impl GridNetwork {
    /// Deterministic CSR builder with 2-pass parallel chunk degree count on large grids (`#28`).
    pub fn build_csr(&self) -> CsrGraph {
        let (n, m) = (self.buses.len(), self.branches.len());
        let deg = if m >= 65_536 && rayon::current_num_threads() > 1 {
            let n_ch = (rayon::current_num_threads() * 2).min(16);
            let ch_len = m.div_ceil(n_ch);
            let parts: Vec<Vec<u32>> = self.branches.par_chunks(ch_len).map(|ch| {
                let mut d = vec![0u32; n];
                for br in ch { if br.status { d[br.from_idx] += 1; d[br.to_idx] += 1; } }
                d
            }).collect();
            let mut deg = vec![0usize; n];
            for p in &parts { for i in 0..n { deg[i] += p[i] as usize; } }
            deg
        } else {
            let mut deg = vec![0usize; n];
            for br in &self.branches { if br.status { deg[br.from_idx] += 1; deg[br.to_idx] += 1; } }
            deg
        };
        let mut row_ptr = vec![0usize; n + 1];
        for i in 0..n { row_ptr[i + 1] = row_ptr[i] + deg[i]; }
        let nnz = row_ptr[n];
        let (mut col_idx, mut edge_idx, mut cursor) = (vec![0usize; nnz], vec![0usize; nnz], row_ptr[..n].to_vec());
        for (e, br) in self.branches.iter().enumerate() {
            if !br.status { continue; }
            let pf = cursor[br.from_idx]; col_idx[pf] = br.to_idx; edge_idx[pf] = e; cursor[br.from_idx] += 1;
            let pt = cursor[br.to_idx]; col_idx[pt] = br.from_idx; edge_idx[pt] = e; cursor[br.to_idx] += 1;
        }
        CsrGraph { n_nodes: n, row_ptr, col_idx, edge_idx }
    }

    pub fn topology_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ (self.buses.len() as u64).rotate_left(32)
            ^ (self.ref_bus_idx as u64).rotate_left(13) ^ self.base_mva.to_bits();
        h = h.wrapping_mul(0x100000001b3);
        for (idx, br) in self.branches.iter().enumerate() {
            let v = ((idx as u64) << 1) | u64::from(br.status);
            h ^= v ^ (br.from_idx as u64).rotate_left(17) ^ (br.to_idx as u64).rotate_left(37);
            h = h.wrapping_mul(0x100000001b3);
        }
        for (idx, g) in self.generators.iter().enumerate() {
            let v = (((idx as u64) << 1) | u64::from(g.status)) ^ (g.bus_idx as u64).rotate_left(23) ^ 0x9e3779b97f4a7c15;
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    pub fn physics_hash(&self) -> u64 {
        let mut h = self.topology_hash();
        for b in &self.buses {
            h ^= b.pd.to_bits() ^ b.qd.to_bits().rotate_left(9) ^ b.gs.to_bits().rotate_left(19) ^ b.bs.to_bits().rotate_left(29)
                ^ b.vmin.to_bits().rotate_left(41) ^ b.vmax.to_bits().rotate_left(53) ^ (b.bus_type as u64).rotate_left(3);
            h = h.wrapping_mul(0x100000001b3);
        }
        for g in &self.generators {
            h ^= g.pmin.to_bits() ^ g.pmax.to_bits().rotate_left(13) ^ g.qmin.to_bits().rotate_left(27) ^ g.qmax.to_bits().rotate_left(39)
                ^ g.c2_pu.to_bits().rotate_left(7) ^ g.c1_pu.to_bits().rotate_left(21) ^ g.c0.to_bits().rotate_left(47);
            h = h.wrapping_mul(0x100000001b3);
        }
        for br in &self.branches {
            h ^= br.r.to_bits() ^ br.x.to_bits().rotate_left(11) ^ br.b.to_bits().rotate_left(23)
                ^ br.tap.to_bits().rotate_left(37) ^ br.shift_rad.to_bits().rotate_left(49) ^ br.rate_a.to_bits().rotate_left(7)
                ^ br.angmin_rad.to_bits().rotate_left(17) ^ br.angmax_rad.to_bits().rotate_left(31);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
}

impl CsrGraph {
    /// Iterative (stack-safe at 1M+ nodes) O(N + E) Tarjan bridge detector.
    /// Tracks `parent_edge` so parallel edges between the same endpoints are never marked as bridges.
    pub fn find_bridges(&self, n_branches: usize) -> Vec<bool> {
        let n = self.n_nodes;
        let mut is_bridge = vec![false; n_branches];
        let mut disc = vec![0u32; n];
        let mut low = vec![0u32; n];
        let mut timer = 0u32;
        // Stack frames: (node, parent_edge, next_csr_pos)
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();

        for start in 0..n {
            if disc[start] != 0 { continue; }
            timer += 1; disc[start] = timer; low[start] = timer;
            stack.push((start, usize::MAX, self.row_ptr[start]));
            while let Some((u, p_edge, pos)) = stack.last_mut() {
                let (u_val, pe_val, end) = (*u, *p_edge, self.row_ptr[*u + 1]);
                if *pos < end {
                    let p = *pos; *pos += 1;
                    let (v, e) = (self.col_idx[p], self.edge_idx[p]);
                    if e == pe_val { continue; }
                    if disc[v] == 0 {
                        timer += 1; disc[v] = timer; low[v] = timer;
                        stack.push((v, e, self.row_ptr[v]));
                    } else if disc[v] < low[u_val] { low[u_val] = disc[v]; }
                } else {
                    stack.pop();
                    if let Some(&(parent, _, _)) = stack.last() {
                        if low[u_val] < low[parent] { low[parent] = low[u_val]; }
                        if low[u_val] > disc[parent] && pe_val < n_branches { is_bridge[pe_val] = true; }
                    }
                }
            }
        }
        is_bridge
    }
}
