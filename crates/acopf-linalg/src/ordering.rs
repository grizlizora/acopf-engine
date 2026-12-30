use crate::amd_qgraph::amd_qgraph_order;
use crate::nested_dissection::{nested_dissection_order, NdHierarchy};
use crate::ordering_utils::{build_adj_csr, etree_postorder, splitmix64};
use crate::sparse::SymCscMatrix;
use std::collections::HashMap;

pub use crate::ordering_utils::permute_sym_csc;

pub fn compute_fill_reducing_perm(a: &SymCscMatrix) -> Vec<usize> { compute_nd_hierarchy(a).perm }
pub fn compute_nd_hierarchy(a: &SymCscMatrix) -> NdHierarchy { compute_nd_hierarchy_with_thresh(a, false) }
#[inline]
pub fn compute_adaptive_nd_thresh(_ns: usize, avg_deg: f64, f_low: f64) -> usize {
    let kappa = (avg_deg - 2.0).max(0.5);
    (((3_200_000.0 * (1.0 + 2.0 * f_low)) / (kappa * kappa * kappa)) as usize).clamp(4_096, 262_144)
}

/// Computes `Defer-Compress-ND-QAMD` hierarchy; `force_nd = true` (Plugin P6) forces ND separators.
pub fn compute_nd_hierarchy_with_thresh(a: &SymCscMatrix, force_nd: bool) -> NdHierarchy {
    let n = a.n;
    if n <= 2 {
        return NdHierarchy { perm: (0..n).collect(), etree_levels: vec![0; n], separators: vec![] };
    }
    let (ptr, nbrs) = build_adj_csr(a);

    // Stage 0: Adaptive dense-row deferral (deg > max(16, 10*sqrt(n)))
    let tau_dense = ((10.0 * (n as f64).sqrt()) as usize).max(16);
    let (mut active, mut dense_tail, mut is_dense) = (Vec::with_capacity(n), Vec::new(), vec![false; n]);
    for i in 0..n {
        let d = ptr[i + 1] - ptr[i];
        if d > tau_dense { is_dense[i] = true; dense_tail.push((d, i)); } else { active.push(i); }
    }
    dense_tail.sort_unstable();

    // Stage 1: Flat-arena supernode compression via deterministic closed-neighborhood XOR hash
    let mut old_to_act = vec![usize::MAX; n];
    for (k, &u) in active.iter().enumerate() { old_to_act[u] = k; }
    let (s_ptr, s_nbrs, s_nv, s_members) = compress_supernodes(&active, &old_to_act, &ptr, &nbrs, &is_dense);

    // Stage 2+3: Spectral/dendritic adaptive QAMD vs Multilevel Parallel ND (`#09`)
    let ns = s_nv.len();
    let avg_deg = if ns > 0 { (s_nbrs.len() as f64) / (ns as f64) } else { 0.0 };
    let f_low = if ns > 0 { (0..ns).filter(|&i| s_ptr[i + 1] - s_ptr[i] <= 3).count() as f64 / (ns as f64) } else { 0.0 };
    let nd_thresh = compute_adaptive_nd_thresh(ns, avg_deg, f_low);
    let use_nd = (force_nd && ns > 16) || (avg_deg > 2.5 && (ns > nd_thresh || ns >= 140_000));
    let (s_order, s_levels, s_seps) = if use_nd {
        let leaf = if force_nd { (ns / (ns / 256).clamp(2, 512)).clamp(4, 512) } else { 512 };
        let h = nested_dissection_order(&s_ptr, &s_nbrs, &s_nv, leaf);
        (h.perm, h.etree_levels, h.separators)
    } else {
        (amd_qgraph_order(&s_ptr, &s_nbrs, &s_nv), vec![0; ns], Vec::new())
    };

    let (mut raw_perm, mut etree_levels) = (Vec::with_capacity(n), vec![0usize; n]);
    for &s in &s_order { for &u in &s_members[s] { raw_perm.push(u); etree_levels[u] = s_levels[s]; } }
    for &(_, u) in &dense_tail { raw_perm.push(u); }

    let separators: Vec<Vec<usize>> = s_seps.into_iter().map(|sep| {
        let mut gsep = Vec::new();
        for s in sep { gsep.extend_from_slice(&s_members[s]); }
        gsep
    }).collect();

    // Stage 4: Direct etree-only pass without allocating a permuted SymCscMatrix (`#12`)
    let parent = etree_from_perm_csr(n, &ptr, &nbrs, &raw_perm);
    let perm: Vec<usize> = etree_postorder(&parent).into_iter().map(|p| raw_perm[p]).collect();
    NdHierarchy { perm, etree_levels, separators }
}

/// Computes elimination tree directly from symmetric adjacency CSR & `raw_perm` with zero matrix copy (`#12`).
fn etree_from_perm_csr(n: usize, ptr: &[usize], nbrs: &[usize], raw_perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; n];
    for (new_i, &old_i) in raw_perm.iter().enumerate() { inv[old_i] = new_i; }
    let (mut parent, mut ancestor) = (vec![usize::MAX; n], vec![usize::MAX; n]);
    for k in 0..n {
        let old_k = raw_perm[k];
        for &old_i in &nbrs[ptr[old_k]..ptr[old_k + 1]] {
            let mut i = inv[old_i];
            if i >= k { continue; }
            while i < k {
                let next = ancestor[i];
                ancestor[i] = k;
                if next == usize::MAX { parent[i] = k; break; }
                i = next;
            }
        }
    }
    parent
}

fn compress_supernodes(
    active: &[usize], old_to_act: &[usize], ptr: &[usize], nbrs: &[usize], is_dense: &[bool],
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<Vec<usize>>) {
    let m = active.len();
    let (mut adj_ptr, mut adj_data) = (Vec::with_capacity(m + 1), Vec::with_capacity(nbrs.len() + m));
    adj_ptr.push(0);
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::with_capacity(m);
    let (mut s_id, mut s_members, mut closed) = (vec![usize::MAX; m], Vec::<Vec<usize>>::new(), Vec::with_capacity(32));

    for (loc, &u) in active.iter().enumerate() {
        closed.clear(); closed.push(loc);
        let mut h = splitmix64(loc as u64);
        for &v in &nbrs[ptr[u]..ptr[u + 1]] {
            if !is_dense[v] { let lv = old_to_act[v]; closed.push(lv); h ^= splitmix64(lv as u64); }
        }
        closed.sort_unstable(); closed.dedup();
        let entry = buckets.entry(h).or_default();
        let mut matched = None;
        for &cand in entry.iter() {
            if &adj_data[adj_ptr[cand]..adj_ptr[cand + 1]] == closed.as_slice() { matched = Some(s_id[cand]); break; }
        }
        if let Some(sid) = matched { s_id[loc] = sid; s_members[sid].push(u); }
        else { let sid = s_members.len(); s_id[loc] = sid; s_members.push(vec![u]); entry.push(loc); }
        adj_data.extend_from_slice(&closed); adj_ptr.push(adj_data.len());
    }

    let ns = s_members.len();
    let s_nv: Vec<usize> = s_members.iter().map(Vec::len).collect();
    let (mut s_ptr, mut s_nbrs, mut seen, mut tmp) = (Vec::with_capacity(ns + 1), Vec::new(), vec![usize::MAX; ns], Vec::with_capacity(32));
    s_ptr.push(0);
    for su in 0..ns {
        let loc = old_to_act[s_members[su][0]];
        tmp.clear();
        for &lv in &adj_data[adj_ptr[loc]..adj_ptr[loc + 1]] {
            let sv = s_id[lv];
            if sv != su && seen[sv] != su { seen[sv] = su; tmp.push(sv); }
        }
        tmp.sort_unstable(); s_nbrs.extend_from_slice(&tmp); s_ptr.push(s_nbrs.len());
    }
    (s_ptr, s_nbrs, s_nv, s_members)
}
