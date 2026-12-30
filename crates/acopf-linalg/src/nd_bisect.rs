use crate::nd_refine::{fm_refine_weighted, thin_separator_dinic};
use crate::nd_sep_refine::refine_vertex_separator_3way;
use std::collections::VecDeque;

/// Induces a compact local CSR subgraph for `nodes` using a caller-owned reusable `map` (`O(|nodes| + |E_sub|)`).
pub fn induce_subgraph(
    nodes: &[usize], g_ptr: &[usize], g_nbrs: &[usize], g_nv: &[usize], map: &mut [usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    for (loc, &g) in nodes.iter().enumerate() { map[g] = loc; }
    let (mut ptr, mut nbrs, mut nv) = (Vec::with_capacity(nodes.len() + 1), Vec::new(), Vec::with_capacity(nodes.len()));
    ptr.push(0);
    for &g in nodes {
        nv.push(g_nv[g]);
        for &u in &g_nbrs[g_ptr[g]..g_ptr[g + 1]] { if map[u] != usize::MAX { nbrs.push(map[u]); } }
        ptr.push(nbrs.len());
    }
    for &g in nodes { map[g] = usize::MAX; }
    (ptr, nbrs, nv)
}

/// Multilevel conductance-HEM coarsening + multi-start BFS bisection + unbounded FM + Dinic + 3-way separator FM (`#10`).
pub fn bisect_with_fm_separator(ptr: &[usize], nbrs: &[usize], nv: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = nv.len();
    let mut levels: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)> = Vec::new();
    let (mut cp, mut cn, mut ce, mut cw) = (ptr.to_vec(), nbrs.to_vec(), vec![1usize; nbrs.len()], nv.to_vec());
    while cw.len() > 128 {
        let prev_n = cw.len();
        let (np, nn, ne, nw, f2c) = conductance_hem_coarsen(&cp, &cn, &ce, &cw);
        if nw.len() >= (prev_n * 4) / 5 { break; }
        levels.push((cp, cn, ce, cw, f2c));
        cp = np; cn = nn; ce = ne; cw = nw;
    }
    let mut label = multi_start_bisect(&cp, &cn, &ce, &cw);
    fm_refine_weighted(&cp, &cn, &ce, &cw, &mut label);
    for (lp, ln, le, lw, f2c) in levels.into_iter().rev() {
        label = f2c.into_iter().map(|c| label[c]).collect();
        fm_refine_weighted(&lp, &ln, &le, &lw, &mut label);
    }
    thin_separator_dinic(ptr, nbrs, nv, &mut label);
    refine_vertex_separator_3way(ptr, nbrs, nv, &mut label);
    for u in 0..n {
        if label[u] != 2 { continue; }
        let (mut h0, mut h1) = (false, false);
        for &v in &nbrs[ptr[u]..ptr[u + 1]] { if label[v] == 0 { h0 = true; } else if label[v] == 1 { h1 = true; } }
        if !h1 { label[u] = 0; } else if !h0 { label[u] = 1; }
    }
    let (mut a, mut b, mut s) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &l) in label.iter().enumerate() { match l { 0 => a.push(i), 1 => b.push(i), _ => s.push(i) } }
    (a, b, s)
}

fn conductance_hem_coarsen(
    ptr: &[usize], nbrs: &[usize], ew: &[usize], nv: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = nv.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&u| (nv[u], ptr[u + 1] - ptr[u], u));
    let (mut f2c, mut c_nv) = (vec![usize::MAX; n], Vec::with_capacity(n / 2 + 1));
    for u in order {
        if f2c[u] != usize::MAX { continue; }
        let cid = c_nv.len(); f2c[u] = cid; let mut w = nv[u];
        let mut best: Option<(u64, usize)> = None;
        for p in ptr[u]..ptr[u + 1] {
            let v = nbrs[p];
            if f2c[v] != usize::MAX { continue; }
            let deg_v = (ptr[v + 1] - ptr[v]).max(1) as u64;
            let score = ((ew[p] as u64) << 16) / (deg_v * (nv[v].max(1) as u64));
            if best.is_none_or(|(bs, bv)| score > bs || (score == bs && v < bv)) { best = Some((score, v)); }
        }
        if let Some((_, v)) = best { f2c[v] = cid; w += nv[v]; }
        c_nv.push(w);
    }
    let nc = c_nv.len();
    let mut deg = vec![0usize; nc];
    for u in 0..n { let cu = f2c[u]; for &v in &nbrs[ptr[u]..ptr[u + 1]] { if f2c[v] != cu { deg[cu] += 1; } } }
    let mut tmp_p = vec![0usize; nc + 1];
    for c in 0..nc { tmp_p[c + 1] = tmp_p[c] + deg[c]; }
    let (mut tmp_e, mut cur) = (vec![(0usize, 0usize); tmp_p[nc]], tmp_p[..nc].to_vec());
    for u in 0..n {
        let cu = f2c[u];
        for p in ptr[u]..ptr[u + 1] { let cv = f2c[nbrs[p]]; if cv != cu { tmp_e[cur[cu]] = (cv, ew[p]); cur[cu] += 1; } }
    }
    let (mut c_ptr, mut c_nbrs, mut c_ew) = (Vec::with_capacity(nc + 1), Vec::with_capacity(tmp_p[nc]), Vec::with_capacity(tmp_p[nc]));
    c_ptr.push(0);
    for c in 0..nc {
        let sl = &mut tmp_e[tmp_p[c]..tmp_p[c + 1]];
        sl.sort_unstable_by_key(|&(v, _)| v);
        let mut i = 0usize;
        while i < sl.len() {
            let (v, mut w) = sl[i]; i += 1;
            while i < sl.len() && sl[i].0 == v { w += sl[i].1; i += 1; }
            c_nbrs.push(v); c_ew.push(w);
        }
        c_ptr.push(c_nbrs.len());
    }
    (c_ptr, c_nbrs, c_ew, c_nv, f2c)
}

fn multi_start_bisect(ptr: &[usize], nbrs: &[usize], ew: &[usize], nv: &[usize]) -> Vec<u8> {
    let n = nv.len();
    let s0 = (0..n).min_by_key(|&i| (ptr[i + 1] - ptr[i], i)).unwrap_or(0);
    let s1 = (0..n).max_by_key(|&i| (ptr[i + 1] - ptr[i], usize::MAX - i)).unwrap_or(0);
    let p0 = bfs_bisect_from(ptr, nbrs, nv, s0);
    let p1 = bfs_bisect_from(ptr, nbrs, nv, s1);
    let cut = |p: &[u8]| -> usize {
        let mut c = 0;
        for u in 0..n { for k in ptr[u]..ptr[u + 1] { if u < nbrs[k] && p[u] != p[nbrs[k]] { c += ew[k]; } } }
        c
    };
    if cut(&p1) < cut(&p0) { p1 } else { p0 }
}

fn bfs_bisect_from(ptr: &[usize], nbrs: &[usize], nv: &[usize], mut start: usize) -> Vec<u8> {
    let (n, half) = (nv.len(), nv.iter().sum::<usize>() / 2);
    let (mut q, mut vis) = (VecDeque::with_capacity(n), vec![false; n]);
    for _ in 0..3 {
        vis.fill(false); q.clear(); vis[start] = true; q.push_back(start);
        while let Some(u) = q.pop_front() {
            start = u;
            for &v in &nbrs[ptr[u]..ptr[u + 1]] { if !vis[v] { vis[v] = true; q.push_back(v); } }
        }
    }
    let (mut part, mut w0) = (vec![1u8; n], 0usize);
    vis.fill(false); q.clear();
    for seed in std::iter::once(start).chain(0..n) {
        if vis[seed] || w0 >= half { continue; }
        vis[seed] = true; q.push_back(seed);
        while let Some(u) = q.pop_front() {
            if w0 >= half { break; }
            part[u] = 0; w0 += nv[u];
            for &v in &nbrs[ptr[u]..ptr[u + 1]] { if !vis[v] { vis[v] = true; q.push_back(v); } }
        }
    }
    part
}
