use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Unbounded `BinaryHeap` Fiduccia-Mattheyses weighted bisection refinement with adaptive move cap (`#10`).
pub fn fm_refine_weighted(ptr: &[usize], nbrs: &[usize], ew: &[usize], nv: &[usize], label: &mut [u8]) {
    let n = nv.len();
    if n < 4 { return; }
    let total: usize = nv.iter().sum();
    let max_nv = nv.iter().copied().max().unwrap_or(1);
    let delta_imb = (0.05 + 1.5 * (max_nv as f64) / (total.max(1) as f64)).clamp(0.05, 0.25);
    let (min_w, max_w) = (((0.5 - delta_imb) * total as f64) as usize, ((0.5 + delta_imb) * total as f64) as usize);
    let mut w0: usize = (0..n).filter(|&i| label[i] == 0).map(|i| nv[i]).sum();
    let (mut gain, mut locked) = (vec![0isize; n], vec![false; n]);
    let mut cur_cut = 0isize;
    for u in 0..n { for p in ptr[u]..ptr[u + 1] { if u < nbrs[p] && label[u] != label[nbrs[p]] { cur_cut += ew[p] as isize; } } }

    for _pass in 0..2 {
        locked.fill(false);
        let mut heaps: [BinaryHeap<(isize, Reverse<usize>)>; 2] = [BinaryHeap::new(), BinaryHeap::new()];
        let mut bnd = 0usize;
        for u in 0..n {
            let (mut ext, mut int_) = (0isize, 0isize);
            for p in ptr[u]..ptr[u + 1] { if label[nbrs[p]] == label[u] { int_ += ew[p] as isize; } else { ext += ew[p] as isize; } }
            gain[u] = ext - int_;
            if ext > 0 { bnd += 1; heaps[label[u] as usize].push((gain[u], Reverse(u))); }
        }
        let move_cap = (4 * bnd).max(4 * (n as f64).sqrt() as usize).min(2 * n);
        let (mut best_cut, mut cut, mut best_len, mut moves) = (cur_cut, cur_cut, 0usize, Vec::with_capacity(move_cap.min(n)));
        for _ in 0..move_cap {
            let mut peek_valid = |s: usize| -> Option<(isize, usize)> {
                while let Some(&(g, Reverse(u))) = heaps[s].peek() {
                    if locked[u] || label[u] as usize != s || gain[u] != g { heaps[s].pop(); continue; }
                    return Some((g, u));
                }
                None
            };
            let c0 = peek_valid(0).filter(|&(_, u)| w0 >= nv[u] + min_w);
            let c1 = peek_valid(1).filter(|&(_, u)| w0 + nv[u] <= max_w);
            let Some((_, u)) = (match (c0, c1) {
                (Some((ga, a)), Some((gb, b))) => Some(if ga > gb || (ga == gb && a < b) { (ga, a) } else { (gb, b) }),
                (Some(a), None) => Some(a), (None, Some(b)) => Some(b), (None, None) => None,
            }) else { break };
            let old_s = label[u] as usize;
            heaps[old_s].pop();
            locked[u] = true; label[u] = 1 - label[u];
            if old_s == 0 { w0 -= nv[u]; } else { w0 += nv[u]; }
            cut -= gain[u]; moves.push((u, old_s as u8));
            if cut < best_cut { best_cut = cut; best_len = moves.len(); }
            for p in ptr[u]..ptr[u + 1] {
                let v = nbrs[p]; if locked[v] { continue; }
                let vs = label[v] as usize;
                gain[v] += if vs == old_s { 2 * ew[p] as isize } else { -2 * ew[p] as isize };
                heaps[vs].push((gain[v], Reverse(v)));
            }
            if moves.len() >= best_len + 48 { break; }
        }
        for &(u, old_s) in moves[best_len..].iter().rev() { label[u] = old_s; if old_s == 0 { w0 += nv[u]; } else { w0 -= nv[u]; } }
        if best_cut >= cur_cut { break; }
        cur_cut = best_cut;
    }
}

/// Balance-guarded dual-orientation Dinic minimum-weight vertex separator (flat CSR network, `#10`).
pub fn thin_separator_dinic(ptr: &[usize], nbrs: &[usize], nv: &[usize], label: &mut [u8]) {
    let n = nv.len();
    let (mut b0, mut b1, mut loc) = (Vec::new(), Vec::new(), vec![usize::MAX; n]);
    for u in 0..n {
        let other = 1 - label[u];
        if nbrs[ptr[u]..ptr[u + 1]].iter().any(|&v| label[v] == other) {
            if label[u] == 0 { loc[u] = b0.len(); b0.push(u); } else { loc[u] = b1.len(); b1.push(u); }
        }
    }
    if b0.is_empty() || b1.is_empty() { return; }
    let w_cand = |flip: bool| -> (usize, usize, Vec<usize>) {
        let (left, right) = if flip { (&b1, &b0) } else { (&b0, &b1) };
        let (nl, nr) = (left.len(), right.len());
        let (src, snk, nv_g) = (0usize, nl + nr + 1, nl + nr + 2);
        let mut adj: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); nv_g];
        let add_e = |adj: &mut [Vec<(usize, usize, usize)>], u: usize, v: usize, cap: usize| {
            let (ru, rv) = (adj[v].len(), adj[u].len());
            adj[u].push((v, cap, ru)); adj[v].push((u, 0, rv));
        };
        let inf = nv.iter().sum::<usize>() + 1;
        let r_side: u8 = if flip { 0 } else { 1 };
        for (i, &u) in left.iter().enumerate() {
            add_e(&mut adj, src, 1 + i, nv[u].max(1));
            for &v in &nbrs[ptr[u]..ptr[u + 1]] {
                if label[v] == r_side && loc[v] != usize::MAX { add_e(&mut adj, 1 + i, 1 + nl + loc[v], inf); }
            }
        }
        for (j, &v) in right.iter().enumerate() { add_e(&mut adj, 1 + nl + j, snk, nv[v].max(1)); }
        let (mut lvl, mut it_ptr, mut q) = (vec![usize::MAX; nv_g], vec![0usize; nv_g], VecDeque::with_capacity(nv_g));
        loop {
            lvl.fill(usize::MAX); q.clear(); lvl[src] = 0; q.push_back(src);
            while let Some(u) = q.pop_front() {
                for &(v, cap, _) in &adj[u] { if cap > 0 && lvl[v] == usize::MAX { lvl[v] = lvl[u] + 1; q.push_back(v); } }
            }
            if lvl[snk] == usize::MAX { break; }
            it_ptr.fill(0);
            while dinic_dfs(src, snk, inf, &lvl, &mut it_ptr, &mut adj) > 0 {}
        }
        let mut sep = Vec::new();
        let (mut sw, mut d0, mut d1) = (0usize, 0usize, 0usize);
        for (i, &u) in left.iter().enumerate() {
            if lvl[1 + i] == usize::MAX { sep.push(u); sw += nv[u]; if !flip { d0 += nv[u]; } else { d1 += nv[u]; } }
        }
        for (j, &v) in right.iter().enumerate() {
            if lvl[1 + nl + j] != usize::MAX { sep.push(v); sw += nv[v]; if !flip { d1 += nv[v]; } else { d0 += nv[v]; } }
        }
        (sw, d0.abs_diff(d1), sep)
    };
    let (sw_a, imb_a, sep_a) = w_cand(false);
    let (sw_b, imb_b, sep_b) = w_cand(true);
    let chosen = if sw_b < sw_a || (sw_b == sw_a && imb_b < imb_a) { sep_b } else { sep_a };
    for u in chosen { label[u] = 2; }
}

fn dinic_dfs(u: usize, snk: usize, pushed: usize, lvl: &[usize], it: &mut [usize], adj: &mut [Vec<(usize, usize, usize)>]) -> usize {
    if u == snk || pushed == 0 { return pushed; }
    while it[u] < adj[u].len() {
        let idx = it[u]; let (v, cap, rev) = adj[u][idx];
        if cap > 0 && lvl[v] == lvl[u] + 1 {
            let tr = dinic_dfs(v, snk, pushed.min(cap), lvl, it, adj);
            if tr > 0 { adj[u][idx].1 -= tr; adj[v][rev].1 += tr; return tr; }
        }
        it[u] += 1;
    }
    0
}
