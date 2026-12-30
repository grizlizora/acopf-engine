//! Deterministic minimum-degree chordal clique-tree decomposition + COSMO.jl merging (`WP-2`/`H2`, `0 unsafe`).
use acopf_core::GridNetwork;

#[derive(Debug, Clone)]
pub struct ChordalTree {
    pub cliques: Vec<Vec<usize>>, pub order: Vec<usize>, pub parent: Vec<Option<usize>>,
    pub seps: Vec<Vec<(usize, usize)>>, // (loc_in_child, loc_in_parent) for c > 0
    pub bus_owner: Vec<(usize, usize)>, // bus -> (clique_idx, loc)
    pub edge_owner: Vec<Option<(usize, usize, usize)>>, // branch -> (clique_idx, loc_u, loc_v)
    pub sum_k3: usize, pub k_max: usize,
}

fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    if sub.len() > sup.len() { return false; }
    let (mut i, mut j) = (0, 0);
    while i < sub.len() && j < sup.len() {
        if sub[i] == sup[j] { i += 1; j += 1; } else if sub[i] > sup[j] { j += 1; } else { return false; }
    }
    i == sub.len()
}
fn insert_sorted(v: &mut Vec<usize>, x: usize) { if let Err(pos) = v.binary_search(&x) { v.insert(pos, x); } }

fn sorted_union_len(a: &[usize], b: &[usize]) -> usize {
    let (mut i, mut j, mut cnt) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        cnt += 1;
        if a[i] == b[j] { i += 1; j += 1; } else if a[i] < b[j] { i += 1; } else { j += 1; }
    }
    cnt + (a.len() - i) + (b.len() - j)
}

fn merge_sorted_into(dst: &mut Vec<usize>, src: &[usize]) {
    let (mut out, mut i, mut j) = (Vec::with_capacity(dst.len() + src.len()), 0, 0);
    while i < dst.len() && j < src.len() {
        if dst[i] == src[j] { out.push(dst[i]); i += 1; j += 1; }
        else if dst[i] < src[j] { out.push(dst[i]); i += 1; } else { out.push(src[j]); j += 1; }
    }
    out.extend_from_slice(&dst[i..]); out.extend_from_slice(&src[j..]); *dst = out;
}

fn build_prim_tree(cliques: &[Vec<usize>], nb: usize) -> (Vec<usize>, Vec<Option<usize>>, Vec<Vec<usize>>) {
    let (nc, mut bus_to_clqs) = (cliques.len(), vec![Vec::new(); nb]);
    for (ci, clq) in cliques.iter().enumerate() { for &b in clq { bus_to_clqs[b].push(ci); } }
    let (mut in_tree, mut best_w, mut best_p) = (vec![false; nc], vec![0isize; nc], vec![0usize; nc]);
    let (mut order, mut parent, mut ov_cnt, mut touched) = (Vec::with_capacity(nc), vec![None; nc], vec![0usize; nc], Vec::new());
    for _ in 0..nc {
        let next = if order.is_empty() { 0 } else {
            let (mut pick, mut max_w) = (usize::MAX, -1isize);
            for c in 0..nc { if !in_tree[c] && best_w[c] > max_w { max_w = best_w[c]; pick = c; } }
            if pick == usize::MAX { (0..nc).find(|&c| !in_tree[c]).unwrap() } else { pick }
        };
        in_tree[next] = true;
        if !order.is_empty() && best_w[next] > 0 { parent[next] = Some(best_p[next]); }
        order.push(next); touched.clear();
        for &b in &cliques[next] {
            for &other in &bus_to_clqs[b] {
                if !in_tree[other] { if ov_cnt[other] == 0 { touched.push(other); } ov_cnt[other] += 1; }
            }
        }
        for &other in &touched {
            let w = ov_cnt[other] as isize;
            if w > best_w[other] || (w == best_w[other] && next < best_p[other]) { best_w[other] = w; best_p[other] = next; }
            ov_cnt[other] = 0;
        }
    }
    (order, parent, bus_to_clqs)
}

impl ChordalTree {
    pub fn build(net: &GridNetwork) -> Self {
        let (nb, ne) = (net.buses.len(), net.branches.len());
        if nb <= 32 {
            let edge_owner: Vec<Option<(usize, usize, usize)>> = net.branches.iter()
                .map(|br| (br.status && br.from_idx != br.to_idx).then_some((0, br.from_idx, br.to_idx))).collect();
            return Self { cliques: vec![(0..nb).collect()], order: vec![0], parent: vec![None], seps: vec![Vec::new()], bus_owner: (0..nb).map(|i| (0, i)).collect(), edge_owner, sum_k3: nb * nb * nb, k_max: nb };
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for br in &net.branches {
            if !br.status || br.from_idx == br.to_idx { continue; }
            insert_sorted(&mut adj[br.from_idx], br.to_idx); insert_sorted(&mut adj[br.to_idx], br.from_idx);
        }
        let (mut elim, mut raw_cliques) = (vec![false; nb], Vec::with_capacity(nb));
        for _ in 0..nb {
            let (mut best_v, mut best_d) = (usize::MAX, usize::MAX);
            for i in 0..nb { if !elim[i] && adj[i].len() < best_d { best_d = adj[i].len(); best_v = i; if best_d == 0 { break; } } }
            if best_v == usize::MAX { break; }
            elim[best_v] = true;
            let nbrs = std::mem::take(&mut adj[best_v]);
            let mut clq = Vec::with_capacity(nbrs.len() + 1);
            clq.push(best_v); clq.extend_from_slice(&nbrs); clq.sort_unstable(); raw_cliques.push(clq);
            for &u in &nbrs { if let Ok(pos) = adj[u].binary_search(&best_v) { adj[u].remove(pos); } }
            for a in 0..nbrs.len() { let u = nbrs[a]; for &w in &nbrs[a + 1..] { insert_sorted(&mut adj[u], w); insert_sorted(&mut adj[w], u); } }
        }
        raw_cliques.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let (mut cliques, mut b2c): (Vec<Vec<usize>>, Vec<Vec<usize>>) = (Vec::new(), vec![Vec::new(); nb]);
        for clq in raw_cliques {
            if b2c[clq[0]].iter().any(|&ci| is_sorted_subset(&clq, &cliques[ci])) { continue; }
            let ci = cliques.len(); for &b in &clq { b2c[b].push(ci); } cliques.push(clq);
        }
        let ((order0, parent0, _), k_merge) = (build_prim_tree(&cliques, nb), if nb <= 150 { 16 } else if nb <= 400 { 12 } else { 8 });
        for &c in order0.iter().rev() {
            if let Some(p) = parent0[c] {
                if !cliques[c].is_empty() && sorted_union_len(&cliques[c], &cliques[p]) <= k_merge {
                    let child = std::mem::take(&mut cliques[c]); merge_sorted_into(&mut cliques[p], &child);
                }
            }
        }
        cliques.retain(|c| !c.is_empty());
        let (order, parent, bus_to_clqs) = build_prim_tree(&cliques, nb);
        let mut seps = vec![Vec::new(); cliques.len()];
        for c in 0..cliques.len() {
            if let Some(p) = parent[c] {
                let (mut i, mut j) = (0, 0);
                while i < cliques[c].len() && j < cliques[p].len() {
                    if cliques[c][i] == cliques[p][j] { seps[c].push((i, j)); i += 1; j += 1; }
                    else if cliques[c][i] < cliques[p][j] { i += 1; } else { j += 1; }
                }
            }
        }
        let bus_owner = (0..nb).map(|i| { let ci = bus_to_clqs[i][0]; (ci, cliques[ci].binary_search(&i).unwrap()) }).collect();
        let mut edge_owner = vec![None; ne];
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status || br.from_idx == br.to_idx { continue; }
            for &ci in &bus_to_clqs[br.from_idx] {
                if let Ok(lv) = cliques[ci].binary_search(&br.to_idx) { edge_owner[e] = Some((ci, cliques[ci].binary_search(&br.from_idx).unwrap(), lv)); break; }
            }
        }
        let (sum_k3, k_max) = (cliques.iter().map(|c| c.len().pow(3)).sum(), cliques.iter().map(|c| c.len()).max().unwrap_or(0));
        Self { cliques, order, parent, seps, bus_owner, edge_owner, sum_k3, k_max }
    }
}
