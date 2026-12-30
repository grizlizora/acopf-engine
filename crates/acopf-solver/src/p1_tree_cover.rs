use acopf_core::GridNetwork;

/// Bucketed O(T |E| alpha(N)) spanning-tree cover for TRW-SOCP dual decomposition.
#[derive(Debug, Clone)]
pub struct TrwTreeCover {
    pub trees: Vec<Vec<usize>>, // branch indices per spanning forest
    pub edge_prob: Vec<f64>,    // rho_e = appearance_count(e) / n_trees
    pub n_trees: usize,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self { Self { parent: (0..n).collect(), rank: vec![0; n] } }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb { return false; }
        if self.rank[ra] < self.rank[rb] { self.parent[ra] = rb; }
        else if self.rank[ra] > self.rank[rb] { self.parent[rb] = ra; }
        else { self.parent[rb] = ra; self.rank[ra] += 1; }
        true
    }
}

/// Packs `T <= max_trees` edge-diverse spanning forests covering every active non-loop branch
/// in O(T |E| alpha(N)) using exact integer-count buckets (zero sorting!).
pub fn build_trw_tree_cover(net: &GridNetwork, max_trees: usize) -> TrwTreeCover {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let max_t = max_trees.clamp(1, 16);
    let mut counts = vec![0usize; ne];
    let active: Vec<usize> = net.branches.iter().enumerate()
        .filter(|(_, b)| b.status && b.from_idx != b.to_idx)
        .map(|(e, _)| e)
        .collect();
    if active.is_empty() || nb == 0 {
        return TrwTreeCover { trees: Vec::new(), edge_prob: vec![0.0; ne], n_trees: 0 };
    }

    let mut trees = Vec::with_capacity(max_t);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_t + 1];

    for t in 0..max_t {
        for b in &mut buckets[..=t] { b.clear(); }
        for &e in &active { buckets[counts[e].min(t)].push(e); }

        let mut uf = UnionFind::new(nb);
        let mut tree = Vec::with_capacity(nb.saturating_sub(1));
        for bucket in &buckets[..=t] {
            for &e in bucket {
                let br = &net.branches[e];
                if uf.union(br.from_idx, br.to_idx) {
                    tree.push(e);
                    counts[e] += 1;
                    if tree.len() + 1 >= nb { break; }
                }
            }
            if tree.len() + 1 >= nb { break; }
        }
        trees.push(tree);
        if active.iter().all(|&e| counts[e] > 0) && t + 1 >= 2 { break; }
    }

    let n_trees = trees.len().max(1);
    let inv_t = 1.0 / (n_trees as f64);
    let edge_prob: Vec<f64> = counts.iter().map(|&c| (c as f64) * inv_t).collect();
    TrwTreeCover { trees, edge_prob, n_trees }
}
