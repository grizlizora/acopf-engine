use crate::gmres_ws::FactorBounds;
use crate::numeric_pattern::NumericPattern;
use crate::ordering::compute_fill_reducing_perm;
use crate::sparse::SymCscMatrix;
use crate::sqd_etree_tasks::{build_etree_task_tree, EtreeTaskNode, SqdSepScratch};
use crate::sqd_supernode::{build_amalgamated_supernodes, SupernodeInfo};

/// Immutable one-time symbolic SQD factorization structure with compact `u32` indices,
/// precomputed `l_loc_end`, `fwd_spill_len`, amalgamated supernodes & deterministic task tree (`#02`/`WP-D`).
#[derive(Debug, Clone)]
pub struct SqdSymbolic {
    pub n: usize, pub pattern_hash: u64, pub pattern: NumericPattern, pub perm: Vec<usize>, pub inv_perm: Vec<usize>,
    pub parent: Vec<usize>, pub l_p: Vec<usize>, pub l_i_u32: Vec<u32>, pub l_loc_end: Vec<u32>,
    pub fwd_spill_len: usize, pub snodes: SupernodeInfo, pub task_tree: EtreeTaskNode,
    pub leaf_count: usize, pub work_total: u64, pub work_crit: u64,
}

/// Zero-allocation reusable workspace for repeated numeric SQD factorizations & solves.
#[derive(Debug, Clone)]
pub struct SqdWorkspace {
    pub ap_vals: Vec<f64>,
    pub l_x: Vec<f64>,
    pub d: Vec<f64>,
    pub inv_d: Vec<f64>,
    pub y: Vec<f64>,
    pub y4: Vec<[f64; 4]>,
    pub pat: Vec<usize>,
    pub flag: Vec<usize>,
    pub flag_epoch: usize,
    pub l_cur: Vec<usize>,
    pub solve_buf: Vec<f64>,
    pub sep_bufs: Vec<SqdSepScratch>,
    pub bounds: FactorBounds,
    pub dirty: bool,
}

impl SqdWorkspace {
    pub fn new(sym: &SqdSymbolic) -> Self {
        let (n, nnz_l) = (sym.n, sym.l_p[sym.n]);
        Self {
            ap_vals: vec![0.0; sym.pattern.ap_row_idx.len()],
            l_x: vec![0.0; nnz_l], d: vec![0.0; n], inv_d: Vec::new(),
            y: vec![0.0; n], y4: vec![[0.0; 4]; n], pat: vec![0; n], flag: vec![0; n],
            flag_epoch: 0, l_cur: sym.l_p[..n].to_vec(), solve_buf: vec![0.0; n + sym.fwd_spill_len],
            sep_bufs: vec![SqdSepScratch::default(); sym.task_tree.branch_count()],
            bounds: FactorBounds::default(), dirty: false,
        }
    }

    pub fn ensure_for(&mut self, sym: &SqdSymbolic) {
        let (n, nnz_ap, nnz_l) = (sym.n, sym.pattern.ap_row_idx.len(), sym.l_p[sym.n]);
        if self.ap_vals.len() != nnz_ap { self.ap_vals.resize(nnz_ap, 0.0); }
        if self.l_x.len() != nnz_l { self.l_x.resize(nnz_l, 0.0); }
        if self.d.len() != n {
            self.d.resize(n, 0.0); self.inv_d.clear();
            self.y.resize(n, 0.0); self.y.fill(0.0); self.y4.resize(n, [0.0; 4]); self.y4.fill([0.0; 4]);
            self.pat.resize(n, 0); self.flag.resize(n, 0); self.flag.fill(0); self.flag_epoch = 0; self.dirty = false;
        } else if self.dirty {
            self.y.fill(0.0); self.y4.fill([0.0; 4]); self.flag.fill(0); self.flag_epoch = 0; self.dirty = false;
        }
        if self.solve_buf.len() < n + sym.fwd_spill_len { self.solve_buf.resize(n + sym.fwd_spill_len, 0.0); }
        if self.l_cur.len() != n { self.l_cur.resize(n, 0); }
        let nb = sym.task_tree.branch_count();
        if self.sep_bufs.len() != nb { self.sep_bufs.resize_with(nb, SqdSepScratch::default); }
    }
}

fn precompute_solve_meta(node: &EtreeTaskNode, l_p: &[usize], l_i: &[u32], l_loc_end: &mut [u32], anc_len: usize, depth: usize) -> usize {
    match node {
        EtreeTaskNode::Leaf { start, end, .. } => {
            for j in *start..*end { l_loc_end[j] = l_i[l_p[j]..l_p[j + 1]].partition_point(|&r| (r as usize) < *end) as u32; }
            0
        }
        EtreeTaskNode::Branch { left, right, sep_start, sep_end, .. } => {
            if depth >= 3 {
                let s = left.range().0;
                for j in s..*sep_end { l_loc_end[j] = l_i[l_p[j]..l_p[j + 1]].partition_point(|&r| (r as usize) < *sep_end) as u32; }
                return 0;
            }
            let m_sep = *sep_end - *sep_start;
            let need = anc_len + m_sep;
            let sl = precompute_solve_meta(left, l_p, l_i, l_loc_end, need, depth + 1);
            let sr = precompute_solve_meta(right, l_p, l_i, l_loc_end, need, depth + 1);
            for j in *sep_start..*sep_end { l_loc_end[j] = l_i[l_p[j]..l_p[j + 1]].partition_point(|&r| (r as usize) < *sep_end) as u32; }
            2 * need + sl + sr
        }
    }
}

impl SqdSymbolic {
    pub fn analyze(a: &SymCscMatrix) -> Self { Self::analyze_with_perm(a, compute_fill_reducing_perm(a)) }

    pub fn analyze_with_perm(a: &SymCscMatrix, perm: Vec<usize>) -> Self {
        let pat = NumericPattern::from_csc(a, perm);
        let (n, nnz_l, l_p_raw) = (pat.n, pat.l_p[pat.n], pat.l_p.clone());
        let (mut l_i_raw, mut l_cur, mut flag) = (vec![0u32; nnz_l], l_p_raw[..n].to_vec(), vec![usize::MAX; n]);
        for k in 0..n {
            flag[k] = k; let k_u32 = k as u32;
            for p in pat.ap_col_ptr[k]..pat.ap_col_ptr[k + 1] {
                let mut i = pat.ap_row_idx[p];
                while i < k && flag[i] != k {
                    l_i_raw[l_cur[i]] = k_u32; l_cur[i] += 1; flag[i] = k; i = pat.parent[i];
                    if i == usize::MAX { break; }
                }
            }
        }
        let (task_tree_pre, _) = build_etree_task_tree(&pat.parent, &l_p_raw, &l_i_raw);
        let mut sep_bounds = Vec::new();
        task_tree_pre.collect_sep_bounds(&mut sep_bounds);
        let (l_p, l_i_u32, snodes) = build_amalgamated_supernodes(&pat.parent, &l_p_raw, &l_i_raw, &sep_bounds);
        let (task_tree, work_total) = if l_i_u32.len() == l_i_raw.len() {
            let wt: u64 = (0..n).map(|j| { let len = (l_p[j + 1] - l_p[j]) as u64; len.saturating_mul(len).max(1) }).sum();
            (task_tree_pre, wt)
        } else { build_etree_task_tree(&pat.parent, &l_p, &l_i_u32) };
        let mut l_loc_end = vec![0u32; n];
        let fwd_spill_len = precompute_solve_meta(&task_tree, &l_p, &l_i_u32, &mut l_loc_end, 0, 0);
        let (leaf_count, work_crit) = (task_tree.leaf_count(), task_tree.work_crit());
        Self {
            n, pattern_hash: pat.pattern_hash, perm: pat.perm.clone(), inv_perm: pat.inv_perm.clone(),
            parent: pat.parent.clone(), l_p, l_i_u32, l_loc_end, fwd_spill_len, snodes, task_tree,
            leaf_count, work_total, work_crit, pattern: pat,
        }
    }

    pub fn nnz_l(&self) -> usize { self.l_p[self.n] }
}
