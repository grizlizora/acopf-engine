/// 3-Mode separator execution policy shared between `work_crit` and `sqd_parallel` (`#07` / `#08`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SepMode { DenseParallel, SparseParallel, Serial }

#[inline]
pub fn classify_separator(m_sep: usize, sep_in_nnz: usize) -> SepMode {
    if m_sep == 0 { SepMode::Serial }
    else if m_sep >= 128 && sep_in_nnz.saturating_mul(4) >= m_sep.saturating_sub(1).saturating_mul(m_sep) { SepMode::DenseParallel }
    else if m_sep >= 64 && sep_in_nnz >= 1024 { SepMode::SparseParallel }
    else { SepMode::Serial }
}

/// Recursive binary elimination-tree task tree with precomputed FLOP work, `sep_in_nnz` & `sep_mode`.
#[derive(Debug, Clone)]
pub enum EtreeTaskNode {
    Leaf { start: usize, end: usize, work: u64 },
    Branch {
        left: Box<EtreeTaskNode>, right: Box<EtreeTaskNode>,
        sep_start: usize, sep_end: usize, sep_in_nnz: usize, sep_mode: SepMode, work_crit: u64,
    },
}

impl EtreeTaskNode {
    pub fn range(&self) -> (usize, usize) { match self { Self::Leaf { start, end, .. } => (*start, *end), Self::Branch { left, sep_end, .. } => (left.range().0, *sep_end) } }
    pub fn leaf_count(&self) -> usize { match self { Self::Leaf { .. } => 1, Self::Branch { left, right, .. } => left.leaf_count() + right.leaf_count() } }
    pub fn branch_count(&self) -> usize { match self { Self::Leaf { .. } => 0, Self::Branch { left, right, .. } => 1 + left.branch_count() + right.branch_count() } }
    pub fn work_crit(&self) -> u64 { match self { Self::Leaf { work, .. } => *work, Self::Branch { work_crit, .. } => *work_crit } }
    pub fn collect_sep_bounds(&self, out: &mut Vec<usize>) {
        if let Self::Branch { left, right, sep_start, sep_end, .. } = self {
            out.push(left.range().1); out.push(*sep_start); out.push(*sep_end);
            left.collect_sep_bounds(out); right.collect_sep_bounds(out);
        }
    }
}

/// Flat reusable buffer storing `L_sub z_k = A[sub, k]` sparse outputs per chunk (`#03`).
#[derive(Debug, Clone, Default)]
pub struct SepChunkBuf { pub out_i: Vec<u32>, pub out_z: Vec<f64>, pub out_l: Vec<f64>, pub out_p: Vec<usize> }

/// Reusable zero-allocation scratch for parallel dense & sparse separators (`#03` / `#08`).
#[derive(Debug, Clone, Default)]
pub struct SqdSepScratch {
    pub sub_sep_start: Vec<usize>, pub s_mat: Vec<f64>, pub d_sep: Vec<f64>,
    pub chunks: Vec<SepChunkBuf>, pub t_bufs: Vec<(Vec<f64>, Vec<usize>, Vec<usize>, usize)>,
}

/// Builds a FLOP-balanced recursive binary task tree ranking roots & children by `sub_work` (`#07`).
pub fn build_etree_task_tree(parent: &[usize], l_p: &[usize], l_i: &[u32]) -> (EtreeTaskNode, u64) {
    let n = parent.len();
    let (mut pref_w, mut col_w) = (vec![0u64; n + 1], vec![0u64; n]);
    for j in 0..n {
        let len = (l_p[j + 1] - l_p[j]) as u64;
        col_w[j] = len.saturating_mul(len).max(1);
        pref_w[j + 1] = pref_w[j].saturating_add(col_w[j]);
    }
    let total_w = pref_w[n];
    if n < 64 { return (EtreeTaskNode::Leaf { start: 0, end: n, work: total_w }, total_w); }
    let (mut children, mut sub_size, mut sub_work) = (vec![Vec::<usize>::new(); n], vec![1usize; n], col_w);
    for (i, &p) in parent.iter().enumerate() {
        if p < n { children[p].push(i); sub_size[p] += sub_size[i]; sub_work[p] = sub_work[p].saturating_add(sub_work[i]); }
    }
    const TARGET_PAR: usize = 8;
    let max_depth = 5usize;
    let min_leaf_w = (total_w / 128).max(12_000);
    let tree = build_range(0, n, parent, l_p, l_i, &children, &sub_size, &sub_work, &pref_w, min_leaf_w, max_depth, 0, TARGET_PAR);
    (tree, total_w)
}

#[allow(clippy::too_many_arguments)]
fn build_range(
    start: usize, end: usize, parent: &[usize], l_p: &[usize], l_i: &[u32],
    children: &[Vec<usize>], sub_size: &[usize], sub_work: &[u64], pref_w: &[u64],
    min_leaf_w: u64, max_depth: usize, depth: usize, threads: usize,
) -> EtreeTaskNode {
    let work = pref_w[end] - pref_w[start];
    if end - start < 64 || work < 2 * min_leaf_w || depth >= max_depth { return EtreeTaskNode::Leaf { start, end, work }; }
    let (mut roots, mut pos) = (Vec::new(), end);
    while pos > start {
        let r = pos - 1; let sz = sub_size[r];
        if sz == 0 || r + 1 < sz || r + 1 - sz < start { return EtreeTaskNode::Leaf { start, end, work }; }
        roots.push(r); pos = r + 1 - sz;
    }
    roots.reverse();
    if roots.len() >= 2 {
        let (half_w, mut best_mid, mut best_diff) = (work / 2, 0usize, u64::MAX);
        for &r in &roots[..roots.len() - 1] {
            let mid = r + 1;
            let (lw, rw) = (pref_w[mid] - pref_w[start], pref_w[end] - pref_w[mid]);
            if lw >= min_leaf_w / 2 && rw >= min_leaf_w / 2 && lw.abs_diff(half_w) < best_diff { best_diff = lw.abs_diff(half_w); best_mid = mid; }
        }
        if best_mid != 0 {
            let left = build_range(start, best_mid, parent, l_p, l_i, children, sub_size, sub_work, pref_w, min_leaf_w, max_depth, depth + 1, threads);
            let right = build_range(best_mid, end, parent, l_p, l_i, children, sub_size, sub_work, pref_w, min_leaf_w, max_depth, depth + 1, threads);
            let wc = left.work_crit().max(right.work_crit());
            return EtreeTaskNode::Branch { left: Box::new(left), right: Box::new(right), sep_start: end, sep_end: end, sep_in_nnz: 0, sep_mode: SepMode::Serial, work_crit: wc };
        }
    }
    let Some(mut cur) = roots.iter().max_by_key(|&&r| sub_work[r]).copied() else { return EtreeTaskNode::Leaf { start, end, work }; };
    loop {
        let ch = &children[cur];
        if ch.is_empty() || cur <= start { return EtreeTaskNode::Leaf { start, end, work }; }
        if ch.len() == 1 {
            let c = ch[0];
            if c < start || c + 1 < sub_size[c] || c + 1 - sub_size[c] < start { return EtreeTaskNode::Leaf { start, end, work }; }
            cur = c; continue;
        }
        let (sub_w, mut mid_c, mut diff_c) = (pref_w[cur] - pref_w[start], 0usize, u64::MAX);
        for &c in &ch[..ch.len() - 1] {
            let mid = c + 1;
            if mid <= start || mid >= cur { continue; }
            let (lw, rw) = (pref_w[mid] - pref_w[start], pref_w[cur] - pref_w[mid]);
            if lw >= min_leaf_w / 2 && rw >= min_leaf_w / 2 && lw.abs_diff(sub_w / 2) < diff_c { diff_c = lw.abs_diff(sub_w / 2); mid_c = mid; }
        }
        if mid_c != 0 {
            let left = build_range(start, mid_c, parent, l_p, l_i, children, sub_size, sub_work, pref_w, min_leaf_w, max_depth, depth + 1, threads);
            let right = build_range(mid_c, cur, parent, l_p, l_i, children, sub_size, sub_work, pref_w, min_leaf_w, max_depth, depth + 1, threads);
            let sep_in_nnz: usize = (cur..end).map(|c| l_i[l_p[c]..l_p[c + 1]].partition_point(|&r| r < end as u32)).sum();
            let sep_mode = classify_separator(end - cur, sep_in_nnz);
            let sep_w = pref_w[end] - pref_w[cur];
            let sep_eff = match sep_mode { SepMode::DenseParallel => sep_w / (threads as u64), SepMode::SparseParallel => sep_w / ((threads / 2).max(2) as u64), SepMode::Serial => sep_w };
            let wc = left.work_crit().max(right.work_crit()).saturating_add(sep_eff);
            return EtreeTaskNode::Branch { left: Box::new(left), right: Box::new(right), sep_start: cur, sep_end: end, sep_in_nnz, sep_mode, work_crit: wc };
        }
        let Some(&heavy) = ch.iter().max_by_key(|&&c| sub_work[c]) else { return EtreeTaskNode::Leaf { start, end, work }; };
        if heavy < start || heavy + 1 < sub_size[heavy] || heavy + 1 - sub_size[heavy] < start || sub_work[heavy] < 2 * min_leaf_w { return EtreeTaskNode::Leaf { start, end, work }; }
        cur = heavy;
    }
}
