use crate::sparse::SymCscMatrix;

/// Fast O(n + nnz) 2-pass bucket symmetric permutation `P^T A P` (`perm[new] = old`).
pub fn permute_sym_csc(a: &SymCscMatrix, perm: &[usize]) -> SymCscMatrix {
    let n = a.n;
    let mut inv_perm = vec![0usize; n];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }
    let mut counts = vec![0usize; n];
    for j in 0..n {
        let nj = inv_perm[j];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let ni = inv_perm[a.row_idx[p]];
            let col = ni.max(nj);
            counts[col] += 1;
        }
    }
    let mut col_ptr = vec![0usize; n + 1];
    for c in 0..n {
        col_ptr[c + 1] = col_ptr[c] + counts[c];
    }
    let nnz = col_ptr[n];
    let mut row_idx = vec![0usize; nnz];
    let mut values = vec![0.0f64; nnz];
    let mut cur = col_ptr[..n].to_vec();
    for j in 0..n {
        let nj = inv_perm[j];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let ni = inv_perm[a.row_idx[p]];
            let (r, c) = if ni <= nj { (ni, nj) } else { (nj, ni) };
            let pos = cur[c];
            row_idx[pos] = r;
            values[pos] = a.values[p];
            cur[c] += 1;
        }
    }
    // Sort each column by row_idx (small degree -> fast insertion/sort)
    for c in 0..n {
        let (lo, hi) = (col_ptr[c], col_ptr[c + 1]);
        if hi - lo > 1 {
            let mut pairs: Vec<(usize, f64)> = (lo..hi).map(|p| (row_idx[p], values[p])).collect();
            pairs.sort_unstable_by_key(|&(r, _)| r);
            for (k, (r, v)) in pairs.into_iter().enumerate() {
                row_idx[lo + k] = r;
                values[lo + k] = v;
            }
        }
    }
    let pattern_hash = compute_pattern_hash(&col_ptr, &row_idx);
    SymCscMatrix { n, col_ptr, row_idx, values, pattern_hash }
}

/// Builds symmetric off-diagonal adjacency CSR `(row_ptr, col_idx)` from upper-triangular `SymCscMatrix`.
pub fn build_adj_csr(a: &SymCscMatrix) -> (Vec<usize>, Vec<usize>) {
    let n = a.n;
    let mut deg = vec![0usize; n];
    for j in 0..n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            if i != j { deg[i] += 1; deg[j] += 1; }
        }
    }
    let mut ptr = vec![0usize; n + 1];
    for i in 0..n { ptr[i + 1] = ptr[i] + deg[i]; }
    let mut nbrs = vec![0usize; ptr[n]];
    let mut cur = ptr[..n].to_vec();
    for j in 0..n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            if i != j {
                nbrs[cur[i]] = j; cur[i] += 1;
                nbrs[cur[j]] = i; cur[j] += 1;
            }
        }
    }
    (ptr, nbrs)
}

/// Deterministic postorder traversal of an elimination tree (tie-break by node index).
pub fn etree_postorder(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut head = vec![usize::MAX; n];
    let mut next = vec![usize::MAX; n];
    for j in (0..n).rev() {
        let p = parent[j];
        if p < n { next[j] = head[p]; head[p] = j; }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    for root in 0..n {
        if parent[root] < n { continue; }
        stack.push(root);
        while let Some(&u) = stack.last() {
            if head[u] != usize::MAX {
                let c = head[u]; head[u] = next[c]; stack.push(c);
            } else {
                stack.pop(); post.push(u);
            }
        }
    }
    post
}

/// Deterministic 64-bit structural pattern hash over `(col_ptr, row_idx)`.
pub fn compute_pattern_hash(col_ptr: &[usize], row_idx: &[usize]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (col_ptr.len() as u64);
    for &p in col_ptr {
        h ^= p as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &r in row_idx {
        h ^= r as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
