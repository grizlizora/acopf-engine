/// Fundamental & Ashcraft-Grimes amalgamated supernode partition for 4×4 SIMD `LDL^T` (`#02`).
#[derive(Debug, Clone, Default)]
pub struct SupernodeInfo {
    /// Column range `[snode_ptr[s], snode_ptr[s+1])` for each supernode `s`.
    pub snode_ptr: Vec<usize>,
    /// Supernode id `snode_of[c]` for every column `c in 0..n`.
    pub snode_of: Vec<usize>,
}

impl SupernodeInfo {
    pub fn n_snodes(&self) -> usize { self.snode_ptr.len().saturating_sub(1) }
}

/// Builds exact fundamental supernodes over compact `l_i_u32` indices.
pub fn build_fundamental_supernodes(parent: &[usize], l_p: &[usize], l_i: &[u32]) -> SupernodeInfo {
    let n = parent.len();
    if n == 0 { return SupernodeInfo::default(); }
    let mut snode_ptr = Vec::with_capacity(n / 2 + 2);
    snode_ptr.push(0);
    for j in 0..n {
        let len_j = l_p[j + 1] - l_p[j];
        let merge_next = j + 1 < n
            && parent[j] == j + 1
            && len_j == (l_p[j + 2] - l_p[j + 1]) + 1
            && (l_i[l_p[j]] as usize) == j + 1;
        if !merge_next { snode_ptr.push(j + 1); }
    }
    build_info_from_ptrs(snode_ptr, n)
}

/// Ashcraft-Grimes backward child-parent supernode amalgamation with a `12.5%` global fill cap (`#02`),
/// splitting at `sep_bounds` so supernodes never cross parallel etree/separator boundaries.
/// Returns `(amalgamated_l_p, amalgamated_l_i_u32, SupernodeInfo)`.
pub fn build_amalgamated_supernodes(
    parent: &[usize], l_p: &[usize], l_i: &[u32], sep_bounds: &[usize],
) -> (Vec<usize>, Vec<u32>, SupernodeInfo) {
    let n = parent.len();
    if n == 0 { return (l_p.to_vec(), l_i.to_vec(), SupernodeInfo::default()); }
    let mut is_bound = vec![false; n + 1];
    is_bound[0] = true; is_bound[n] = true;
    for &b in sep_bounds { if b <= n { is_bound[b] = true; } }

    // 1. Fundamental supernodes split at separator boundaries.
    let mut starts: Vec<(usize, usize)> = Vec::with_capacity(n / 2 + 1);
    let mut s0 = 0usize;
    for j in 0..n {
        let len_j = l_p[j + 1] - l_p[j];
        let merge_next = j + 1 < n
            && !is_bound[j + 1]
            && parent[j] == j + 1
            && len_j == (l_p[j + 2] - l_p[j + 1]) + 1
            && (l_i[l_p[j]] as usize) == j + 1;
        if !merge_next { starts.push((s0, j + 1)); s0 = j + 1; }
    }

    // 2. Backward Ashcraft-Grimes amalgamation within `12.5%` global fill budget (`nnz_l / 8`).
    let orig_nnz = l_p[n];
    let max_extra = orig_nnz / 8;
    let mut extra_used = 0usize;
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(starts.len());
    let mut i = starts.len();
    while i > 0 {
        i -= 1;
        let (mut lo, hi) = starts[i];
        let hi_len = l_p[hi] - l_p[hi - 1];
        while i > 0 {
            let (plo, phi) = starts[i - 1];
            if phi != lo || is_bound[lo] || parent[phi - 1] != lo { break; }
            let pw = phi - plo;
            let req_top = hi_len + (hi - lo);
            let cur_top = l_p[phi] - l_p[phi - 1];
            if cur_top > req_top { break; }
            // Verify every row of child supernode is contained in parent's pattern + internal [lo..hi)
            let p_rows = &l_i[l_p[hi - 1]..l_p[hi]];
            let c_rows = &l_i[l_p[phi - 1]..l_p[phi]];
            let contained = c_rows.iter().all(|&r| {
                let ru = r as usize;
                (ru >= lo && ru < hi) || p_rows.binary_search(&r).is_ok()
            });
            if !contained { break; }
            let extra = (req_top - cur_top) * pw;
            if extra > 32 * pw || extra_used + extra > max_extra { break; }
            extra_used += extra;
            lo = plo;
            i -= 1;
        }
        merged.push((lo, hi));
    }
    merged.reverse();

    if extra_used == 0 {
        let mut ptr = Vec::with_capacity(merged.len() + 1);
        ptr.push(0);
        for &(_, hi) in &merged { ptr.push(hi); }
        return (l_p.to_vec(), l_i.to_vec(), build_info_from_ptrs(ptr, n));
    }

    // 3. Rebuild compact `(new_l_p, new_l_i)` with exact nested row indices per amalgamated supernode.
    let mut new_l_p = vec![0usize; n + 1];
    let mut new_l_i = Vec::with_capacity(orig_nnz + extra_used);
    let mut snode_ptr = Vec::with_capacity(merged.len() + 1);
    snode_ptr.push(0);
    for &(lo, hi) in &merged {
        snode_ptr.push(hi);
        let tail = &l_i[l_p[hi - 1]..l_p[hi]];
        for c in lo..hi {
            for r in (c + 1)..hi { new_l_i.push(r as u32); }
            new_l_i.extend_from_slice(tail);
            new_l_p[c + 1] = new_l_i.len();
        }
    }
    (new_l_p, new_l_i, build_info_from_ptrs(snode_ptr, n))
}

/// Splits existing supernode pointers at separator boundaries if needed.
pub fn split_supernodes_at_seps(info: &SupernodeInfo, sep_bounds: &[usize]) -> SupernodeInfo {
    let n = info.snode_of.len();
    if n == 0 { return SupernodeInfo::default(); }
    let mut pts = info.snode_ptr.clone();
    for &b in sep_bounds { if b > 0 && b < n { pts.push(b); } }
    pts.sort_unstable(); pts.dedup();
    build_info_from_ptrs(pts, n)
}

fn build_info_from_ptrs(snode_ptr: Vec<usize>, n: usize) -> SupernodeInfo {
    let mut snode_of = vec![0usize; n];
    for s in 0..snode_ptr.len().saturating_sub(1) {
        for c in snode_ptr[s]..snode_ptr[s + 1] { snode_of[c] = s; }
    }
    SupernodeInfo { snode_ptr, snode_of }
}
