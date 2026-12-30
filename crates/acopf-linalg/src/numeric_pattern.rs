use crate::equilibration::{pow2_scale, Pow2Scaling};
use crate::ordering_utils::compute_pattern_hash;
use crate::sparse::SymCscMatrix;
use crate::sqd_solve::ldl_symbolic;
use rayon::prelude::*;

/// Reusable O(n + nnz) permutation & Ruiz-scatter pattern for repeated numeric SQD solves (`#12` / `#14`).
#[derive(Debug, Clone)]
pub struct NumericPattern {
    pub n: usize,
    pub pattern_hash: u64,
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub ap_col_ptr: Vec<usize>,
    pub ap_row_idx: Vec<usize>,
    pub gather_map: Vec<u32>,
    pub orig_row_exp_idx: Vec<u32>,
    pub orig_col_exp_idx: Vec<u32>,
    pub diag_pos: Vec<u32>,
    pub parent: Vec<usize>,
    pub l_p: Vec<usize>,
}

impl NumericPattern {
    /// Builds `NumericPattern` in O(n + nnz) via 2-pass bucket permutation with hoisted `col_tmp` (`#12`).
    pub fn from_csc(a: &SymCscMatrix, perm: Vec<usize>) -> Self {
        let n = a.n;
        let pattern_hash = if a.pattern_hash != 0 { a.pattern_hash } else { compute_pattern_hash(&a.col_ptr, &a.row_idx) };
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() { inv_perm[old_i] = new_i; }

        let mut counts = vec![0usize; n];
        for j in 0..n {
            let nj = inv_perm[j];
            for p in a.col_ptr[j]..a.col_ptr[j + 1] { counts[inv_perm[a.row_idx[p]].max(nj)] += 1; }
        }
        let mut ap_col_ptr = vec![0usize; n + 1];
        for c in 0..n { ap_col_ptr[c + 1] = ap_col_ptr[c] + counts[c]; }
        let nnz = ap_col_ptr[n];
        let (mut ap_row_idx, mut gather_map) = (vec![0usize; nnz], vec![0u32; nnz]);
        let (mut orig_row_exp_idx, mut orig_col_exp_idx) = (vec![0u32; nnz], vec![0u32; nnz]);
        let mut cur = ap_col_ptr[..n].to_vec();

        for j in 0..n {
            let nj = inv_perm[j];
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let (i, ni) = (a.row_idx[p], inv_perm[a.row_idx[p]]);
                let (r, c) = if ni <= nj { (ni, nj) } else { (nj, ni) };
                let dst = cur[c];
                ap_row_idx[dst] = r; gather_map[dst] = p as u32;
                orig_row_exp_idx[dst] = i as u32; orig_col_exp_idx[dst] = j as u32;
                cur[c] += 1;
            }
        }
        // Hoisted scratch buffers eliminate 5×n heap allocations during per-column row sort (`#12`).
        let mut diag_pos = vec![u32::MAX; n];
        let mut col_tmp: Vec<(usize, u32, u32, u32)> = Vec::with_capacity(64);
        for c in 0..n {
            let (lo, hi) = (ap_col_ptr[c], ap_col_ptr[c + 1]);
            if hi - lo > 1 {
                col_tmp.clear();
                for k in lo..hi { col_tmp.push((ap_row_idx[k], gather_map[k], orig_row_exp_idx[k], orig_col_exp_idx[k])); }
                col_tmp.sort_unstable_by_key(|t| t.0);
                for (off, &(r, g, re, ce)) in col_tmp.iter().enumerate() {
                    let k = lo + off;
                    ap_row_idx[k] = r; gather_map[k] = g; orig_row_exp_idx[k] = re; orig_col_exp_idx[k] = ce;
                }
            }
            for p in lo..hi { if ap_row_idx[p] == c { diag_pos[c] = p as u32; break; } }
        }
        let dummy = SymCscMatrix {
            n, col_ptr: ap_col_ptr.clone(), row_idx: ap_row_idx.clone(), values: Vec::new(), pattern_hash,
        };
        let (parent, l_p) = ldl_symbolic(&dummy);
        Self {
            n, pattern_hash, perm, inv_perm, ap_col_ptr, ap_row_idx,
            gather_map, orig_row_exp_idx, orig_col_exp_idx, diag_pos, parent, l_p,
        }
    }

    /// Fused 0-ULP Power-of-2 Ruiz scatter + symmetric permutation directly into `ap_vals_out` (parallel for large `nnz`, `#14`).
    pub fn scatter_scaled_pow2_into(&self, a_vals: &[f64], scaling: &Pow2Scaling, ap_vals_out: &mut [f64]) {
        let exps = &scaling.exponents;
        let nnz = self.gather_map.len();
        if nnz >= 131_072 && rayon::current_num_threads() > 1 {
            let chunk = (nnz / (4 * rayon::current_num_threads())).max(8192);
            ap_vals_out[..nnz].par_chunks_mut(chunk).enumerate().for_each(|(blk, out)| {
                let base = blk * chunk;
                for (off, dst) in out.iter_mut().enumerate() {
                    let k = base + off;
                    let src = self.gather_map[k] as usize;
                    let e = exps[self.orig_row_exp_idx[k] as usize] + exps[self.orig_col_exp_idx[k] as usize];
                    *dst = pow2_scale(a_vals[src], e);
                }
            });
            return;
        }
        for k in 0..nnz {
            let src = self.gather_map[k] as usize;
            let e = exps[self.orig_row_exp_idx[k] as usize] + exps[self.orig_col_exp_idx[k] as usize];
            ap_vals_out[k] = pow2_scale(a_vals[src], e);
        }
    }

    /// Scatters unscaled values into `ap_vals_out` using `gather_map` (0 heap allocations).
    pub fn scatter_unscaled_into(&self, a_vals: &[f64], ap_vals_out: &mut [f64]) {
        for (k, &src) in self.gather_map.iter().enumerate() { ap_vals_out[k] = a_vals[src as usize]; }
    }

    /// O(n) in-place diagonal patch on already-scattered permuted values.
    pub fn add_diag_in_place(&self, ap_vals: &mut [f64], diag_delta: &[f64], scaling: &Pow2Scaling) {
        let exps = &scaling.exponents;
        for (new_c, &old_i) in self.perm.iter().enumerate() {
            let delta = diag_delta[old_i];
            if delta != 0.0 {
                let pos = self.diag_pos[new_c];
                if pos != u32::MAX { ap_vals[pos as usize] += pow2_scale(delta, 2 * exps[old_i]); }
            }
        }
    }
}
