pub use crate::triplet::TripletBuilder;
use rayon::prelude::*;

/// Upper-triangular symmetric Compressed Sparse Column (CSC) matrix (`row <= col`).
#[derive(Debug, Clone)]
pub struct SymCscMatrix { pub n: usize, pub col_ptr: Vec<usize>, pub row_idx: Vec<usize>, pub values: Vec<f64>, pub pattern_hash: u64 }
#[inline]
pub fn parallel_spmv_nnz_threshold() -> usize { if rayon::current_num_threads() <= 1 { usize::MAX } else { 24_576 } }

impl SymCscMatrix {
    pub fn nnz(&self) -> usize { self.values.len() }

    pub fn diag_slots(&self) -> Vec<usize> {
        let mut slots = vec![usize::MAX; self.n];
        for j in 0..self.n {
            let (lo, hi) = (self.col_ptr[j], self.col_ptr[j + 1]);
            if hi > lo && self.row_idx[hi - 1] == j { slots[j] = hi - 1; }
            else { for p in lo..hi { if self.row_idx[p] == j { slots[j] = p; break; } } }
        }
        slots
    }

    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..self.n {
            let (xj, mut sum_j) = (x[j], 0.0);
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let (i, v) = (self.row_idx[p], self.values[p]);
                y[i] += v * xj;
                if i != j { sum_j += v * x[i]; }
            }
            y[j] += sum_j;
        }
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> { let mut y = vec![0.0; self.n]; self.matvec_into(x, &mut y); y }
    pub fn row_inf_norms(&self) -> Vec<f64> {
        let mut norms = vec![0.0f64; self.n];
        for j in 0..self.n {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let (i, a) = (self.row_idx[p], self.values[p].abs());
                norms[i] = nan_max(norms[i], a);
                if i != j { norms[j] = nan_max(norms[j], a); }
            }
        }
        norms
    }
    pub fn inf_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.n];
        for j in 0..self.n {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let (i, a) = (self.row_idx[p], self.values[p].abs());
                row_sums[i] += a; if i != j { row_sums[j] += a; }
            }
        }
        row_sums.into_iter().fold(0.0, nan_max)
    }
}

#[inline]
pub fn nan_max(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) } }

pub fn norm_inf(v: &[f64]) -> f64 {
    let (mut m0, mut m1, mut m2, mut m3, mut i, n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, v.len());
    while i + 4 <= n {
        m0 = nan_max(m0, v[i].abs()); m1 = nan_max(m1, v[i + 1].abs()); m2 = nan_max(m2, v[i + 2].abs()); m3 = nan_max(m3, v[i + 3].abs());
        i += 4;
    }
    while i < n { m0 = nan_max(m0, v[i].abs()); i += 1; }
    nan_max(nan_max(m0, m1), nan_max(m2, m3))
}

/// Cached full symmetric CSR view with contiguous `values_csr` for streaming parallel SpMV (`#13` / `#14`).
#[derive(Debug, Clone)]
pub struct SymCsrView { pub n: usize, pub row_ptr: Vec<usize>, pub col_idx: Vec<u32>, pub val_slot: Vec<u32>, pub values_csr: Vec<f64> }
impl SymCsrView {
    pub fn from_sym_csc(a: &SymCscMatrix) -> Self {
        let (n, mut deg) = (a.n, vec![0usize; a.n]);
        for j in 0..n { for p in a.col_ptr[j]..a.col_ptr[j + 1] { let i = a.row_idx[p]; deg[i] += 1; if i != j { deg[j] += 1; } } }
        let mut row_ptr = vec![0usize; n + 1];
        for i in 0..n { row_ptr[i + 1] = row_ptr[i] + deg[i]; }
        let nnz_full = row_ptr[n];
        let (mut col_idx, mut val_slot, mut cur) = (vec![0u32; nnz_full], vec![0u32; nnz_full], row_ptr[..n].to_vec());
        for j in 0..n { for p in a.col_ptr[j]..a.col_ptr[j + 1] { let i = a.row_idx[p]; if i < j { let q = cur[j]; col_idx[q] = i as u32; val_slot[q] = p as u32; cur[j] = q + 1; } } }
        for j in 0..n { for p in a.col_ptr[j]..a.col_ptr[j + 1] { let i = a.row_idx[p]; let q = cur[i]; col_idx[q] = j as u32; val_slot[q] = p as u32; cur[i] = q + 1; } }
        let mut view = Self { n, row_ptr, col_idx, val_slot, values_csr: vec![0.0; nnz_full] };
        view.sync_values(&a.values); view
    }

    /// Syncs contiguous `values_csr` from upper-tri `a_vals` once per GMRES solve (`#13`).
    pub fn sync_values(&mut self, a_vals: &[f64]) {
        let len = self.val_slot.len();
        if self.values_csr.len() != len { self.values_csr.resize(len, 0.0); }
        if len >= 131_072 && rayon::current_num_threads() > 1 {
            let chunk = (len / (4 * rayon::current_num_threads())).max(8192);
            self.values_csr.par_chunks_mut(chunk).zip(self.val_slot.par_chunks(chunk)).for_each(|(dst, slots)| {
                for (d, &s) in dst.iter_mut().zip(slots) { *d = a_vals[s as usize]; }
            });
        } else {
            for (d, &s) in self.values_csr.iter_mut().zip(&self.val_slot) { *d = a_vals[s as usize]; }
        }
    }

    /// Streaming parallel SpMV over contiguous `values_csr` (zero indirect `a_vals` gather).
    pub fn matvec_cached_par_into(&self, x: &[f64], y: &mut [f64]) {
        let chunk = (self.n / (4 * rayon::current_num_threads().max(1))).max(64);
        y.par_chunks_mut(chunk).enumerate().for_each(|(blk, ch)| {
            let base = blk * chunk;
            for (k, out) in ch.iter_mut().enumerate() {
                let i = base + k;
                let (lo, hi) = (self.row_ptr[i], self.row_ptr[i + 1]);
                let mut s = 0.0;
                for (&v, &c) in self.values_csr[lo..hi].iter().zip(&self.col_idx[lo..hi]) { s += v * x[c as usize]; }
                *out = s;
            }
        });
    }

    pub fn matvec_par_into(&self, a_vals: &[f64], x: &[f64], y: &mut [f64]) {
        let chunk = (self.n / (4 * rayon::current_num_threads().max(1))).max(64);
        y.par_chunks_mut(chunk).enumerate().for_each(|(blk, ch)| {
            let base = blk * chunk;
            for (k, out) in ch.iter_mut().enumerate() {
                let i = base + k;
                let mut s = 0.0;
                for p in self.row_ptr[i]..self.row_ptr[i + 1] { s += a_vals[self.val_slot[p] as usize] * x[self.col_idx[p] as usize]; }
                *out = s;
            }
        });
    }
}
