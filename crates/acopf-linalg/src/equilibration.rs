use crate::sparse::{nan_max, SymCscMatrix, TripletBuilder};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Pow2Scaling {
    pub exponents: Vec<i32>,
    pub iterations: usize,
    pub max_row_norm_after: f64,
}

#[derive(Debug, Clone)]
pub struct OutlierSplit {
    pub smooth: SymCscMatrix,
    pub sparse_outliers: SymCscMatrix,
    pub threshold: f64,
    pub outlier_count: usize,
}

/// Exact 0-ULP power-of-two multiplication (`val * 2^exp`) without mantissa rounding.
#[inline]
pub fn pow2_scale(val: f64, exp: i32) -> f64 {
    if val == 0.0 || !val.is_finite() || exp == 0 { return val; }
    let factor = f64::from_bits(((1023i64 + i64::from(exp.clamp(-1022, 1023))) as u64) << 52);
    val * factor
}

#[inline]
fn nearest_pow2_inv_sqrt_exp(norm: f64) -> i32 {
    if norm <= 0.0 || !norm.is_finite() { return 0; }
    let unbiased_exp = ((norm.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    -(unbiased_exp / 2)
}

/// Symmetric Power-of-2 Ruiz Equilibration (`D = diag(2^e_i)`): zero mantissa rounding loss (deterministic parallel, `#14`).
pub fn ruiz_equilibrate_pow2(a: &SymCscMatrix, max_iters: usize) -> Pow2Scaling {
    let n = a.n;
    let (mut exps, mut iters, mut max_after) = (vec![0i32; n], 0usize, 1.0f64);
    let mut norms = vec![0.0f64; n];
    for it in 0..max_iters.max(1) {
        iters = it + 1;
        crate::equilibration_warm::ruiz_row_norms_into(a, &exps, &mut norms);
        let mut changed = false;
        max_after = 0.0;
        for i in 0..n {
            max_after = nan_max(max_after, norms[i]);
            let de = nearest_pow2_inv_sqrt_exp(norms[i]);
            if de != 0 { let ne = (exps[i] + de).clamp(-500, 500); if ne != exps[i] { exps[i] = ne; changed = true; } }
        }
        if !changed { break; }
    }
    Pow2Scaling { exponents: exps, iterations: iters, max_row_norm_after: max_after }
}

pub fn scale_sym_csc_pow2(a: &SymCscMatrix, scaling: &Pow2Scaling) -> SymCscMatrix {
    let mut values = vec![0.0; a.values.len()];
    scale_sym_csc_pow2_into(a, scaling, &mut values);
    SymCscMatrix { n: a.n, col_ptr: a.col_ptr.clone(), row_idx: a.row_idx.clone(), values, pattern_hash: a.pattern_hash }
}

/// Zero-alloc 0-ULP power-of-2 CSC scaling (parallelized via `rayon` for `nnz >= 262_144`).
pub fn scale_sym_csc_pow2_into(a: &SymCscMatrix, scaling: &Pow2Scaling, dst: &mut [f64]) {
    let exps = &scaling.exponents;
    if a.values.len() < 262_144 {
        for j in 0..a.n {
            let ej = exps[j];
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                dst[p] = pow2_scale(a.values[p], exps[a.row_idx[p]] + ej);
            }
        }
        return;
    }
    let cols = a.n;
    let blk = (cols / rayon::current_num_threads().max(1) / 2).clamp(256, 4096);
    let mut slices: Vec<(usize, usize, &mut [f64])> = Vec::with_capacity(cols / blk + 2);
    let (mut rem, mut c0) = (dst, 0usize);
    while c0 < cols {
        let c1 = (c0 + blk).min(cols);
        let len = a.col_ptr[c1] - a.col_ptr[c0];
        let (head, tail) = rem.split_at_mut(len);
        slices.push((c0, c1, head));
        rem = tail;
        c0 = c1;
    }
    slices.into_par_iter().for_each(|(c0, c1, out)| {
        let base = a.col_ptr[c0];
        for j in c0..c1 {
            let ej = exps[j];
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                out[p - base] = pow2_scale(a.values[p], exps[a.row_idx[p]] + ej);
            }
        }
    });
}

#[inline]
pub fn scale_vec_pow2_into(v: &[f64], scaling: &Pow2Scaling, dst: &mut [f64]) {
    for ((d, &x), &e) in dst.iter_mut().zip(v).zip(&scaling.exponents) { *d = pow2_scale(x, e); }
}

pub fn scale_vec_pow2(v: &[f64], scaling: &Pow2Scaling) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    scale_vec_pow2_into(v, scaling, &mut out);
    out
}

/// Adaptive tau_sep Outlier Split (`A = A_smooth + A_sparse`) isolating extreme admittances.
pub fn split_outliers_tau_sep(a: &SymCscMatrix, multiplier: f64) -> OutlierSplit {
    let mut mags: Vec<f64> = a.values.iter().copied().map(f64::abs).filter(|&v| v > 0.0 && v.is_finite()).collect();
    if mags.is_empty() {
        return OutlierSplit { smooth: a.clone(), sparse_outliers: TripletBuilder::new(a.n).build(), threshold: f64::INFINITY, outlier_count: 0 };
    }
    mags.sort_unstable_by(f64::total_cmp);
    let threshold = mags[mags.len() / 2] * multiplier.max(10.0);
    let (mut smooth, mut sparse, mut count) = (TripletBuilder::new(a.n), TripletBuilder::new(a.n), 0usize);
    for j in 0..a.n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let (i, v) = (a.row_idx[p], a.values[p]);
            if i != j && v.abs() > threshold { sparse.add(i, j, v); count += 1; } else { smooth.add(i, j, v); }
        }
    }
    OutlierSplit { smooth: smooth.build(), sparse_outliers: sparse.build(), threshold, outlier_count: count }
}
