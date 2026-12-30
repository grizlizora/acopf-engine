use crate::equilibration::{pow2_scale, Pow2Scaling};
use crate::sparse::{nan_max, SymCscMatrix, SymCsrView};
use rayon::prelude::*;

/// Returns `true` if any diagonal entry falls outside `[0.25, 4.0]` under existing `scaling`.
pub fn diag_needs_ruiz(values: &[f64], diag_slots: &[usize], scaling: &Pow2Scaling) -> bool {
    if scaling.exponents.len() != diag_slots.len() { return true; }
    for (i, &slot) in diag_slots.iter().enumerate() {
        if slot == usize::MAX { continue; }
        let d = pow2_scale(values[slot].abs(), 2 * scaling.exponents[i]);
        if !d.is_finite() || (d > 0.0 && !(0.25..=4.0).contains(&d)) { return true; }
    }
    false
}

/// Deterministic parallel row-infinity-norm pass for symmetric Power-of-2 Ruiz equilibration (`#14`).
pub(crate) fn ruiz_row_norms_into(a: &SymCscMatrix, exps: &[i32], norms: &mut [f64]) {
    let n = a.n;
    norms.fill(0.0);
    if a.values.len() >= 131_072 && rayon::current_num_threads() > 1 {
        let nt = rayon::current_num_threads().min(8);
        let blk = (n + nt - 1) / nt;
        let locals: Vec<Vec<f64>> = (0..nt).into_par_iter().map(|t| {
            let (c0, c1) = (t * blk, ((t + 1) * blk).min(n));
            let mut loc = vec![0.0f64; n];
            for j in c0..c1 {
                let ej = exps[j];
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let i = a.row_idx[p];
                    let v = pow2_scale(a.values[p].abs(), exps[i] + ej);
                    loc[i] = nan_max(loc[i], v);
                    if i != j { loc[j] = nan_max(loc[j], v); }
                }
            }
            loc
        }).collect();
        for loc in &locals {
            for (dst, &v) in norms.iter_mut().zip(loc) { *dst = nan_max(*dst, v); }
        }
        return;
    }
    for j in 0..n {
        let ej = exps[j];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let v = pow2_scale(a.values[p].abs(), exps[i] + ej);
            norms[i] = nan_max(norms[i], v);
            if i != j { norms[j] = nan_max(norms[j], v); }
        }
    }
}

/// Zero-alloc row-parallel Ruiz row-infinity-norm pass with hoisted `2^e` LUT (`M3`/`WP-4`, bit-identical).
pub fn ruiz_row_norms_csr_into(csr: &SymCsrView, a_vals: &[f64], exps: &[i32], norms: &mut [f64]) {
    let mut p2 = Vec::with_capacity(exps.len());
    ruiz_row_norms_csr_into_buf(csr, a_vals, exps, norms, &mut p2);
}

pub fn ruiz_row_norms_csr_into_buf(csr: &SymCsrView, a_vals: &[f64], exps: &[i32], norms: &mut [f64], p2_buf: &mut Vec<f64>) {
    p2_buf.clear(); p2_buf.extend(exps.iter().map(|&e| pow2_scale(1.0, e)));
    let p2 = p2_buf.as_slice();
    let chunk = (csr.n / (4 * rayon::current_num_threads().max(1))).max(128);
    norms.par_chunks_mut(chunk).enumerate().for_each(|(blk, ch)| {
        let base = blk * chunk;
        for (k, dst) in ch.iter_mut().enumerate() {
            let (i, mut m) = (base + k, 0.0f64);
            let si = p2[i];
            for p in csr.row_ptr[i]..csr.row_ptr[i + 1] {
                let c = csr.col_idx[p] as usize;
                m = nan_max(m, a_vals[csr.val_slot[p] as usize].abs() * (p2[c] * si));
            }
            *dst = m;
        }
    });
}

/// Fused `work_kkt -> scaled SymCsrView::values_csr` eliminating `scaled_csc` materialization (`WP-D`/`WP-4`).
pub fn sync_csr_scaled_pow2(a: &SymCscMatrix, scaling: &Pow2Scaling, csr_cache: &mut Option<(u64, SymCsrView)>) {
    let mut p2 = Vec::with_capacity(scaling.exponents.len());
    sync_csr_scaled_pow2_buf(a, scaling, csr_cache, &mut p2);
}

pub fn sync_csr_scaled_pow2_buf(a: &SymCscMatrix, scaling: &Pow2Scaling, csr_cache: &mut Option<(u64, SymCsrView)>, p2_buf: &mut Vec<f64>) {
    let h = a.pattern_hash;
    if h == 0 || csr_cache.as_ref().map_or(true, |(ch, v)| *ch != h || v.n != a.n) { *csr_cache = Some((h, SymCsrView::from_sym_csc(a))); }
    let view = &mut csr_cache.as_mut().unwrap().1;
    p2_buf.clear(); p2_buf.extend(scaling.exponents.iter().map(|&e| pow2_scale(1.0, e)));
    let (p2, n) = (p2_buf.as_slice(), view.n);
    if view.values_csr.len() != view.val_slot.len() { view.values_csr.resize(view.val_slot.len(), 0.0); }
    let (chunk, rp, ci, vs, av) = ((n / (4 * rayon::current_num_threads().max(1))).max(128), &view.row_ptr, &view.col_idx, &view.val_slot, &a.values);
    let (mut rem, mut slices, mut r0) = (view.values_csr.as_mut_slice(), Vec::with_capacity((n + chunk - 1) / chunk), 0usize);
    while r0 < n { let r1 = (r0 + chunk).min(n); let (hd, tl) = rem.split_at_mut(rp[r1] - rp[r0]); slices.push((r0, r1, hd)); rem = tl; r0 = r1; }
    slices.into_par_iter().for_each(|(r0, r1, dst)| {
        let bp = rp[r0];
        for i in r0..r1 { let si = p2[i]; for p in rp[i]..rp[i + 1] { dst[p - bp] = av[vs[p] as usize] * (p2[ci[p] as usize] * si); } }
    });
}

pub fn ruiz_equilibrate_pow2_warm(a: &SymCscMatrix, scaling: &mut Pow2Scaling, max_iters: usize, norms_buf: &mut Vec<f64>) { let mut p2 = Vec::new(); ruiz_equilibrate_pow2_warm_csr_buf(a, None, scaling, max_iters, norms_buf, &mut p2); }
pub fn ruiz_equilibrate_pow2_warm_csr(a: &SymCscMatrix, csr: Option<&SymCsrView>, scaling: &mut Pow2Scaling, max_iters: usize, norms_buf: &mut Vec<f64>) { let mut p2 = Vec::new(); ruiz_equilibrate_pow2_warm_csr_buf(a, csr, scaling, max_iters, norms_buf, &mut p2); }

pub fn ruiz_equilibrate_pow2_warm_csr_buf(a: &SymCscMatrix, csr: Option<&SymCsrView>, scaling: &mut Pow2Scaling, max_iters: usize, norms_buf: &mut Vec<f64>, p2_buf: &mut Vec<f64>) {
    let n = a.n;
    if scaling.exponents.len() != n { scaling.exponents = vec![0i32; n]; }
    if norms_buf.len() != n { norms_buf.resize(n, 0.0); }
    let use_csr = csr.filter(|v| v.n == n && a.values.len() >= 65_536 && rayon::current_num_threads() > 1);
    let (mut iters, mut max_after) = (0usize, 1.0f64);
    for it in 0..max_iters.max(1) {
        iters = it + 1;
        if let Some(v) = use_csr { ruiz_row_norms_csr_into_buf(v, &a.values, &scaling.exponents, norms_buf, p2_buf); }
        else { ruiz_row_norms_into(a, &scaling.exponents, norms_buf); }
        let mut changed = false;
        max_after = 0.0;
        for i in 0..n {
            let ni = norms_buf[i];
            max_after = nan_max(max_after, ni);
            if ni > 0.0 && ni.is_finite() {
                let unbiased = (((ni.to_bits() >> 52) & 0x7ff) as i32) - 1023;
                let de = -(unbiased / 2);
                if de != 0 { let ne = (scaling.exponents[i] + de).clamp(-500, 500); if ne != scaling.exponents[i] { scaling.exponents[i] = ne; changed = true; } }
            }
        }
        if !changed { break; }
    }
    scaling.iterations = iters;
    scaling.max_row_norm_after = max_after;
}
