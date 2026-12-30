use crate::sparse::{nan_max, parallel_spmv_nnz_threshold, SymCscMatrix, SymCsrView};
use crate::sqd_blas3::fma_f64;
use acopf_core::GpuMode;
use rayon::prelude::*;

/// Inline factor conditioning bounds avoiding a full `l_x` scan on every Tier-0 check (`#14`).
#[derive(Debug, Clone, Copy)]
pub struct FactorBounds { pub d_min: f64, pub d_max: f64, pub l_max: f64 }
impl Default for FactorBounds { fn default() -> Self { Self { d_min: f64::INFINITY, d_max: 0.0, l_max: 0.0 } } }
impl FactorBounds {
    #[inline] pub fn observe_d(&mut self, v: f64) { let a = v.abs(); if a.is_nan() { self.d_min = f64::NAN; self.d_max = f64::NAN; } else { if a < self.d_min { self.d_min = a; } if a > self.d_max { self.d_max = a; } } }
    #[inline] pub fn observe_l(&mut self, v: f64) { self.l_max = nan_max(self.l_max, v.abs()); }
    #[inline] pub fn merge(self, o: Self) -> Self { Self { d_min: if self.d_min.is_nan() || o.d_min.is_nan() { f64::NAN } else { self.d_min.min(o.d_min) }, d_max: nan_max(self.d_max, o.d_max), l_max: nan_max(self.l_max, o.l_max) } }
}

/// Flat zero-allocation workspace for 3-tier adaptive GMRES-IR (`O(1)` cached `pattern_hash`, `#13`).
#[derive(Debug, Clone, Default)]
pub struct GmresWorkspace {
    pub gpu_mode: GpuMode, pub csr_cache: Option<(u64, SymCsrView)>, pub csr_presynced: bool,
    pub x: Vec<f64>, pub r: Vec<f64>, pub ax: Vec<f64>, pub dx: Vec<f64>, pub w: Vec<f64>, pub solve_buf: Vec<f64>,
    pub v_flat: Vec<f64>, pub z_flat: Vec<f64>, pub h: Vec<f64>, pub g: Vec<f64>, pub cs: Vec<f64>, pub sn: Vec<f64>, pub y: Vec<f64>, pub p2_buf: Vec<f64>,
}
impl GmresWorkspace {
    pub fn ensure(&mut self, n: usize, m: usize) {
        if self.x.len() != n {
            self.x.resize(n, 0.0); self.r.resize(n, 0.0); self.ax.resize(n, 0.0);
            self.dx.resize(n, 0.0); self.w.resize(n, 0.0);
        }
        if self.solve_buf.len() < n { self.solve_buf.resize(n, 0.0); }
        if self.v_flat.len() < (m + 1) * n { self.v_flat.resize((m + 1) * n, 0.0); }
        if self.z_flat.len() < m * n { self.z_flat.resize(m * n, 0.0); }
        if self.h.len() < (m + 1) * m { self.h.resize((m + 1) * m, 0.0); }
        if self.g.len() < m + 1 { self.g.resize(m + 1, 0.0); }
        if self.cs.len() < m { self.cs.resize(m, 0.0); self.sn.resize(m, 0.0); self.y.resize(m, 0.0); }
    }
    #[inline] pub fn ensure_scratch(&mut self, len: usize) { if self.solve_buf.len() < len { self.solve_buf.resize(len, 0.0); } }
}

#[inline] pub fn adaptive_gmres_tol(mu: f64, kkt_res: f64) -> f64 { (1e-2 * mu.min(kkt_res)).clamp(1e-12, 1e-5) }
#[inline] pub fn is_tier0_well_conditioned_bounds(b: FactorBounds, mu: f64, use_f32: bool) -> bool { !use_f32 && mu > 1e-4 && b.d_min.is_finite() && b.d_max.is_finite() && b.d_min > 0.0 && b.d_max / b.d_min < 1e6 && b.l_max < 1e4 }

pub fn is_tier0_well_conditioned(d: &[f64], l_x: &[f64], mu: f64, use_f32: bool) -> bool {
    if use_f32 || mu <= 1e-4 || d.is_empty() { return false; }
    let (mut d_min, mut d_max) = (f64::INFINITY, 0.0f64);
    for &v in d { let a = v.abs(); if !a.is_finite() { return false; } if a < d_min { d_min = a; } if a > d_max { d_max = a; } }
    if !d_min.is_finite() || !d_max.is_finite() || d_min <= 0.0 || d_max / d_min >= 1e6 { return false; }
    if l_x.len() >= 131_072 && rayon::current_num_threads() > 1 { return !l_x.par_chunks(16_384).any(|ch| ch.iter().any(|&v| !(v.abs() < 1e4))); }
    !l_x.iter().any(|&v| !(v.abs() < 1e4))
}

#[inline]
pub fn sync_csr_cache(a: &SymCscMatrix, csr_cache: &mut Option<(u64, SymCsrView)>) {
    if a.values.len() < parallel_spmv_nnz_threshold() { return; }
    let h = a.pattern_hash;
    if h == 0 || csr_cache.as_ref().map_or(true, |(ch, v)| *ch != h || v.n != a.n) { *csr_cache = Some((h, SymCsrView::from_sym_csc(a))); }
    else { csr_cache.as_mut().unwrap().1.sync_values(&a.values); }
}

#[inline] pub fn spmv_with_mode(a: &SymCscMatrix, x: &[f64], ax: &mut [f64], mode: GpuMode) { spmv_with_cache(a, x, ax, mode, &mut None); }
#[inline]
pub fn spmv_with_cache(a: &SymCscMatrix, x: &[f64], ax: &mut [f64], mode: GpuMode, csr_cache: &mut Option<(u64, SymCsrView)>) {
    #[cfg(feature = "wgpu-gpu")]
    if mode != GpuMode::Cpu && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::Spmv, a.values.len(), mode) {
        acopf_gpu::gpu_spmv_sym_csc_hashed_into(a.n, &a.col_ptr, &a.row_idx, &a.values, x, (a.pattern_hash != 0).then_some(a.pattern_hash), None, ax, mode); return;
    }
    let _ = mode;
    if a.values.len() >= parallel_spmv_nnz_threshold() { sync_csr_cache(a, csr_cache); csr_cache.as_ref().unwrap().1.matvec_cached_par_into(x, ax); }
    else { a.matvec_into(x, ax); }
}
#[inline]
pub fn spmv_synced(a: &SymCscMatrix, x: &[f64], ax: &mut [f64], mode: GpuMode, csr_cache: &Option<(u64, SymCsrView)>, vals_hash: Option<u64>) {
    #[cfg(feature = "wgpu-gpu")]
    if mode != GpuMode::Cpu && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::Spmv, a.values.len(), mode) {
        acopf_gpu::gpu_spmv_sym_csc_hashed_into(a.n, &a.col_ptr, &a.row_idx, &a.values, x, (a.pattern_hash != 0).then_some(a.pattern_hash), vals_hash, ax, mode); return;
    }
    let _ = (mode, vals_hash);
    if let Some((_, view)) = csr_cache.as_ref().filter(|(ch, v)| *ch != 0 && *ch == a.pattern_hash && v.n == a.n) { view.matvec_cached_par_into(x, ax); }
    else { a.matvec_into(x, ax); }
}
#[inline]
pub fn residual_inf_l2_synced(a: &SymCscMatrix, x: &[f64], b: &[f64], ax: &mut [f64], r: &mut [f64], mode: GpuMode, csr_cache: &Option<(u64, SymCsrView)>, vals_hash: Option<u64>) -> (f64, f64) {
    spmv_synced(a, x, ax, mode, csr_cache, vals_hash);
    let (mut inf, mut s0, mut s1, mut s2, mut s3, n, mut i) = (0.0f64, 0.0, 0.0, 0.0, 0.0, b.len(), 0usize);
    while i + 4 <= n {
        let (r0, r1, r2, r3) = (b[i] - ax[i], b[i + 1] - ax[i + 1], b[i + 2] - ax[i + 2], b[i + 3] - ax[i + 3]);
        r[i] = r0; r[i + 1] = r1; r[i + 2] = r2; r[i + 3] = r3;
        inf = nan_max(nan_max(inf, nan_max(r0.abs(), r1.abs())), nan_max(r2.abs(), r3.abs()));
        s0 = fma_f64(r0, r0, s0); s1 = fma_f64(r1, r1, s1); s2 = fma_f64(r2, r2, s2); s3 = fma_f64(r3, r3, s3);
        i += 4;
    }
    while i < n { let ri = b[i] - ax[i]; r[i] = ri; inf = nan_max(inf, ri.abs()); s0 = fma_f64(ri, ri, s0); i += 1; }
    (inf, (s0 + s1) + (s2 + s3))
}
#[inline]
pub fn norm_inf_and_dot(a: &[f64]) -> (f64, f64) {
    let (mut inf, mut s0, mut s1, mut s2, mut s3, n, mut i) = (0.0f64, 0.0, 0.0, 0.0, 0.0, a.len(), 0usize);
    while i + 4 <= n {
        let (a0, a1, a2, a3) = (a[i], a[i + 1], a[i + 2], a[i + 3]);
        inf = nan_max(nan_max(inf, nan_max(a0.abs(), a1.abs())), nan_max(a2.abs(), a3.abs()));
        s0 = fma_f64(a0, a0, s0); s1 = fma_f64(a1, a1, s1); s2 = fma_f64(a2, a2, s2); s3 = fma_f64(a3, a3, s3);
        i += 4;
    }
    while i < n { let v = a[i]; inf = nan_max(inf, v.abs()); s0 = fma_f64(v, v, s0); i += 1; }
    (inf, (s0 + s1) + (s2 + s3))
}
#[inline] pub fn compute_residual(a: &SymCscMatrix, x: &[f64], b: &[f64], ax: &mut [f64], r: &mut [f64]) { compute_residual_with_cache(a, x, b, ax, r, GpuMode::Cpu, &mut None); }
#[inline] pub fn compute_residual_with_cache(a: &SymCscMatrix, x: &[f64], b: &[f64], ax: &mut [f64], r: &mut [f64], mode: GpuMode, csr_cache: &mut Option<(u64, SymCsrView)>) { spmv_with_cache(a, x, ax, mode, csr_cache); for i in 0..b.len() { r[i] = b[i] - ax[i]; } }

#[cfg(feature = "cpp-gpu")]
extern "C" { fn acopf_gpu_ozaki_dot(n: usize, a: *const f64, b: *const f64) -> f64; }

#[inline] pub fn vec_dot(a: &[f64], b: &[f64]) -> f64 { vec_dot_with_mode(a, b, GpuMode::Cpu) }
#[inline]
pub fn vec_dot_with_mode(a: &[f64], b: &[f64], mode: GpuMode) -> f64 {
    #[cfg(feature = "wgpu-gpu")]
    if mode != GpuMode::Cpu && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::Dot, a.len(), mode) { return acopf_gpu::gpu_dot_df64(a, b, mode); }
    let _ = mode;
    #[cfg(feature = "cpp-gpu")] { assert_eq!(a.len(), b.len()); return unsafe { acopf_gpu_ozaki_dot(a.len(), a.as_ptr(), b.as_ptr()) }; }
    #[cfg(not(feature = "cpp-gpu"))] {
        let dot_chunk = |ca: &[f64], cb: &[f64]| -> f64 {
            let (mut s0, mut s1, mut s2, mut s3, mut i) = (0.0, 0.0, 0.0, 0.0, 0usize);
            while i + 4 <= ca.len() { s0 = fma_f64(ca[i], cb[i], s0); s1 = fma_f64(ca[i+1], cb[i+1], s1); s2 = fma_f64(ca[i+2], cb[i+2], s2); s3 = fma_f64(ca[i+3], cb[i+3], s3); i += 4; }
            while i < ca.len() { s0 = fma_f64(ca[i], cb[i], s0); i += 1; }
            (s0 + s1) + (s2 + s3)
        };
        if a.len() >= 32_768 && rayon::current_num_threads() > 1 { a.par_chunks(8192).zip(b.par_chunks(8192)).map(|(ca, cb)| dot_chunk(ca, cb)).collect::<Vec<_>>().into_iter().sum() }
        else { dot_chunk(a, b) }
    }
}
