use crate::gmres_ws::{norm_inf_and_dot, residual_inf_l2_synced, spmv_synced, sync_csr_cache, vec_dot_with_mode, GmresWorkspace};
use crate::sparse::SymCscMatrix;
use crate::sqd_blas3::fma_f64;
use crate::sqd_solve::PrecondSolve;

#[derive(Debug, Clone, Copy)]
pub struct GmresConfig { pub tol: f64, pub max_iters: usize, pub restart: usize }
impl Default for GmresConfig { fn default() -> Self { Self { tol: 1e-12, max_iters: 12, restart: 6 } } }
#[derive(Debug, Clone)]
pub struct GmresReport { pub x: Vec<f64>, pub rel_residual: f64, pub iterations: usize }

pub fn solve_gmres_ir<P: PrecondSolve>(a: &SymCscMatrix, precond: &P, b: &[f64], cfg: GmresConfig) -> GmresReport {
    let mut ws = GmresWorkspace::default();
    let (rel, iters) = solve_gmres_ir_ws(a, precond, b, cfg, &mut ws, false);
    GmresReport { x: ws.x, rel_residual: rel, iterations: iters }
}

/// 3-Tier zero-alloc adaptive GMRES-IR with zero-rollback Tier-1 IR, fused `norm_inf_and_dot`,
/// contiguous `SymCsrView`, and L1-strip 4-column CGS2 orthogonalization (`#13`).
pub fn solve_gmres_ir_ws<P: PrecondSolve>(
    a: &SymCscMatrix, precond: &P, b: &[f64], cfg: GmresConfig, ws: &mut GmresWorkspace, skip_ir: bool,
) -> (f64, usize) {
    let (n, m) = (a.n, cfg.restart.max(1).min(a.n.max(1)));
    ws.ensure(n, m); ws.ensure_scratch(precond.scratch_len());
    precond.solve_in_place(b, &mut ws.x, &mut ws.solve_buf);
    if skip_ir { return (0.0, 0); }

    let gm = ws.gpu_mode;
    #[cfg(feature = "wgpu-gpu")]
    let vals_hash = (gm != acopf_core::GpuMode::Cpu && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::Spmv, a.values.len(), gm))
        .then(|| acopf_gpu::fast_hash_f64_slice(&a.values));
    #[cfg(not(feature = "wgpu-gpu"))]
    let vals_hash: Option<u64> = None;
    if !ws.csr_presynced { sync_csr_cache(a, &mut ws.csr_cache); }
    let (b_inf_raw, b_l2_sq) = norm_inf_and_dot(b);
    let (r_inf, mut r_l2_sq) = residual_inf_l2_synced(a, &ws.x, b, &mut ws.ax, &mut ws.r, gm, &ws.csr_cache, vals_hash);
    if !r_l2_sq.is_finite() || !b_l2_sq.is_finite() || !r_inf.is_finite() || !b_inf_raw.is_finite() { return (f64::NAN, 0); }
    let (b_inf, b_l2) = (b_inf_raw.max(1e-30), b_l2_sq.sqrt().max(1e-30));
    let mut rel = r_inf / b_inf;
    if rel <= cfg.tol || cfg.max_iters == 0 { return (rel, 0); }

    // Zero-rollback Tier-1 IR: evaluate trial into `ws.w`/`ws.dx` and `mem::swap` only on accept (`#13`).
    let mut total_iters = 0usize;
    if rel < 1e-1 {
        precond.solve_in_place(&ws.r, &mut ws.dx, &mut ws.solve_buf);
        for i in 0..n { ws.w[i] = ws.x[i] + ws.dx[i]; }
        let (r1_inf, r1_l2_sq) = residual_inf_l2_synced(a, &ws.w, b, &mut ws.ax, &mut ws.dx, gm, &ws.csr_cache, vals_hash);
        let rel1 = r1_inf / b_inf;
        if r1_inf.is_finite() && r1_l2_sq.is_finite() && rel1 < rel {
            std::mem::swap(&mut ws.x, &mut ws.w);
            std::mem::swap(&mut ws.r, &mut ws.dx);
            rel = rel1; r_l2_sq = r1_l2_sq; total_iters = 1;
            if rel <= cfg.tol { return (rel, total_iters); }
        }
    }

    while total_iters < cfg.max_iters && rel > cfg.tol {
        let beta = r_l2_sq.sqrt();
        if beta == 0.0 || !beta.is_finite() { break; }
        let inv_b = 1.0 / beta;
        for i in 0..n { ws.v_flat[i] = ws.r[i] * inv_b; }
        ws.h[..(m + 1) * m].fill(0.0); ws.g[..m + 1].fill(0.0); ws.g[0] = beta;
        let mut k_done = 0usize;
        for j in 0..m {
            if total_iters >= cfg.max_iters { break; }
            let off = j * n;
            precond.solve_in_place(&ws.v_flat[off..off + n], &mut ws.z_flat[off..off + n], &mut ws.solve_buf);
            spmv_synced(a, &ws.z_flat[off..off + n], &mut ws.w, gm, &ws.csr_cache, vals_hash);
            let w_norm0 = vec_dot_with_mode(&ws.w, &ws.w, gm).sqrt();
            // Two-pass L1-strip 4-col Classical Gram-Schmidt (CGS2, `#13`)
            cgs_pass(&ws.v_flat, &mut ws.w, n, j + 1, &mut ws.h, m, j, false);
            let mut h_next = vec_dot_with_mode(&ws.w, &ws.w, gm).sqrt();
            if h_next < 0.7 * w_norm0 {
                cgs_pass(&ws.v_flat, &mut ws.w, n, j + 1, &mut ws.h, m, j, true);
                h_next = vec_dot_with_mode(&ws.w, &ws.w, gm).sqrt();
            }
            let happy_tol = f64::EPSILON * w_norm0.max(beta);
            ws.h[(j + 1) * m + j] = h_next;
            let vn = (j + 1) * n;
            if h_next > happy_tol {
                let inv = 1.0 / h_next;
                for row in 0..n { ws.v_flat[vn + row] = ws.w[row] * inv; }
            } else { ws.v_flat[vn..vn + n].fill(0.0); }
            for i in 0..j {
                let (h0, h1) = (ws.h[i * m + j], ws.h[(i + 1) * m + j]);
                ws.h[i * m + j] = ws.cs[i] * h0 + ws.sn[i] * h1;
                ws.h[(i + 1) * m + j] = -ws.sn[i] * h0 + ws.cs[i] * h1;
            }
            let denom = ws.h[j * m + j].hypot(ws.h[(j + 1) * m + j]).max(happy_tol.max(1e-30));
            ws.cs[j] = ws.h[j * m + j] / denom; ws.sn[j] = ws.h[(j + 1) * m + j] / denom;
            ws.h[j * m + j] = ws.cs[j] * ws.h[j * m + j] + ws.sn[j] * ws.h[(j + 1) * m + j];
            ws.h[(j + 1) * m + j] = 0.0;
            ws.g[j + 1] = -ws.sn[j] * ws.g[j]; ws.g[j] *= ws.cs[j];
            k_done = j + 1; total_iters += 1;
            if h_next <= happy_tol || ws.g[j + 1].abs() / b_l2 <= cfg.tol * 0.5 { break; }
        }
        for i in (0..k_done).rev() {
            let mut sum = ws.g[i];
            for j in (i + 1)..k_done { sum -= ws.h[i * m + j] * ws.y[j]; }
            ws.y[i] = if ws.h[i * m + i].abs() > 1e-30 { sum / ws.h[i * m + i] } else { 0.0 };
        }
        for j in 0..k_done {
            let (yj, z_off) = (ws.y[j], j * n);
            for row in 0..n { ws.x[row] = fma_f64(yj, ws.z_flat[z_off + row], ws.x[row]); }
        }
        let (ri, rl2) = residual_inf_l2_synced(a, &ws.x, b, &mut ws.ax, &mut ws.r, gm, &ws.csr_cache, vals_hash);
        if !ri.is_finite() || !rl2.is_finite() { return (f64::NAN, total_iters); }
        rel = ri / b_inf; r_l2_sq = rl2;
    }
    (rel, total_iters)
}

/// L1-strip 4-column blocked Classical Gram-Schmidt pass (streams `w` once per 4 basis vectors, `#13`).
#[allow(clippy::too_many_arguments)]
fn cgs_pass(v_flat: &[f64], w: &mut [f64], n: usize, k: usize, h: &mut [f64], m: usize, col: usize, accum: bool) {
    let mut i = 0usize;
    while i + 4 <= k {
        let (v0, v1, v2, v3) = (&v_flat[i * n..(i + 1) * n], &v_flat[(i + 1) * n..(i + 2) * n], &v_flat[(i + 2) * n..(i + 3) * n], &v_flat[(i + 3) * n..(i + 4) * n]);
        let (mut d0, mut d1, mut d2, mut d3) = (0.0, 0.0, 0.0, 0.0);
        for r in 0..n { let wr = w[r]; d0 = fma_f64(wr, v0[r], d0); d1 = fma_f64(wr, v1[r], d1); d2 = fma_f64(wr, v2[r], d2); d3 = fma_f64(wr, v3[r], d3); }
        if accum { h[i * m + col] += d0; h[(i + 1) * m + col] += d1; h[(i + 2) * m + col] += d2; h[(i + 3) * m + col] += d3; }
        else { h[i * m + col] = d0; h[(i + 1) * m + col] = d1; h[(i + 2) * m + col] = d2; h[(i + 3) * m + col] = d3; }
        for r in 0..n { w[r] = fma_f64(-d0, v0[r], fma_f64(-d1, v1[r], fma_f64(-d2, v2[r], fma_f64(-d3, v3[r], w[r])))); }
        i += 4;
    }
    while i < k {
        let vi = &v_flat[i * n..(i + 1) * n];
        let mut d = 0.0;
        for r in 0..n { d = fma_f64(w[r], vi[r], d); }
        if accum { h[i * m + col] += d; } else { h[i * m + col] = d; }
        for r in 0..n { w[r] = fma_f64(-d, vi[r], w[r]); }
        i += 1;
    }
}
