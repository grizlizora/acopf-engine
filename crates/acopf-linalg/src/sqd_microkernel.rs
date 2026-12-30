use crate::sqd_blas3::{apply_panel_to_trailing_blas3, fma_f64};

/// Pure-Rust register-blocked SIMD `LDL^T` microkernels (`0 unsafe`, auto-vectorizes to NEON/AVX2).

/// Contiguous rank-4 outer-product update into 4 target columns `dst0..dst3`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rank4_update_4cols(
    src0: &[f64], src1: &[f64], src2: &[f64], src3: &[f64],
    dst0: &mut [f64], dst1: &mut [f64], dst2: &mut [f64], dst3: &mut [f64],
    w0: [f64; 4], w1: [f64; 4], w2: [f64; 4], w3: [f64; 4],
) {
    let n = src0.len().min(src1.len()).min(src2.len()).min(src3.len())
        .min(dst0.len()).min(dst1.len()).min(dst2.len()).min(dst3.len());
    let (s0, s1, s2, s3) = (&src0[..n], &src1[..n], &src2[..n], &src3[..n]);
    let (d0, d1, d2, d3) = (&mut dst0[..n], &mut dst1[..n], &mut dst2[..n], &mut dst3[..n]);
    for t in 0..n {
        let (a0, a1, a2, a3) = (s0[t], s1[t], s2[t], s3[t]);
        d0[t] = fma_f64(-a0, w0[0], fma_f64(-a1, w1[0], fma_f64(-a2, w2[0], fma_f64(-a3, w3[0], d0[t]))));
        d1[t] = fma_f64(-a0, w0[1], fma_f64(-a1, w1[1], fma_f64(-a2, w2[1], fma_f64(-a3, w3[1], d1[t]))));
        d2[t] = fma_f64(-a0, w0[2], fma_f64(-a1, w1[2], fma_f64(-a2, w2[2], fma_f64(-a3, w3[2], d2[t]))));
        d3[t] = fma_f64(-a0, w0[3], fma_f64(-a1, w1[3], fma_f64(-a2, w2[3], fma_f64(-a3, w3[3], d3[t]))));
    }
}

/// Contiguous rank-4 outer-product update into a single target column `dst`.
#[inline]
pub fn rank4_update_1col(
    src0: &[f64], src1: &[f64], src2: &[f64], src3: &[f64], dst: &mut [f64], w: [f64; 4],
) {
    let n = src0.len().min(src1.len()).min(src2.len()).min(src3.len()).min(dst.len());
    let (s0, s1, s2, s3, d) = (&src0[..n], &src1[..n], &src2[..n], &src3[..n], &mut dst[..n]);
    for t in 0..n {
        d[t] = fma_f64(-s0[t], w[0], fma_f64(-s1[t], w[1], fma_f64(-s2[t], w[2], fma_f64(-s3[t], w[3], d[t]))));
    }
}

/// Left-looking `8×1` dense panel update: `dst[t] -= sum_{a=0..pb} panel[a*m + rj + t] * (d[a] * panel[a*m + rj])`.
#[inline]
pub fn apply_panel_to_1col(
    panel: &[f64], d_panel: &[f64], pb: usize, m: usize, rj: usize, dst: &mut [f64],
) {
    let len = dst.len();
    let mut a = 0usize;
    while a + 4 <= pb {
        let w0 = d_panel[a] * panel[a * m + rj];
        let w1 = d_panel[a + 1] * panel[(a + 1) * m + rj];
        let w2 = d_panel[a + 2] * panel[(a + 2) * m + rj];
        let w3 = d_panel[a + 3] * panel[(a + 3) * m + rj];
        let s0 = &panel[a * m + rj..a * m + rj + len];
        let s1 = &panel[(a + 1) * m + rj..(a + 1) * m + rj + len];
        let s2 = &panel[(a + 2) * m + rj..(a + 2) * m + rj + len];
        let s3 = &panel[(a + 3) * m + rj..(a + 3) * m + rj + len];
        let mut t = 0usize;
        while t + 8 <= len {
            for q in 0..8 {
                let u = t + q;
                dst[u] = fma_f64(-s0[u], w0, fma_f64(-s1[u], w1, fma_f64(-s2[u], w2, fma_f64(-s3[u], w3, dst[u]))));
            }
            t += 8;
        }
        while t < len {
            dst[t] = fma_f64(-s0[t], w0, fma_f64(-s1[t], w1, fma_f64(-s2[t], w2, fma_f64(-s3[t], w3, dst[t]))));
            t += 1;
        }
        a += 4;
    }
    while a < pb {
        let w = d_panel[a] * panel[a * m + rj];
        if w != 0.0 {
            let src = &panel[a * m + rj..a * m + rj + len];
            for t in 0..len { dst[t] = fma_f64(-src[t], w, dst[t]); }
        }
        a += 1;
    }
}

/// Rank-4 scatter update into a local subtree `y[row - offset]` using compact `u32` row indices.
#[inline]
pub fn rank4_scatter_into_y_offset(
    rows: &[u32], src0: &[f64], src1: &[f64], src2: &[f64], src3: &[f64],
    w: [f64; 4], offset: usize, y: &mut [f64],
) {
    let n = rows.len();
    let (r, s0, s1, s2, s3) = (&rows[..n], &src0[..n], &src1[..n], &src2[..n], &src3[..n]);
    for t in 0..n {
        let idx = r[t] as usize - offset;
        y[idx] = fma_f64(-s0[t], w[0], fma_f64(-s1[t], w[1], fma_f64(-s2[t], w[2], fma_f64(-s3[t], w[3], y[idx]))));
    }
}

/// 4×4 target-blocked rank-4 scatter update into `y4[row - offset]` (`[f64; 4]` per row, 4× arithmetic intensity).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rank4_scatter_into_y4_offset(
    rows: &[u32], src0: &[f64], src1: &[f64], src2: &[f64], src3: &[f64],
    w0: [f64; 4], w1: [f64; 4], w2: [f64; 4], w3: [f64; 4], offset: usize, y4: &mut [[f64; 4]],
) {
    let n = rows.len();
    let (r, s0, s1, s2, s3) = (&rows[..n], &src0[..n], &src1[..n], &src2[..n], &src3[..n]);
    for t in 0..n {
        let dst = &mut y4[r[t] as usize - offset];
        let (a0, a1, a2, a3) = (s0[t], s1[t], s2[t], s3[t]);
        dst[0] = fma_f64(-a0, w0[0], fma_f64(-a1, w1[0], fma_f64(-a2, w2[0], fma_f64(-a3, w3[0], dst[0]))));
        dst[1] = fma_f64(-a0, w0[1], fma_f64(-a1, w1[1], fma_f64(-a2, w2[1], fma_f64(-a3, w3[1], dst[1]))));
        dst[2] = fma_f64(-a0, w0[2], fma_f64(-a1, w1[2], fma_f64(-a2, w2[2], fma_f64(-a3, w3[2], dst[2]))));
        dst[3] = fma_f64(-a0, w0[3], fma_f64(-a1, w1[3], fma_f64(-a2, w2[3], fma_f64(-a3, w3[3], dst[3]))));
    }
}

/// Dense trailing panel update delegating to C-stationary BLAS-3 microkernel (`#01`).
pub fn apply_panel_to_trailing_4x4(
    panel: &[f64], d_panel: &[f64], pb: usize, m: usize,
    trail: &mut [f64], nt: usize, row_off: usize,
) {
    apply_panel_to_trailing_blas3(panel, d_panel, pb, m, trail, nt, row_off);
}
