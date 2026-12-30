/// C-stationary L1-packed BLAS-3 microkernel (`MC=64, MR=8, NR=4, KC=48`) + FLOP-balanced `rayon::join` (`#01`).
/// Zero `unsafe` in default builds; opt-in `accelerate-blas` / `openblas` routes large rectangular panels to `cblas_dgemm`.

#[inline(always)]
pub fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))] { a.mul_add(b, c) }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))] { a * b + c }
}
#[inline]
pub fn adaptive_panel_width(m_sep: usize) -> usize { if m_sep >= 512 { 48 } else if m_sep >= 192 { 32 } else { 16 } }
const MC: usize = 64; const KC: usize = 48;

#[cfg(any(feature = "accelerate-blas", feature = "openblas"))]
extern "C" {
    fn cblas_dgemm(order: i32, transa: i32, transb: i32, m: i32, n: i32, k: i32, alpha: f64, a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: f64, c: *mut f64, ldc: i32);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn microkernel_8x4(k: usize, a_pack: &[f64], b_pack: &[f64], c0: &mut [f64], c1: &mut [f64], c2: &mut [f64], c3: &mut [f64]) {
    let (mut r0, mut r1) = ([c0[0], c0[1], c0[2], c0[3], c0[4], c0[5], c0[6], c0[7]], [c1[0], c1[1], c1[2], c1[3], c1[4], c1[5], c1[6], c1[7]]);
    let (mut r2, mut r3) = ([c2[0], c2[1], c2[2], c2[3], c2[4], c2[5], c2[6], c2[7]], [c3[0], c3[1], c3[2], c3[3], c3[4], c3[5], c3[6], c3[7]]);
    for p in 0..k {
        let ap = &a_pack[p * 8..p * 8 + 8];
        let (b0, b1, b2, b3) = (b_pack[p * 4], b_pack[p * 4 + 1], b_pack[p * 4 + 2], b_pack[p * 4 + 3]);
        for i in 0..8 {
            let av = ap[i];
            r0[i] = fma_f64(-av, b0, r0[i]); r1[i] = fma_f64(-av, b1, r1[i]);
            r2[i] = fma_f64(-av, b2, r2[i]); r3[i] = fma_f64(-av, b3, r3[i]);
        }
    }
    c0[..8].copy_from_slice(&r0); c1[..8].copy_from_slice(&r1);
    c2[..8].copy_from_slice(&r2); c3[..8].copy_from_slice(&r3);
}

#[inline]
fn pack_b4(panel: &[f64], d_panel: &[f64], m: usize, k0: usize, kb: usize, rs: usize, b_pack: &mut [f64]) {
    for p in 0..kb {
        let (da, col) = (d_panel[k0 + p], &panel[(k0 + p) * m..]);
        b_pack[p * 4] = da * col[rs]; b_pack[p * 4 + 1] = da * col[rs + 1];
        b_pack[p * 4 + 2] = da * col[rs + 2]; b_pack[p * 4 + 3] = da * col[rs + 3];
    }
}

/// Applies dense panel `panel[0..pb]` (stride `m`, pivots `d_panel`) to lower-triangular trailing block `trail`.
pub fn apply_panel_to_trailing_blas3(panel: &[f64], d_panel: &[f64], pb: usize, m: usize, trail: &mut [f64], nt: usize, row_off: usize) {
    if pb == 0 || nt == 0 { return; }
    #[cfg(any(feature = "accelerate-blas", feature = "openblas"))]
    if pb >= 16 && nt >= 16 && m > row_off + 16 {
        let (mr, mut b_sc) = (m - row_off, vec![0.0f64; nt * pb]);
        for p in 0..pb {
            let (da, col) = (d_panel[p], &panel[p * m + row_off..p * m + row_off + nt]);
            for j in 0..nt { b_sc[p * nt + j] = da * col[j]; }
        }
        unsafe { cblas_dgemm(102, 111, 112, mr as i32, nt as i32, pb as i32, -1.0, panel.as_ptr().add(row_off), m as i32, b_sc.as_ptr(), nt as i32, 1.0, trail.as_mut_ptr().add(row_off), m as i32); }
        return;
    }
    let (mut a_pack, mut b_pack, nt4, mut k0) = ([0.0f64; MC * KC], [0.0f64; 4 * KC], nt & !3, 0usize);
    let rect_r0 = row_off + nt4;
    while k0 < pb {
        let kb = (pb - k0).min(KC);
        for j in (0..nt4).step_by(4) {
            let rs = row_off + j;
            pack_b4(panel, d_panel, m, k0, kb, rs, &mut b_pack);
            let (c0, rest) = trail[j * m..(j + 4) * m].split_at_mut(m);
            let (c1, rest) = rest.split_at_mut(m); let (c2, c3) = rest.split_at_mut(m);
            for t in 0..4 {
                let (row, mut s0, mut s1, mut s2, mut s3) = (rs + t, 0.0, 0.0, 0.0, 0.0);
                for p in 0..kb {
                    let av = panel[(k0 + p) * m + row];
                    s0 = fma_f64(av, b_pack[p * 4], s0); if t >= 1 { s1 = fma_f64(av, b_pack[p * 4 + 1], s1); }
                    if t >= 2 { s2 = fma_f64(av, b_pack[p * 4 + 2], s2); } if t >= 3 { s3 = fma_f64(av, b_pack[p * 4 + 3], s3); }
                }
                c0[row] -= s0; if t >= 1 { c1[row] -= s1; } if t >= 2 { c2[row] -= s2; } if t >= 3 { c3[row] -= s3; }
            }
            for row in (rs + 4)..rect_r0 {
                let (mut r0, mut r1, mut r2, mut r3) = (c0[row], c1[row], c2[row], c3[row]);
                for p in 0..kb {
                    let av = panel[(k0 + p) * m + row];
                    r0 = fma_f64(-av, b_pack[p * 4], r0); r1 = fma_f64(-av, b_pack[p * 4 + 1], r1);
                    r2 = fma_f64(-av, b_pack[p * 4 + 2], r2); r3 = fma_f64(-av, b_pack[p * 4 + 3], r3);
                }
                c0[row] = r0; c1[row] = r1; c2[row] = r2; c3[row] = r3;
            }
        }
        let mut r = rect_r0;
        while r + 8 <= m {
            let mb = ((m - r) & !7).min(MC);
            for ii in (0..mb).step_by(8) {
                let bp = ii * kb;
                for p in 0..kb { a_pack[bp + p * 8..bp + p * 8 + 8].copy_from_slice(&panel[(k0 + p) * m + r + ii..(k0 + p) * m + r + ii + 8]); }
            }
            for j in (0..nt4).step_by(4) {
                pack_b4(panel, d_panel, m, k0, kb, row_off + j, &mut b_pack);
                let (c0, rest) = trail[j * m..(j + 4) * m].split_at_mut(m);
                let (c1, rest) = rest.split_at_mut(m); let (c2, c3) = rest.split_at_mut(m);
                for ii in (0..mb).step_by(8) { microkernel_8x4(kb, &a_pack[ii * kb..ii * kb + kb * 8], &b_pack[..kb * 4], &mut c0[r + ii..], &mut c1[r + ii..], &mut c2[r + ii..], &mut c3[r + ii..]); }
            }
            r += mb;
        }
        if r < m {
            for j in (0..nt4).step_by(4) {
                pack_b4(panel, d_panel, m, k0, kb, row_off + j, &mut b_pack);
                let (c0, rest) = trail[j * m..(j + 4) * m].split_at_mut(m);
                let (c1, rest) = rest.split_at_mut(m); let (c2, c3) = rest.split_at_mut(m);
                for row in r..m {
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                    for p in 0..kb { let av = panel[(k0 + p) * m + row]; s0 = fma_f64(av, b_pack[p * 4], s0); s1 = fma_f64(av, b_pack[p * 4 + 1], s1); s2 = fma_f64(av, b_pack[p * 4 + 2], s2); s3 = fma_f64(av, b_pack[p * 4 + 3], s3); }
                    c0[row] -= s0; c1[row] -= s1; c2[row] -= s2; c3[row] -= s3;
                }
            }
        }
        for j in nt4..nt {
            let (rj, dst) = (row_off + j, &mut trail[j * m + row_off + j..(j + 1) * m]);
            for p in 0..kb {
                let w = d_panel[k0 + p] * panel[(k0 + p) * m + rj];
                if w != 0.0 { let src = &panel[(k0 + p) * m + rj..(k0 + p + 1) * m]; for t in 0..dst.len() { dst[t] = fma_f64(-src[t], w, dst[t]); } }
            }
        }
        k0 += kb;
    }
}

/// FLOP-balanced recursive `rayon::join` trailing update over `[row_off, row_off + nt)` (`#01` / `#08`).
pub fn apply_panel_to_trailing_par(panel: &[f64], d_panel: &[f64], pb: usize, m: usize, trail: &mut [f64], nt: usize, row_off: usize) {
    let flops = (pb as u64) * (nt as u64) * ((m - row_off) as u64);
    if nt <= 16 || flops < 250_000 { apply_panel_to_trailing_blas3(panel, d_panel, pb, m, trail, nt, row_off); return; }
    let (h0, h1) = ((m - row_off) as f64, (m - row_off - nt) as f64);
    let split = (((h0 - (0.5 * (h0 * h0 + h1 * h1)).sqrt()) as usize) & !3).clamp(4, nt.saturating_sub(4));
    let (left, right) = trail.split_at_mut(split * m);
    rayon::join(
        || apply_panel_to_trailing_par(panel, d_panel, pb, m, left, split, row_off),
        || apply_panel_to_trailing_par(panel, d_panel, pb, m, right, nt - split, row_off + split),
    );
}
