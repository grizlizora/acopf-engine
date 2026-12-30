use crate::gmres_ws::FactorBounds;
use crate::sqd_blas3::fma_f64;
use crate::sqd_factor::classify_sqd_pivot;
use crate::sqd_microkernel::rank4_scatter_into_y4_offset;
use crate::sqd_symbolic::SqdSymbolic;

/// 4-column target-blocked supernodal panel step for `[k, k+4)` inside a single supernode (`#02`).
/// Returns `(dp, dn, dz, dpt, bounds)` inertia/perturbation counts and factor conditioning bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factorize_4col_target_block(
    sym: &SqdSymbolic, base: usize, end: usize, k: usize, l_off: usize,
    ap_vals: &[f64], l_x: &mut [f64], d: &mut [f64], l_cur: &mut [usize],
    y4: &mut [[f64; 4]], pat: &mut [usize], flag: &mut [usize], epoch: &mut usize,
    pivot_tol: f64, primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(usize, usize, usize, usize, FactorBounds), String> {
    let (m, mut bnd) = (end - base, FactorBounds::default());
    let (ap_p, ap_i, parent, l_p, l_i, snode_of) = (
        &sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.parent, &sym.l_p, &sym.l_i_u32, &sym.snodes.snode_of,
    );
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 { flag.fill(0); *epoch = 1; }
    let (mark, mut top) = (*epoch, m);
    for t in 0..4 { flag[k + t - base] = mark; y4[k + t - base] = [0.0; 4]; }
    for t in 0..4 {
        let kt = k + t;
        for p in ap_p[kt]..ap_p[kt + 1] {
            let mut i = ap_i[p];
            if i >= base && i <= kt {
                y4[i - base][t] += ap_vals[p];
                let mut len = 0usize;
                while flag[i - base] != mark {
                    pat[len] = i; len += 1; flag[i - base] = mark; i = parent[i];
                    if i == usize::MAX || i >= end || i < base { break; }
                }
                while len > 0 { len -= 1; top -= 1; pat[top] = pat[len]; }
            }
        }
    }
    let mut dk = [y4[k - base][0], y4[k + 1 - base][1], y4[k + 2 - base][2], y4[k + 3 - base][3]];
    let mut sub_d = [
        y4[k - base][1], y4[k - base][2], y4[k - base][3],
        y4[k + 1 - base][2], y4[k + 1 - base][3], y4[k + 2 - base][3],
    ];
    for t in 0..4 { y4[k + t - base] = [0.0; 4]; }
    let mut idx = top;
    while idx < m {
        let i = pat[idx];
        if idx + 3 < m && pat[idx + 1] == i + 1 && pat[idx + 2] == i + 2 && pat[idx + 3] == i + 3
            && i + 3 < k && snode_of[i] == snode_of[i + 3]
        {
            let (p0, p1, p2, p3) = (l_p[i], l_p[i + 1], l_p[i + 2], l_p[i + 3]);
            let (mut c0, mut c1, mut c2, mut c3) = (l_cur[i - base], l_cur[i + 1 - base], l_cur[i + 2 - base], l_cur[i + 3 - base]);
            while c3 < l_p[i + 4] && (l_i[c3] as usize) < k {
                l_x[c0 - l_off] = 0.0; l_x[c1 - l_off] = 0.0; l_x[c2 - l_off] = 0.0; l_x[c3 - l_off] = 0.0;
                c0 += 1; c1 += 1; c2 += 1; c3 += 1;
            }
            let tlen = c3 - p3;
            if c3 + 3 < l_p[i + 4] && (l_i[c3] as usize) == k && (l_i[c3 + 3] as usize) == k + 3
                && c0 - p0 == tlen + 3 && c1 - p1 == tlen + 2 && c2 - p2 == tlen + 1
            {
                let (s0, s1, s2, s3) = (p0 - l_off, p1 - l_off, p2 - l_off, p3 - l_off);
                let w0 = y4[i - base]; y4[i - base] = [0.0; 4];
                let (l10, l20, l30) = (l_x[s0], l_x[s0 + 1], l_x[s0 + 2]);
                for q in 0..4 { y4[i + 1 - base][q] = fma_f64(-l10, w0[q], y4[i + 1 - base][q]); y4[i + 2 - base][q] = fma_f64(-l20, w0[q], y4[i + 2 - base][q]); y4[i + 3 - base][q] = fma_f64(-l30, w0[q], y4[i + 3 - base][q]); }
                let w1 = y4[i + 1 - base]; y4[i + 1 - base] = [0.0; 4];
                let (l21, l31) = (l_x[s1], l_x[s1 + 1]);
                for q in 0..4 { y4[i + 2 - base][q] = fma_f64(-l21, w1[q], y4[i + 2 - base][q]); y4[i + 3 - base][q] = fma_f64(-l31, w1[q], y4[i + 3 - base][q]); }
                let w2 = y4[i + 2 - base]; y4[i + 2 - base] = [0.0; 4];
                let l32 = l_x[s2];
                for q in 0..4 { y4[i + 3 - base][q] = fma_f64(-l32, w2[q], y4[i + 3 - base][q]); }
                let w3 = y4[i + 3 - base]; y4[i + 3 - base] = [0.0; 4];
                if tlen > 0 { rank4_scatter_into_y4_offset(&l_i[p3..c3], &l_x[s0 + 3..c0 - l_off], &l_x[s1 + 2..c1 - l_off], &l_x[s2 + 1..c2 - l_off], &l_x[s3..c3 - l_off], w0, w1, w2, w3, base, y4); }
                let (id0, id1, id2, id3) = (1.0 / d[i - base], 1.0 / d[i + 1 - base], 1.0 / d[i + 2 - base], 1.0 / d[i + 3 - base]);
                let (lv0, lv1, lv2, lv3) = ([w0[0]*id0, w0[1]*id0, w0[2]*id0, w0[3]*id0], [w1[0]*id1, w1[1]*id1, w1[2]*id1, w1[3]*id1], [w2[0]*id2, w2[1]*id2, w2[2]*id2, w2[3]*id2], [w3[0]*id3, w3[1]*id3, w3[2]*id3, w3[3]*id3]);
                for q in 0..4 { dk[q] -= lv0[q]*w0[q] + lv1[q]*w1[q] + lv2[q]*w2[q] + lv3[q]*w3[q]; }
                sub_d[0] -= lv0[0]*w0[1] + lv1[0]*w1[1] + lv2[0]*w2[1] + lv3[0]*w3[1];
                sub_d[1] -= lv0[0]*w0[2] + lv1[0]*w1[2] + lv2[0]*w2[2] + lv3[0]*w3[2];
                sub_d[2] -= lv0[0]*w0[3] + lv1[0]*w1[3] + lv2[0]*w2[3] + lv3[0]*w3[3];
                sub_d[3] -= lv0[1]*w0[2] + lv1[1]*w1[2] + lv2[1]*w2[2] + lv3[1]*w3[2];
                sub_d[4] -= lv0[1]*w0[3] + lv1[1]*w1[3] + lv2[1]*w2[3] + lv3[1]*w3[3];
                sub_d[5] -= lv0[2]*w0[3] + lv1[2]*w1[3] + lv2[2]*w2[3] + lv3[2]*w3[3];
                for q in 0..4 {
                    l_x[c0 - l_off + q] = lv0[q]; l_x[c1 - l_off + q] = lv1[q]; l_x[c2 - l_off + q] = lv2[q]; l_x[c3 - l_off + q] = lv3[q];
                    bnd.observe_l(lv0[q]); bnd.observe_l(lv1[q]); bnd.observe_l(lv2[q]); bnd.observe_l(lv3[q]);
                }
                l_cur[i - base] = c0 + 4; l_cur[i + 1 - base] = c1 + 4; l_cur[i + 2 - base] = c2 + 4; l_cur[i + 3 - base] = c3 + 4;
                idx += 4; continue;
            }
        }
        let wi = y4[i - base]; y4[i - base] = [0.0; 4];
        let (sg, mut cg) = (l_p[i], l_cur[i - base]);
        while cg < l_p[i + 1] && (l_i[cg] as usize) < k { l_x[cg - l_off] = 0.0; cg += 1; }
        for (&r, &lv) in l_i[sg..cg].iter().zip(&l_x[sg - l_off..cg - l_off]) {
            let dst = &mut y4[r as usize - base];
            for q in 0..4 { dst[q] = fma_f64(-lv, wi[q], dst[q]); }
        }
        let inv_d = 1.0 / d[i - base];
        let lv = [wi[0] * inv_d, wi[1] * inv_d, wi[2] * inv_d, wi[3] * inv_d];
        for q in 0..4 { dk[q] -= lv[q] * wi[q]; }
        sub_d[0] -= lv[0]*wi[1]; sub_d[1] -= lv[0]*wi[2]; sub_d[2] -= lv[0]*wi[3];
        sub_d[3] -= lv[1]*wi[2]; sub_d[4] -= lv[1]*wi[3]; sub_d[5] -= lv[2]*wi[3];
        for q in 0..4 { if cg < l_p[i + 1] && (l_i[cg] as usize) == k + q { l_x[cg - l_off] = lv[q]; bnd.observe_l(lv[q]); cg += 1; } }
        l_cur[i - base] = cg; idx += 1;
    }
    let mut m4 = [[dk[0], 0.0, 0.0, 0.0], [sub_d[0], dk[1], 0.0, 0.0], [sub_d[1], sub_d[3], dk[2], 0.0], [sub_d[2], sub_d[4], sub_d[5], dk[3]]];
    let (mut pos, mut neg, mut zero, mut pert) = (0, 0, 0, 0);
    for a in 0..4 {
        if !m4[a][a].is_finite() { return Err(format!("SQD pivot {} became non-finite", k + a)); }
        let (v, dp, dn, dz, dpt) = classify_sqd_pivot(m4[a][a], sym.perm[k + a], pivot_tol, primal_guide, dual_start);
        d[k + a - base] = v; bnd.observe_d(v); pos += dp; neg += dn; zero += dz; pert += dpt;
        let mut cg = l_cur[k + a - base];
        for b in (a + 1)..4 {
            let lba = m4[b][a] / v; l_x[cg - l_off] = lba; bnd.observe_l(lba); cg += 1;
            for c in (a + 1)..=b { m4[b][c] -= lba * m4[c][a]; }
        }
        l_cur[k + a - base] = cg;
    }
    Ok((pos, neg, zero, pert, bnd))
}
