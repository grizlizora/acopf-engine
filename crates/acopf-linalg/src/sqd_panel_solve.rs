use crate::gmres_ws::FactorBounds;
use crate::sqd_factor::{classify_sqd_pivot, Inertia};
use crate::sqd_microkernel::rank4_scatter_into_y_offset;
use crate::sqd_panel_4col::factorize_4col_target_block;
use crate::sqd_symbolic::SqdSymbolic;

/// Supernodal 4×4 register-blocked left-looking SQD `LDL^T` over contiguous subtree range `[base, end)` (`#02`).
/// Operates directly on caller-owned split workspace slices (`0` heap allocations, `0` `unsafe`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn factorize_panel_range(
    sym: &SqdSymbolic, base: usize, end: usize, k_start: usize, k_end: usize,
    ap_vals: &[f64], l_x: &mut [f64], d: &mut [f64], l_cur: &mut [usize],
    y: &mut [f64], y4: &mut [[f64; 4]], pat: &mut [usize], flag: &mut [usize], epoch: &mut usize,
    pivot_tol: f64, primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(Inertia, usize, FactorBounds), String> {
    let (m, l_off) = (end - base, sym.l_p[base]);
    let (ap_p, ap_i, parent, l_p, l_i, snode_of) = (
        &sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.parent, &sym.l_p, &sym.l_i_u32, &sym.snodes.snode_of,
    );
    let (mut pos, mut neg, mut zero, mut pert, mut bnd) = (0usize, 0usize, 0usize, 0usize, FactorBounds::default());
    let mut k = k_start;

    while k < k_end {
        if k + 3 < k_end && snode_of[k] == snode_of[k + 3] {
            let (dp, dn, dz, dpt, b4) = factorize_4col_target_block(
                sym, base, end, k, l_off, ap_vals, l_x, d, l_cur, y4, pat, flag, epoch, pivot_tol, primal_guide, dual_start,
            )?;
            pos += dp; neg += dn; zero += dz; pert += dpt; bnd = bnd.merge(b4);
            k += 4; continue;
        }
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 { flag.fill(0); *epoch = 1; }
        let (mark, mut top) = (*epoch, m);
        y[k - base] = 0.0; flag[k - base] = mark;
        for p in ap_p[k]..ap_p[k + 1] {
            let mut i = ap_i[p];
            if i >= base && i <= k {
                y[i - base] += ap_vals[p];
                let mut len = 0usize;
                while flag[i - base] != mark {
                    pat[len] = i; len += 1; flag[i - base] = mark; i = parent[i];
                    if i == usize::MAX || i >= end || i < base { break; }
                }
                while len > 0 { len -= 1; top -= 1; pat[top] = pat[len]; }
            }
        }
        let mut dk = y[k - base]; y[k - base] = 0.0;
        let mut idx = top;
        while idx < m {
            let i = pat[idx];
            if idx + 3 < m && pat[idx + 1] == i + 1 && pat[idx + 2] == i + 2 && pat[idx + 3] == i + 3
                && i + 3 < k && snode_of[i] == snode_of[i + 3]
            {
                let (c0, c1, c2, c3) = (l_cur[i - base], l_cur[i + 1 - base], l_cur[i + 2 - base], l_cur[i + 3 - base]);
                let (p0, p1, p2, p3) = (l_p[i], l_p[i + 1], l_p[i + 2], l_p[i + 3]);
                let t = c3 - p3;
                if c0 < l_p[i + 1] && c3 < l_p[i + 4] && (l_i[c3] as usize) == k
                    && c0 - p0 == t + 3 && c1 - p1 == t + 2 && c2 - p2 == t + 1
                {
                    let y0 = y[i - base]; y[i - base] = 0.0; let s0 = p0 - l_off;
                    y[i + 1 - base] -= l_x[s0] * y0; y[i + 2 - base] -= l_x[s0 + 1] * y0; y[i + 3 - base] -= l_x[s0 + 2] * y0;
                    let y1 = y[i + 1 - base]; y[i + 1 - base] = 0.0; let s1 = p1 - l_off;
                    y[i + 2 - base] -= l_x[s1] * y1; y[i + 3 - base] -= l_x[s1 + 1] * y1;
                    let y2 = y[i + 2 - base]; y[i + 2 - base] = 0.0; let s2 = p2 - l_off;
                    y[i + 3 - base] -= l_x[s2] * y2;
                    let y3 = y[i + 3 - base]; y[i + 3 - base] = 0.0; let s3 = p3 - l_off;
                    if t > 0 {
                        rank4_scatter_into_y_offset(
                            &l_i[p3..c3], &l_x[s0 + 3..c0 - l_off], &l_x[s1 + 2..c1 - l_off],
                            &l_x[s2 + 1..c2 - l_off], &l_x[s3..c3 - l_off], [y0, y1, y2, y3], base, y,
                        );
                    }
                    let (l0, l1, l2, l3) = (y0 / d[i - base], y1 / d[i + 1 - base], y2 / d[i + 2 - base], y3 / d[i + 3 - base]);
                    dk -= l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3;
                    l_x[c0 - l_off] = l0; l_cur[i - base] = c0 + 1; l_x[c1 - l_off] = l1; l_cur[i + 1 - base] = c1 + 1;
                    l_x[c2 - l_off] = l2; l_cur[i + 2 - base] = c2 + 1; l_x[c3 - l_off] = l3; l_cur[i + 3 - base] = c3 + 1;
                    bnd.observe_l(l0); bnd.observe_l(l1); bnd.observe_l(l2); bnd.observe_l(l3);
                    idx += 4; continue;
                }
            }
            if idx + 1 < m && pat[idx + 1] == i + 1 && i + 1 < k && snode_of[i] == snode_of[i + 1] {
                let (c0, c1, p0, p1) = (l_cur[i - base], l_cur[i + 1 - base], l_p[i], l_p[i + 1]);
                let t = c1 - p1;
                if c0 < l_p[i + 1] && c1 < l_p[i + 2] && (l_i[c1] as usize) == k && c0 - p0 == t + 1 {
                    let y0 = y[i - base]; y[i - base] = 0.0; let s0 = p0 - l_off;
                    y[i + 1 - base] -= l_x[s0] * y0;
                    let y1 = y[i + 1 - base]; y[i + 1 - base] = 0.0; let s1 = p1 - l_off;
                    for q in 0..t { let r = l_i[p1 + q] as usize - base; y[r] -= l_x[s0 + 1 + q] * y0 + l_x[s1 + q] * y1; }
                    let (l0, l1) = (y0 / d[i - base], y1 / d[i + 1 - base]);
                    dk -= l0 * y0 + l1 * y1;
                    l_x[c0 - l_off] = l0; l_cur[i - base] = c0 + 1; l_x[c1 - l_off] = l1; l_cur[i + 1 - base] = c1 + 1;
                    bnd.observe_l(l0); bnd.observe_l(l1); idx += 2; continue;
                }
            }
            let yi = y[i - base]; y[i - base] = 0.0;
            let (sg, mut cg) = (l_p[i], l_cur[i - base]);
            while cg < l_p[i + 1] && (l_i[cg] as usize) < k { l_x[cg - l_off] = 0.0; cg += 1; }
            for (&row, &lv) in l_i[sg..cg].iter().zip(&l_x[sg - l_off..cg - l_off]) { y[row as usize - base] -= lv * yi; }
            let l_ki = yi / d[i - base]; dk -= l_ki * yi;
            l_x[cg - l_off] = l_ki; bnd.observe_l(l_ki); l_cur[i - base] = cg + 1; idx += 1;
        }
        if !dk.is_finite() { return Err(format!("SQD pivot {k} became non-finite")); }
        let (v, dp, dn, dz, dpt) = classify_sqd_pivot(dk, sym.perm[k], pivot_tol, primal_guide, dual_start);
        d[k - base] = v; bnd.observe_d(v); pos += dp; neg += dn; zero += dz; pert += dpt;
        k += 1;
    }
    for i in base..k_end {
        let mut cg = l_cur[i - base];
        while cg < l_p[i + 1] && (l_i[cg] as usize) < end { l_x[cg - l_off] = 0.0; cg += 1; }
        l_cur[i - base] = cg;
    }
    Ok((Inertia { pos, neg, zero }, pert, bnd))
}
