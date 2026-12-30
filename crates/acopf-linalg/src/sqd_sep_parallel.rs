use crate::gmres_ws::FactorBounds;
use crate::sqd_blas3::{adaptive_panel_width, apply_panel_to_trailing_par, fma_f64};
use crate::sqd_etree_tasks::SqdSepScratch;
use crate::sqd_factor::{classify_sqd_pivot, Inertia};
use crate::sqd_microkernel::apply_panel_to_1col;
use crate::sqd_sep_phase_a::{prep_sub_range_par, solve_sep_phase_a};
use crate::sqd_symbolic::SqdSymbolic;
use rayon::prelude::*;

/// Zero-allocation 2-Phase bit-deterministic parallel dense separator `LDL^T` (`#01` / `#03` / `#08`):
/// - Phase A: flat `SepChunkBuf` + `8×` fine-grained work-stealing `L_sub z_k = A[sub, k]` + parallel Schur `S`.
/// - Phase B: adaptive-width (`[16, 48]`) C-stationary BLAS-3 panel + FLOP-balanced recursive `rayon::join`.
#[allow(clippy::too_many_arguments)]
pub fn factorize_separator_parallel(
    sym: &SqdSymbolic, base: usize, sep_start: usize, sep_end: usize,
    ap_vals: &[f64], l_x: &mut [f64], d: &mut [f64], l_cur: &mut [usize],
    sc: &mut SqdSepScratch, pivot_tol: f64, primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(Inertia, usize, FactorBounds), String> {
    let (m_sub, m_sep, l_off) = (sep_start - base, sep_end - sep_start, sym.l_p[base]);
    if m_sep == 0 { return Ok((Inertia::default(), 0, FactorBounds::default())); }
    let (ap_p, ap_i, l_p, l_i, mut bnd) = (&sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.l_p, &sym.l_i_u32, FactorBounds::default());
    let sub_x_len = l_p[sep_start] - l_off;

    let chunk_sz = solve_sep_phase_a(sym, base, sep_start, sep_end, ap_vals, &l_x[..sub_x_len], &d[..m_sub], &l_cur[..m_sub], sc);
    if sc.sub_sep_start.len() != m_sub { sc.sub_sep_start.resize(m_sub, 0); }
    prep_sub_range_par(base, 0, m_sub, sep_start as u32, l_p, l_i, &mut l_x[..sub_x_len], &mut l_cur[..m_sub], Some(&mut sc.sub_sep_start));
    for (ci, cbuf) in sc.chunks.iter().enumerate() {
        let c0 = ci * chunk_sz;
        for loc in 0..cbuf.out_p.len().saturating_sub(1) {
            let k = (sep_start + c0 + loc) as u32;
            for p in cbuf.out_p[loc]..cbuf.out_p[loc + 1] {
                let i = cbuf.out_i[p] as usize;
                let mut cg = l_cur[i - base];
                while cg < l_p[i + 1] && l_i[cg] < k { l_x[cg - l_off] = 0.0; cg += 1; }
                l_x[cg - l_off] = cbuf.out_l[p]; bnd.observe_l(cbuf.out_l[p]); l_cur[i - base] = cg + 1;
            }
        }
    }
    prep_sub_range_par(base, 0, m_sub, sep_end as u32, l_p, l_i, &mut l_x[..sub_x_len], &mut l_cur[..m_sub], None);

    // Phase A.2: parallel zero-fill + branchless `partition_point` Schur accumulation `S = A_sep - Z^T D^-1 Z`
    let sm_len = m_sep * m_sep;
    if sc.s_mat.len() != sm_len { sc.s_mat.resize(sm_len, 0.0); }
    let (l_sub_full, l_cur_sub_end, sub_ss, chunks_ro) = (&l_x[..sub_x_len], &l_cur[..m_sub], &sc.sub_sep_start[..], &sc.chunks[..]);
    let sep_start_u32 = sep_start as u32;
    sc.s_mat.par_chunks_mut(m_sep).enumerate().for_each(|(c, col_slice)| {
        col_slice[c..].fill(0.0);
        let k = sep_start + c;
        let k_u32 = k as u32;
        for p in ap_p[k]..ap_p[k + 1] { if ap_i[p] == k { col_slice[c] += ap_vals[p]; } }
        let cbuf = &chunks_ro[c / chunk_sz];
        let loc = c % chunk_sz;
        for p in cbuf.out_p[loc]..cbuf.out_p[loc + 1] {
            let i = cbuf.out_i[p] as usize;
            let zi = cbuf.out_z[p];
            let (sg, cg) = (sub_ss[i - base], l_cur_sub_end[i - base]);
            let rows = &l_i[sg..cg];
            let start_off = rows.partition_point(|&r| r < k_u32);
            let vals = &l_sub_full[sg + start_off - l_off..cg - l_off];
            for (&row, &lv) in rows[start_off..].iter().zip(vals) {
                col_slice[(row - sep_start_u32) as usize] = fma_f64(-lv, zi, col_slice[(row - sep_start_u32) as usize]);
            }
        }
    });
    for r_col in sep_start..sep_end {
        let r = r_col - sep_start;
        for p in ap_p[r_col]..ap_p[r_col + 1] {
            let c_row = ap_i[p];
            if c_row >= sep_start && c_row < r_col { sc.s_mat[(c_row - sep_start) * m_sep + r] += ap_vals[p]; }
        }
    }

    // Phase B: Roofline-adaptive panel width + left-looking `8×1` panel + FLOP-balanced BLAS-3 trailing update
    let (mut pos, mut neg, mut zero, mut pert) = (0usize, 0usize, 0usize, 0usize);
    if sc.d_sep.len() != m_sep { sc.d_sep.resize(m_sep, 0.0); }
    let pan_b = adaptive_panel_width(m_sep);
    let mut p0 = 0usize;
    while p0 < m_sep {
        let (p1, pb) = ((p0 + pan_b).min(m_sep), (p0 + pan_b).min(m_sep) - p0);
        for j in p0..p1 {
            if j > p0 {
                let (done, rest) = sc.s_mat.split_at_mut(j * m_sep);
                apply_panel_to_1col(&done[p0 * m_sep..j * m_sep], &sc.d_sep[p0..j], j - p0, m_sep, j, &mut rest[j..m_sep]);
            }
            let col_j = j * m_sep;
            let dk = sc.s_mat[col_j + j];
            if !dk.is_finite() { return Err(format!("SQD sep pivot {} non-finite", sep_start + j)); }
            let (v, dp, dn, dz, dpt) = classify_sqd_pivot(dk, sym.perm[sep_start + j], pivot_tol, primal_guide, dual_start);
            sc.d_sep[j] = v; bnd.observe_d(v); pos += dp; neg += dn; zero += dz; pert += dpt;
            let inv_d = 1.0 / v;
            for r in (j + 1)..m_sep { sc.s_mat[col_j + r] *= inv_d; }
        }
        if p1 < m_sep {
            let (left_part, right_part) = sc.s_mat.split_at_mut(p1 * m_sep);
            apply_panel_to_trailing_par(&left_part[p0 * m_sep..p1 * m_sep], &sc.d_sep[p0..p1], pb, m_sep, right_part, m_sep - p1, p1);
        }
        p0 = p1;
    }
    d[m_sub..m_sub + m_sep].copy_from_slice(&sc.d_sep);
    let sep_end_u32 = sep_end as u32;
    for c in 0..m_sep {
        let (sg, eg) = (l_p[sep_start + c], l_p[sep_start + c + 1]);
        let mut cur = sg;
        let col_off = c * m_sep;
        while cur < eg && l_i[cur] < sep_end_u32 {
            let lv = sc.s_mat[col_off + (l_i[cur] - sep_start_u32) as usize];
            l_x[cur - l_off] = lv; bnd.observe_l(lv);
            cur += 1;
        }
        l_cur[m_sub + c] = cur;
    }
    Ok((Inertia { pos, neg, zero }, pert, bnd))
}
