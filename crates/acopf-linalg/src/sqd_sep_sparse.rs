use crate::gmres_ws::FactorBounds;
use crate::sqd_etree_tasks::SqdSepScratch;
use crate::sqd_factor::{classify_sqd_pivot, Inertia};
use crate::sqd_microkernel::rank4_scatter_into_y_offset;
use crate::sqd_sep_phase_a::{prep_sub_range_par, solve_sep_phase_a};
use crate::sqd_symbolic::SqdSymbolic;

/// Sparse-parallel separator (`SepMode::SparseParallel`, `#07` / `#08`): Phase A solves `L[sub, sep]` in parallel;
/// Phase B factors ONLY the `[sep_start, sep_end)` diagonal block using already-computed `L[sub, sep]` & `Z[sub, sep]`.
#[allow(clippy::too_many_arguments)]
pub fn factorize_separator_sparse(
    sym: &SqdSymbolic, base: usize, sep_start: usize, sep_end: usize,
    ap_vals: &[f64], l_x: &mut [f64], d: &mut [f64], l_cur: &mut [usize],
    y: &mut [f64], pat: &mut [usize], flag: &mut [usize], epoch: &mut usize,
    sc: &mut SqdSepScratch, pivot_tol: f64, primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(Inertia, usize, FactorBounds), String> {
    let (m_sub, m_sep, l_off) = (sep_start - base, sep_end - sep_start, sym.l_p[base]);
    if m_sep == 0 { return Ok((Inertia::default(), 0, FactorBounds::default())); }
    let (ap_p, ap_i, parent, l_p, l_i) = (&sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.parent, &sym.l_p, &sym.l_i_u32);
    let (sub_x_len, mut bnd) = (l_p[sep_start] - l_off, FactorBounds::default());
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
                let lv = cbuf.out_l[p]; l_x[cg - l_off] = lv; bnd.observe_l(lv); l_cur[i - base] = cg + 1;
            }
        }
    }
    prep_sub_range_par(base, 0, m_sub, sep_end as u32, l_p, l_i, &mut l_x[..sub_x_len], &mut l_cur[..m_sub], None);
    y[..m_sep].fill(0.0);
    let (mut pos, mut neg, mut zero, mut pert) = (0usize, 0usize, 0usize, 0usize);
    for c in 0..m_sep {
        let (k, k_u32) = (sep_start + c, (sep_start + c) as u32);
        *epoch = epoch.wrapping_add(1); if *epoch == 0 { flag[..m_sep].fill(0); *epoch = 1; }
        let (mark, mut top, mut dk) = (*epoch, m_sep, 0.0f64);
        flag[c] = mark; y[c] = 0.0;
        let push_reach = |mut r: usize, pat: &mut [usize], flag: &mut [usize], top: &mut usize| {
            let mut len = 0usize;
            while flag[r - sep_start] != mark { pat[len] = r; len += 1; flag[r - sep_start] = mark; r = parent[r]; if r == usize::MAX || r >= k || r < sep_start { break; } }
            while len > 0 { len -= 1; *top -= 1; pat[*top] = pat[len]; }
        };
        for p in ap_p[k]..ap_p[k + 1] {
            let i = ap_i[p];
            if i == k { dk += ap_vals[p]; } else if i >= sep_start && i < k { y[i - sep_start] += ap_vals[p]; push_reach(i, pat, flag, &mut top); }
        }
        let (cbuf, loc) = (&sc.chunks[c / chunk_sz], c % chunk_sz);
        for p in cbuf.out_p[loc]..cbuf.out_p[loc + 1] {
            let (i, zi) = (cbuf.out_i[p] as usize, cbuf.out_z[p]);
            if zi == 0.0 { continue; }
            dk -= cbuf.out_l[p] * zi;
            let (sg, cg) = (sc.sub_sep_start[i - base], l_cur[i - base]);
            for q in sg..cg {
                let r_u32 = l_i[q]; if r_u32 >= k_u32 { break; }
                let lv = l_x[q - l_off]; if lv != 0.0 { let r = r_u32 as usize; y[r - sep_start] -= lv * zi; push_reach(r, pat, flag, &mut top); }
            }
        }
        let snode_of = &sym.snodes.snode_of;
        let mut idx = top;
        while idx < m_sep {
            let r0 = pat[idx];
            if idx + 3 < m_sep && pat[idx + 1] == r0 + 1 && pat[idx + 2] == r0 + 2 && pat[idx + 3] == r0 + 3 && snode_of[r0] == snode_of[r0 + 3] {
                let (s0, s1, s2, s3) = (l_p[r0], l_p[r0 + 1], l_p[r0 + 2], l_p[r0 + 3]);
                let (mut c0, mut c1, mut c2, mut c3) = (l_cur[r0 - base], l_cur[r0 + 1 - base], l_cur[r0 + 2 - base], l_cur[r0 + 3 - base]);
                while c0 < l_p[r0 + 1] && l_i[c0] < k_u32 { l_x[c0 - l_off] = 0.0; c0 += 1; }
                while c1 < l_p[r0 + 2] && l_i[c1] < k_u32 { l_x[c1 - l_off] = 0.0; c1 += 1; }
                while c2 < l_p[r0 + 3] && l_i[c2] < k_u32 { l_x[c2 - l_off] = 0.0; c2 += 1; }
                while c3 < l_p[r0 + 4] && l_i[c3] < k_u32 { l_x[c3 - l_off] = 0.0; c3 += 1; }
                let t = c3 - s3;
                if c0 - s0 == t + 3 && c1 - s1 == t + 2 && c2 - s2 == t + 1 {
                    let y0 = y[r0 - sep_start]; y[r0 - sep_start] = 0.0;
                    let y1 = y[r0 + 1 - sep_start] - l_x[s0 - l_off] * y0; y[r0 + 1 - sep_start] = 0.0;
                    let y2 = y[r0 + 2 - sep_start] - l_x[s0 + 1 - l_off] * y0 - l_x[s1 - l_off] * y1; y[r0 + 2 - sep_start] = 0.0;
                    let y3 = y[r0 + 3 - sep_start] - l_x[s0 + 2 - l_off] * y0 - l_x[s1 + 1 - l_off] * y1 - l_x[s2 - l_off] * y2; y[r0 + 3 - sep_start] = 0.0;
                    if t > 0 {
                        rank4_scatter_into_y_offset(
                            &l_i[s3..c3], &l_x[s0 + 3 - l_off..c0 - l_off], &l_x[s1 + 2 - l_off..c1 - l_off],
                            &l_x[s2 + 1 - l_off..c2 - l_off], &l_x[s3 - l_off..c3 - l_off], [y0, y1, y2, y3], sep_start, y,
                        );
                    }
                    for (q, (yq, cq)) in [(y0, c0), (y1, c1), (y2, c2), (y3, c3)].into_iter().enumerate() {
                        let rq = r0 + q; let l_kr = yq / d[rq - base]; dk -= l_kr * yq;
                        let mut cn = cq;
                        if cn < l_p[rq + 1] && l_i[cn] == k_u32 { l_x[cn - l_off] = l_kr; bnd.observe_l(l_kr); cn += 1; }
                        l_cur[rq - base] = cn;
                    }
                    idx += 4; continue;
                }
            }
            let r = r0;
            let yr = y[r - sep_start]; y[r - sep_start] = 0.0;
            let (sg, mut cg) = (l_p[r], l_cur[r - base]);
            while cg < l_p[r + 1] && l_i[cg] < k_u32 { l_x[cg - l_off] = 0.0; cg += 1; }
            for (&row, &lv) in l_i[sg..cg].iter().zip(&l_x[sg - l_off..cg - l_off]) { y[row as usize - sep_start] -= lv * yr; }
            let l_kr = yr / d[r - base]; dk -= l_kr * yr;
            if cg < l_p[r + 1] && l_i[cg] == k_u32 { l_x[cg - l_off] = l_kr; bnd.observe_l(l_kr); cg += 1; }
            l_cur[r - base] = cg; idx += 1;
        }
        if !dk.is_finite() { return Err(format!("SQD sep pivot {k} became non-finite")); }
        let (v, dp, dn, dz, dpt) = classify_sqd_pivot(dk, sym.perm[k], pivot_tol, primal_guide, dual_start);
        d[k - base] = v; bnd.observe_d(v); pos += dp; neg += dn; zero += dz; pert += dpt;
    }
    let sep_end_u32 = sep_end as u32;
    for c in 0..m_sep {
        let mut cg = l_cur[m_sub + c];
        while cg < l_p[sep_start + c + 1] && l_i[cg] < sep_end_u32 { l_x[cg - l_off] = 0.0; cg += 1; }
        l_cur[m_sub + c] = cg;
    }
    Ok((Inertia { pos, neg, zero }, pert, bnd))
}
