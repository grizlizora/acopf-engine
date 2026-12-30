use crate::sqd_blas3::fma_f64;
use crate::sqd_etree_tasks::EtreeTaskNode;
use crate::sqd_symbolic::SqdSymbolic;

const MAX_PAR_DEPTH: usize = 3;

fn spill_sub_len(node: &EtreeTaskNode, anc_len: usize, depth: usize) -> usize {
    if let EtreeTaskNode::Branch { left, right, sep_start, sep_end, .. } = node {
        if depth < MAX_PAR_DEPTH { let need = anc_len + (*sep_end - *sep_start); return 2 * need + spill_sub_len(left, need, depth + 1) + spill_sub_len(right, need, depth + 1); }
    }
    0
}

/// Tree-parallel supernodal forward/backward `L D L^T` solve (`#05`/`M3`/`WP-D`: zero-alloc spill, `inv_d`, `l_loc_end`).
pub(crate) fn solve_ldl_tree_par(sym: &SqdSymbolic, l_x: &[f64], d: &[f64], inv_d: &[f64], rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
    let n = sym.n;
    let use_par = sym.leaf_count >= 2 && sym.nnz_l() >= 250_000 && rayon::current_num_threads() > 1;
    let (x, spill_opt) = if buf.len() >= n + sym.fwd_spill_len { let (x, sp) = buf.split_at_mut(n); (x, Some(sp)) } else { (&mut buf[..n], None) };
    for (new_i, &old_i) in sym.perm.iter().enumerate() { x[new_i] = rhs[old_i]; }
    if use_par {
        let mut fallback = if spill_opt.is_none() { vec![0.0; sym.fwd_spill_len] } else { Vec::new() };
        let mut sp_anc: [(usize, usize, usize); 8] = [(0, 0, 0); 8];
        fwd_node(&sym.task_tree, sym, l_x, 0, x, &mut [], spill_opt.unwrap_or(&mut fallback), &mut sp_anc, 0, 0);
        if inv_d.len() == n { for j in 0..n { x[j] *= inv_d[j]; } } else { for j in 0..n { x[j] /= d[j]; } }
        let mut anc: [(usize, &[f64]); 8] = [(0, &[]); 8];
        bwd_node(&sym.task_tree, sym, l_x, 0, x, &mut anc, 0);
    } else {
        fwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, 0, n, x, 0, &mut [], &[]);
        if inv_d.len() == n { for j in 0..n { x[j] *= inv_d[j]; } } else { for j in 0..n { x[j] /= d[j]; } }
        bwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, 0, n, x, 0, &[]);
    }
    for (new_i, &old_i) in sym.perm.iter().enumerate() { out[old_i] = x[new_i]; }
}

#[inline(always)] fn add_spill(r: usize, dv: f64, sp: &mut [f64], sp_map: &[(usize, usize, usize)]) { for &(ab, alen, off) in sp_map.iter().rev() { if r >= ab && r < ab + alen { sp[off + (r - ab)] -= dv; return; } } }
#[inline(always)] fn read_anc(r: usize, anc: &[(usize, &[f64])]) -> f64 { for &(ab, sl) in anc.iter().rev() { if r >= ab && r < ab + sl.len() { return sl[r - ab]; } } 0.0 }

#[inline] #[allow(clippy::too_many_arguments)]
fn fwd_range_sn(l_p: &[usize], l_i: &[u32], l_x: &[f64], snode_of: &[usize], l_loc_end: &[u32], c_start: usize, c_end: usize, x_loc: &mut [f64], base: usize, sp: &mut [f64], sp_map: &[(usize, usize, usize)]) {
    let (all_local, mut j) = (sp_map.is_empty(), c_start);
    while j < c_end {
        if j + 3 < c_end && snode_of[j] == snode_of[j + 3] {
            let (p0, p1, p2, p3, p4) = (l_p[j], l_p[j + 1], l_p[j + 2], l_p[j + 3], l_p[j + 4]);
            let t = p4 - p3;
            if p1 - p0 == t + 3 && p2 - p1 == t + 2 && p3 - p2 == t + 1 {
                let x0 = x_loc[j - base];
                if x0 != 0.0 { x_loc[j + 1 - base] = fma_f64(-l_x[p0], x0, x_loc[j + 1 - base]); x_loc[j + 2 - base] = fma_f64(-l_x[p0 + 1], x0, x_loc[j + 2 - base]); x_loc[j + 3 - base] = fma_f64(-l_x[p0 + 2], x0, x_loc[j + 3 - base]); }
                let x1 = x_loc[j + 1 - base]; if x1 != 0.0 { x_loc[j + 2 - base] = fma_f64(-l_x[p1], x1, x_loc[j + 2 - base]); x_loc[j + 3 - base] = fma_f64(-l_x[p1 + 1], x1, x_loc[j + 3 - base]); }
                let x2 = x_loc[j + 2 - base]; if x2 != 0.0 { x_loc[j + 3 - base] = fma_f64(-l_x[p2], x2, x_loc[j + 3 - base]); }
                let x3 = x_loc[j + 3 - base];
                if x0 != 0.0 || x1 != 0.0 || x2 != 0.0 || x3 != 0.0 {
                    let (rows, s0, s1, s2, s3) = (&l_i[p3..p4], &l_x[p0 + 3..p1], &l_x[p1 + 2..p2], &l_x[p2 + 1..p3], &l_x[p3..p4]);
                    let k_loc = if all_local { t } else { (l_loc_end[j + 3] as usize).min(t) };
                    for k in 0..k_loc { x_loc[rows[k] as usize - base] -= fma_f64(s0[k], x0, fma_f64(s1[k], x1, fma_f64(s2[k], x2, s3[k] * x3))); }
                    for k in k_loc..t { add_spill(rows[k] as usize, fma_f64(s0[k], x0, fma_f64(s1[k], x1, fma_f64(s2[k], x2, s3[k] * x3))), sp, sp_map); }
                }
                j += 4; continue;
            }
        }
        let xj = x_loc[j - base];
        if xj != 0.0 {
            let (rows, vals) = (&l_i[l_p[j]..l_p[j + 1]], &l_x[l_p[j]..l_p[j + 1]]);
            let k_loc = if all_local { rows.len() } else { (l_loc_end[j] as usize).min(rows.len()) };
            for k in 0..k_loc { x_loc[rows[k] as usize - base] = fma_f64(-vals[k], xj, x_loc[rows[k] as usize - base]); }
            for k in k_loc..rows.len() { add_spill(rows[k] as usize, vals[k] * xj, sp, sp_map); }
        }
        j += 1;
    }
}

#[inline] #[allow(clippy::too_many_arguments)]
fn bwd_range_sn(l_p: &[usize], l_i: &[u32], l_x: &[f64], snode_of: &[usize], l_loc_end: &[u32], c_start: usize, c_end: usize, x_loc: &mut [f64], base: usize, anc: &[(usize, &[f64])]) {
    let (all_local, mut j) = (anc.is_empty(), c_end);
    while j > c_start {
        if j >= c_start + 4 && snode_of[j - 4] == snode_of[j - 1] {
            let k0 = j - 4;
            let (p0, p1, p2, p3, p4) = (l_p[k0], l_p[k0 + 1], l_p[k0 + 2], l_p[k0 + 3], l_p[k0 + 4]);
            let t = p4 - p3;
            if p1 - p0 == t + 3 && p2 - p1 == t + 2 && p3 - p2 == t + 1 {
                let (mut s0, mut s1, mut s2, mut s3) = (x_loc[k0 - base], x_loc[k0 + 1 - base], x_loc[k0 + 2 - base], x_loc[k0 + 3 - base]);
                let (rows, v0, v1, v2, v3) = (&l_i[p3..p4], &l_x[p0 + 3..p1], &l_x[p1 + 2..p2], &l_x[p2 + 1..p3], &l_x[p3..p4]);
                let k_loc = if all_local { t } else { (l_loc_end[k0 + 3] as usize).min(t) };
                for q in 0..k_loc { let xr = x_loc[rows[q] as usize - base]; s0 = fma_f64(-v0[q], xr, s0); s1 = fma_f64(-v1[q], xr, s1); s2 = fma_f64(-v2[q], xr, s2); s3 = fma_f64(-v3[q], xr, s3); }
                for q in k_loc..t { let xr = read_anc(rows[q] as usize, anc); s0 = fma_f64(-v0[q], xr, s0); s1 = fma_f64(-v1[q], xr, s1); s2 = fma_f64(-v2[q], xr, s2); s3 = fma_f64(-v3[q], xr, s3); }
                s2 = fma_f64(-l_x[p2], s3, s2); s1 = fma_f64(-l_x[p1 + 1], s3, fma_f64(-l_x[p1], s2, s1));
                s0 = fma_f64(-l_x[p0 + 2], s3, fma_f64(-l_x[p0 + 1], s2, fma_f64(-l_x[p0], s1, s0)));
                x_loc[k0 - base] = s0; x_loc[k0 + 1 - base] = s1; x_loc[k0 + 2 - base] = s2; x_loc[k0 + 3 - base] = s3;
                j -= 4; continue;
            }
        }
        j -= 1; let mut s = x_loc[j - base];
        let (rows, vals) = (&l_i[l_p[j]..l_p[j + 1]], &l_x[l_p[j]..l_p[j + 1]]);
        let k_loc = if all_local { rows.len() } else { (l_loc_end[j] as usize).min(rows.len()) };
        for q in 0..k_loc { s = fma_f64(-vals[q], x_loc[rows[q] as usize - base], s); }
        for q in k_loc..rows.len() { s = fma_f64(-vals[q], read_anc(rows[q] as usize, anc), s); }
        x_loc[j - base] = s;
    }
}

#[allow(clippy::too_many_arguments)]
fn fwd_node(node: &EtreeTaskNode, sym: &SqdSymbolic, l_x: &[f64], base: usize, x: &mut [f64], sp: &mut [f64], spill: &mut [f64], sp_map: &mut [(usize, usize, usize); 8], n_anc: usize, depth: usize) {
    match node {
        EtreeTaskNode::Leaf { start, end, .. } => fwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, *start, *end, x, base, sp, &sp_map[..n_anc]),
        EtreeTaskNode::Branch { left, right, sep_start, sep_end, .. } => {
            if depth >= MAX_PAR_DEPTH { fwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, left.range().0, *sep_end, x, base, sp, &sp_map[..n_anc]); return; }
            let (_, mid) = left.range();
            let (xl, x_rest) = x.split_at_mut(mid - base); let (xr, x_sep) = x_rest.split_at_mut(*sep_start - mid);
            let (m_sep, anc_len) = (x_sep.len(), sp.len()); let need = anc_len + m_sep;
            let (l_sp, rem) = spill.split_at_mut(need); let (r_sp, rem) = rem.split_at_mut(need);
            l_sp.fill(0.0); r_sp.fill(0.0);
            let (sub_l, sub_r) = rem.split_at_mut(spill_sub_len(left, need, depth + 1));
            let (mut ml, mut mr) = (*sp_map, *sp_map); ml[n_anc] = (*sep_start, m_sep, anc_len); mr[n_anc] = (*sep_start, m_sep, anc_len);
            rayon::join(|| fwd_node(left, sym, l_x, base, xl, l_sp, sub_l, &mut ml, n_anc + 1, depth + 1), || fwd_node(right, sym, l_x, mid, xr, r_sp, sub_r, &mut mr, n_anc + 1, depth + 1));
            for i in 0..m_sep { x_sep[i] = (x_sep[i] + l_sp[anc_len + i]) + r_sp[anc_len + i]; }
            for i in 0..anc_len { sp[i] = (sp[i] + l_sp[i]) + r_sp[i]; }
            fwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, *sep_start, *sep_end, x_sep, *sep_start, sp, &sp_map[..n_anc]);
        }
    }
}
fn bwd_node<'a>(node: &EtreeTaskNode, sym: &SqdSymbolic, l_x: &[f64], base: usize, x: &'a mut [f64], anc: &mut [(usize, &'a [f64]); 8], depth: usize) {
    match node {
        EtreeTaskNode::Leaf { start, end, .. } => bwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, *start, *end, x, base, &anc[..depth]),
        EtreeTaskNode::Branch { left, right, sep_start, sep_end, .. } => {
            if depth >= MAX_PAR_DEPTH { bwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, left.range().0, *sep_end, x, base, &anc[..depth]); return; }
            let (_, mid) = left.range();
            let (xl, x_rest) = x.split_at_mut(mid - base); let (xr, x_sep) = x_rest.split_at_mut(*sep_start - mid);
            bwd_range_sn(&sym.l_p, &sym.l_i_u32, l_x, &sym.snodes.snode_of, &sym.l_loc_end, *sep_start, *sep_end, x_sep, *sep_start, &anc[..depth]);
            let (mut anc_l, mut anc_r) = (*anc, *anc); anc_l[depth] = (*sep_start, &*x_sep); anc_r[depth] = (*sep_start, &*x_sep);
            rayon::join(|| bwd_node(left, sym, l_x, base, xl, &mut anc_l, depth + 1), || bwd_node(right, sym, l_x, mid, xr, &mut anc_r, depth + 1));
        }
    }
}
