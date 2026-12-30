use crate::gmres_ws::FactorBounds;
use crate::sqd_etree_tasks::{EtreeTaskNode, SepMode, SqdSepScratch};
use crate::sqd_factor::Inertia;
use crate::sqd_panel_solve::factorize_panel_range;
use crate::sqd_sep_parallel::factorize_separator_parallel;
use crate::sqd_sep_sparse::factorize_separator_sparse;
use crate::sqd_symbolic::{SqdSymbolic, SqdWorkspace};

/// Zero-allocation recursive parallel SQD `LDL^T` over `sym.task_tree` using safe `split_at_mut` + `rayon::join`.
/// Supports BOTH exact (`primal_guide = None`) and modified-Cholesky guided (`Some((nx_free, pfloor))`) modes
/// with `0` heap allocations on subtrees & separators, `0` `memcpy`, and `0` `unsafe`.
pub fn factorize_parallel_dispatch(
    sym: &SqdSymbolic, ws: &mut SqdWorkspace, pivot_tol: f64,
    primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(Inertia, usize), String> {
    let n = sym.n;
    ws.ensure_for(sym);
    ws.l_cur.copy_from_slice(&sym.l_p[..n]);
    let mut epoch = ws.flag_epoch;
    let (inh, pert, bnd) = factorize_node(
        &sym.task_tree, sym, 0, &ws.ap_vals, &mut ws.l_x, &mut ws.d, &mut ws.l_cur,
        &mut ws.y, &mut ws.y4, &mut ws.pat, &mut ws.flag, &mut epoch, &mut ws.sep_bufs,
        pivot_tol, primal_guide, dual_start,
    )?;
    ws.flag_epoch = epoch;
    ws.bounds = bnd;
    if ws.inv_d.len() != n { ws.inv_d.resize(n, 0.0); }
    for j in 0..n { ws.inv_d[j] = 1.0 / ws.d[j]; }
    Ok((inh, pert))
}

#[allow(clippy::too_many_arguments)]
fn factorize_node(
    node: &EtreeTaskNode, sym: &SqdSymbolic, base: usize, ap_vals: &[f64],
    l_x: &mut [f64], d: &mut [f64], l_cur: &mut [usize],
    y: &mut [f64], y4: &mut [[f64; 4]], pat: &mut [usize], flag: &mut [usize], epoch: &mut usize,
    sep_bufs: &mut [SqdSepScratch], pivot_tol: f64,
    primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> Result<(Inertia, usize, FactorBounds), String> {
    match node {
        EtreeTaskNode::Leaf { start, end, .. } => factorize_panel_range(
            sym, *start, *end, *start, *end, ap_vals, l_x, d, l_cur,
            y, y4, pat, flag, epoch, pivot_tol, primal_guide, dual_start,
        ),
        EtreeTaskNode::Branch { left, right, sep_start, sep_end, sep_mode, .. } => {
            let (_, mid) = left.range();
            let l_off = sym.l_p[base];
            let (dl, dr_sep) = d.split_at_mut(mid - base);
            let (dr, _) = dr_sep.split_at_mut(*sep_start - mid);
            let (ll, lr_sep) = l_x.split_at_mut(sym.l_p[mid] - l_off);
            let (lr, _) = lr_sep.split_at_mut(sym.l_p[*sep_start] - sym.l_p[mid]);
            let (cl, cr_sep) = l_cur.split_at_mut(mid - base);
            let (cr, _) = cr_sep.split_at_mut(*sep_start - mid);
            let (yl, yr_sep) = y.split_at_mut(mid - base);
            let (yr, _) = yr_sep.split_at_mut(*sep_start - mid);
            let (y4l, y4r_sep) = y4.split_at_mut(mid - base);
            let (y4r, _) = y4r_sep.split_at_mut(*sep_start - mid);
            let (pl, pr_sep) = pat.split_at_mut(mid - base);
            let (pr, _) = pr_sep.split_at_mut(*sep_start - mid);
            let (fl, fr_sep) = flag.split_at_mut(mid - base);
            let (fr, _) = fr_sep.split_at_mut(*sep_start - mid);
            let (my_sep, rest_sep) = sep_bufs.split_at_mut(1);
            let (sep_l, sep_r) = rest_sep.split_at_mut(left.branch_count());
            let (mut ep_l, mut ep_r) = (*epoch, *epoch);

            let (res_l, res_r) = rayon::join(
                || factorize_node(left, sym, base, ap_vals, ll, dl, cl, yl, y4l, pl, fl, &mut ep_l, sep_l, pivot_tol, primal_guide, dual_start),
                || factorize_node(right, sym, mid, ap_vals, lr, dr, cr, yr, y4r, pr, fr, &mut ep_r, sep_r, pivot_tol, primal_guide, dual_start),
            );
            *epoch = ep_l.max(ep_r);
            let ((il, ptl, bl), (ir, ptr, br)) = (res_l?, res_r?);
            let (isep, ptsep, bsep) = if *sep_end == *sep_start {
                (Inertia::default(), 0, FactorBounds::default())
            } else {
                match sep_mode {
                    SepMode::DenseParallel => factorize_separator_parallel(
                        sym, base, *sep_start, *sep_end, ap_vals, l_x, d, l_cur,
                        &mut my_sep[0], pivot_tol, primal_guide, dual_start,
                    )?,
                    SepMode::SparseParallel => factorize_separator_sparse(
                        sym, base, *sep_start, *sep_end, ap_vals, l_x, d, l_cur,
                        y, pat, flag, epoch, &mut my_sep[0], pivot_tol, primal_guide, dual_start,
                    )?,
                    SepMode::Serial => factorize_panel_range(
                        sym, base, *sep_end, *sep_start, *sep_end, ap_vals, l_x, d, l_cur,
                        y, y4, pat, flag, epoch, pivot_tol, primal_guide, dual_start,
                    )?,
                }
            };
            Ok((
                Inertia { pos: il.pos + ir.pos + isep.pos, neg: il.neg + ir.neg + isep.neg, zero: il.zero + ir.zero + isep.zero },
                ptl + ptr + ptsep,
                bl.merge(br).merge(bsep),
            ))
        }
    }
}
