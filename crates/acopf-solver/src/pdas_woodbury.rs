use crate::nlp_eval::NlpEval;
use acopf_linalg::{
    gmres_ws::spmv_with_cache, norm_inf, pow2_scale, scale_vec_pow2, solve_gmres_ir_ws,
    GmresConfig, GmresWorkspace, Inertia, Pow2Scaling, SqdFactorView, SqdSymbolic, SqdWorkspace,
    SymCscMatrix, WoodburySolver,
};

pub use crate::pdas_eval::{build_pdas_diags_and_rhs_cond, recover_pdas_step_cond, W_ACT_BOX};

/// Zero-clone PDAS factor metadata (`#23`): borrows live `(sym, sqd_ws)` from `PdasKktWorkspace`.
pub struct PdasFactorCache {
    pub inertia: Inertia,
    pub scaling: Pow2Scaling,
    pub diag_weights: Vec<f64>,
    pub active_mask_ref: Vec<bool>,
    pub x_ref: Vec<f64>,
    pub chord_reuses: usize,
}

/// Zero-clone condensed Sparse-Reach Rank-k `WoodburySolver` using `build_sparse_inv_c_view` (`#23`),
/// with rank-2 updates for `cand_ineqs` flips and rank-1 bordered Schur for newly active ineqs.
#[allow(clippy::too_many_arguments)]
pub fn try_woodbury_step_cond(
    c: &PdasFactorCache, sym: &SqdSymbolic, sqd_ws: &SqdWorkspace, skkt: &SymCscMatrix,
    ji_ptr: &[usize], ev: &NlpEval, free_to_x: &[usize], x_to_free: &[Option<usize>],
    cand_ineqs: &[usize], ineq_to_cand: &[usize], new_mask: &[bool], new_diag: &[f64],
    rhs: &[f64], nx: usize, me: usize, mi: usize, gm_ws: &mut GmresWorkspace,
) -> Option<(Vec<f64>, Vec<(usize, f64)>)> {
    let (n, nx_free, nc) = (sym.n, free_to_x.len(), cand_ineqs.len());
    let k_max = (16 + (0.5 * (n as f64).sqrt()) as usize).clamp(16, 64);
    let (mut u_sparse, mut inv_c) = (Vec::<Vec<(usize, f64)>>::new(), Vec::<f64>::new());
    let mut bordered_new: Vec<(usize, Vec<(usize, f64)>, f64)> = Vec::new();
    let exps = &c.scaling.exponents;

    for (kf, &i) in free_to_x.iter().enumerate() {
        let flipped = new_mask[2 * i] != c.active_mask_ref[2 * i] || new_mask[2 * i + 1] != c.active_mask_ref[2 * i + 1];
        let diff = new_diag[kf] - c.diag_weights[kf];
        let fb_moved = diff.abs() > 0.5 * c.diag_weights[kf].abs().max(1e-2);
        if !flipped && !fb_moved { continue; }
        let s_diff = pow2_scale(diff, 2 * exps[kf]);
        if s_diff.abs() <= 1e-12 || !s_diff.is_finite() { continue; }
        let use_border = flipped && (new_mask[2 * i] || new_mask[2 * i + 1]) && rhs[kf].abs() < 1e-12;
        u_sparse.push(vec![(kf, pow2_scale(1.0, exps[kf]))]);
        inv_c.push(if use_border { 0.0 } else { 1.0 / diff });
        if u_sparse.len() > k_max { return None; }
    }

    let mut srhs = scale_vec_pow2(rhs, &c.scaling);
    for r in 0..mi {
        let now_act = new_mask[2 * nx + r];
        if now_act == c.active_mask_ref[2 * nx + r] { continue; }
        let mut a_s: Vec<(usize, f64)> = Vec::new();
        for p in ji_ptr[r]..ji_ptr[r + 1] {
            let (_, col, val) = ev.ji_triplets[p];
            let Some(kc) = x_to_free[col] else { continue; };
            let sv = pow2_scale(val, exps[kc]);
            if sv != 0.0 { a_s.push((kc, sv)); }
        }
        if a_s.is_empty() { continue; }
        let pos = ineq_to_cand[r];
        if pos == usize::MAX {
            if !now_act { continue; }
            let eps_b = 1e-6f64; // Exact Schur elimination of newly active ineq: K + (1/eps) a a^T
            for &(kc, sv) in &a_s { srhs[kc] -= (ev.c_i[r] / eps_b) * sv; }
            bordered_new.push((r, a_s.clone(), eps_b));
            u_sparse.push(a_s); inv_c.push(eps_b);
            if u_sparse.len() > k_max { return None; }
            continue;
        }
        let (row_kkt, s_sign) = (nx_free + me + pos, if now_act { 1.0 } else { -1.0 });
        let d_w = new_diag[row_kkt] - c.diag_weights[row_kkt];
        if d_w.abs() < 1e-9 { return None; }
        let b_val = pow2_scale(1.0, exps[row_kkt]);
        let mut u1: Vec<(usize, f64)> = a_s.iter().map(|&(kc, sv)| (kc, (s_sign / d_w) * sv)).collect();
        u1.push((row_kkt, b_val));
        u_sparse.push(u1); inv_c.push(1.0 / d_w);
        u_sparse.push(a_s); inv_c.push(-d_w);
        if u_sparse.len() > k_max { return None; }
    }

    if u_sparse.is_empty() {
        if c.chord_reuses >= 2 { return None; }
        let view = SqdFactorView { sym, ws: sqd_ws };
        let cfg = GmresConfig { tol: 1e-10, max_iters: 4, restart: 4 };
        let (rel, _) = solve_gmres_ir_ws(skkt, &view, &srhs, cfg, gm_ws, false);
        return (rel <= 1e-8 && norm_inf(&gm_ws.x).is_finite()).then(|| (scale_vec_pow2(&gm_ws.x, &c.scaling), Vec::new()));
    }

    let wb = WoodburySolver::build_sparse_inv_c_view(sym, sqd_ws, c.inertia, &u_sparse, &inv_c).ok()?;
    if wb.inertia.pos != nx_free || wb.inertia.neg != me + nc || wb.inertia.zero != 0 { return None; }
    let mut sx = wb.solve(&srhs);
    if !norm_inf(&sx).is_finite() { return None; }

    let b_norm = norm_inf(&srhs).max(1e-30);
    gm_ws.ensure(n, 4);
    for iter in 0..3 {
        spmv_with_cache(skkt, &sx, &mut gm_ws.r[..n], gm_ws.gpu_mode, &mut gm_ws.csr_cache);
        let r_vec = &mut gm_ws.r[..n];
        for (u, &ic) in u_sparse.iter().zip(&inv_c) {
            if ic == 0.0 { continue; }
            let w = u.iter().map(|&(idx, v)| v * sx[idx]).sum::<f64>() / ic;
            for &(idx, v) in u { r_vec[idx] += w * v; }
        }
        for i in 0..n { r_vec[i] = srhs[i] - r_vec[i]; }
        for (u, &ic) in u_sparse.iter().zip(&inv_c) {
            if ic == 0.0 && u.len() == 1 { r_vec[u[0].0] = sx[u[0].0]; }
        }
        if norm_inf(r_vec) / b_norm <= 1e-8 {
            let extra_dlam: Vec<(usize, f64)> = bordered_new.iter().map(|(r, a_s, eps_b)| {
                let dot: f64 = a_s.iter().map(|&(kc, sv)| sv * sx[kc]).sum();
                (*r, (dot + ev.c_i[*r]) / *eps_b)
            }).collect();
            return Some((scale_vec_pow2(&sx, &c.scaling), extra_dlam));
        }
        if iter == 2 { break; }
        let dsx = wb.solve(r_vec);
        for i in 0..n { sx[i] += dsx[i]; }
    }
    None
}
