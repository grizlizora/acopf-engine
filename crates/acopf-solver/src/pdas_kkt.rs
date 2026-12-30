use crate::kkt_assembly::KktStep;
use crate::kkt_condense_rhs::insert_new_rows_perm;
use crate::kkt_reg::InertiaReg;
use crate::nlp_eval::NlpEval;
use crate::nlp_hessian::{accumulate_lagrangian_hessian_cached, HessianScratch};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::pdas_woodbury::{build_pdas_diags_and_rhs_cond, recover_pdas_step_cond, try_woodbury_step_cond, PdasFactorCache};
use acopf_linalg::{
    compute_pattern_hash, diag_needs_ruiz, factorize_numeric_in_place, ruiz_equilibrate_pow2,
    ruiz_equilibrate_pow2_warm, scale_sym_csc_pow2_into, scale_vec_pow2, solve_gmres_ir_ws,
    GmresConfig, GmresWorkspace, Inertia, Pow2Scaling, SqdFactorView, SqdSymbolic, SqdWorkspace,
    SymCscMatrix, TripletBuilder,
};

/// Persistent zero-clone condensed PDAS KKT workspace (`#23`).
#[derive(Default)]
pub struct PdasKktWorkspace {
    pub sym: Option<SqdSymbolic>, pub sqd_ws: Option<SqdWorkspace>, pub gmres_ws: GmresWorkspace,
    pub h_scratch: HessianScratch, pub scaling: Option<Pow2Scaling>, pub ruiz_norms: Vec<f64>,
    pub free_to_x: Vec<usize>, pub x_to_free: Vec<Option<usize>>, pub cand_ineqs: Vec<usize>,
    pub ineq_to_cand: Vec<usize>, pub cached_h_csc: Option<SymCscMatrix>, pub cached_h_slots: Vec<u32>,
    pub cached_csc: Option<SymCscMatrix>, pub cached_slots: Vec<u32>, pub cached_diag_slots: Vec<usize>,
    pub base_diag: Vec<f64>, pub scaled_csc: Option<SymCscMatrix>, pub lam_i_act: Vec<f64>,
    pub prev_cand_mask: Vec<bool>, pub reg: InertiaReg, pub scatter_hits: usize, pub rebuilds: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_pdas_kkt_step(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, active_mask: &[bool],
    flips: &[usize], kkt_res: f64, pws: &mut PdasKktWorkspace, cache: &mut Option<PdasFactorCache>,
) -> Result<(KktStep, bool), String> {
    let (nx, me, mi) = (model.nx, model.me, model.mi);
    if pws.x_to_free.len() != nx {
        pws.x_to_free = vec![None; nx]; pws.free_to_x.clear();
        for i in 0..nx { if !model.is_fixed[i] { pws.x_to_free[i] = Some(pws.free_to_x.len()); pws.free_to_x.push(i); } }
        pws.cand_ineqs.clear(); pws.ineq_to_cand = vec![usize::MAX; mi];
    }
    let (nx_free, eps_fb) = (pws.free_to_x.len(), (1e-3 * kkt_res).clamp(1e-12, 1e-4));

    if let (Some(c), Some(sym), Some(sqd_ws), Some(skkt), Some(h_mat)) = (cache.as_mut(), pws.sym.as_ref(), pws.sqd_ws.as_ref(), pws.scaled_csc.as_ref(), pws.cached_h_csc.as_ref()) {
        let n_cur = nx_free + me + pws.cand_ineqs.len();
        let k_max = (16 + (0.5 * (n_cur as f64).sqrt()) as usize).clamp(16, 64);
        let dx_ref = st.x.iter().zip(&c.x_ref).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        if flips.len() * 2 <= k_max && dx_ref < 5e-2 && c.diag_weights.len() == n_cur && sym.n == n_cur && (!flips.is_empty() || dx_ref < 5e-3) {
            let (diag_w, rhs) = build_pdas_diags_and_rhs_cond(model, st, ev, active_mask, eps_fb, &pws.free_to_x, &pws.cand_ineqs);
            if let Some((sol, extra_dlam)) = try_woodbury_step_cond(c, sym, sqd_ws, skkt, &model.ji_ptr, ev, &pws.free_to_x, &pws.x_to_free, &pws.cand_ineqs, &pws.ineq_to_cand, active_mask, &diag_w, &rhs, nx, me, mi, &mut pws.gmres_ws) {
                if flips.is_empty() { c.chord_reuses += 1; } else { c.chord_reuses = 0; }
                let step = recover_pdas_step_cond(model, st, ev, h_mat, active_mask, &pws.free_to_x, &pws.cand_ineqs, &sol, &extra_dlam);
                return Ok((step, true));
            }
        }
    }
    *cache = None;
    let mut appended = false;
    for r in 0..mi { if active_mask[2 * nx + r] && pws.ineq_to_cand[r] == usize::MAX { pws.ineq_to_cand[r] = pws.cand_ineqs.len(); pws.cand_ineqs.push(r); appended = true; } }
    let (nc, n_kkt) = (pws.cand_ineqs.len(), nx_free + me + pws.cand_ineqs.len());
    let (diag_w, rhs) = build_pdas_diags_and_rhs_cond(model, st, ev, active_mask, eps_fb, &pws.free_to_x, &pws.cand_ineqs);

    pws.lam_i_act.resize(mi, 0.0);
    for r in 0..mi { pws.lam_i_act[r] = if active_mask[2 * nx + r] { st.lam_i[r] } else { 0.0 }; }
    let mut tb_h = TripletBuilder::new(nx);
    accumulate_lagrangian_hessian_cached(model, &st.x, &st.lam_e, &pws.lam_i_act, &ev.branch_evals, &mut pws.h_scratch, None, true, &mut tb_h);
    if !pws.cached_h_csc.as_mut().is_some_and(|h| h.n == nx && tb_h.scatter_into(h, &pws.cached_h_slots)) {
        let (h_csc, h_slots) = tb_h.build_structural_with_map(); pws.cached_h_slots = h_slots; pws.cached_h_csc = Some(h_csc);
    }
    let h_mat = pws.cached_h_csc.as_ref().unwrap();
    let mut tb = TripletBuilder::new(n_kkt);
    for j in 0..nx { if let Some(kj) = pws.x_to_free[j] { for p in h_mat.col_ptr[j]..h_mat.col_ptr[j + 1] { if let Some(kr) = pws.x_to_free[h_mat.row_idx[p]] { tb.add_structural(kr, kj, h_mat.values[p]); } } } }
    for kf in 0..nx_free { tb.add_structural(kf, kf, diag_w[kf]); }
    for &(r, c, v) in &ev.je_triplets { if let Some(kc) = pws.x_to_free[c] { tb.add_structural(kc, nx_free + r, v); } }
    for r in 0..me { tb.add_structural(nx_free + r, nx_free + r, 0.0); }
    let mut cur_cand_mask = Vec::with_capacity(nc);
    for (pos, &r) in pws.cand_ineqs.iter().enumerate() {
        let is_act = active_mask[2 * nx + r]; cur_cand_mask.push(is_act);
        if is_act { for &(_, c, v) in &ev.ji_triplets[model.ji_ptr[r]..model.ji_ptr[r + 1]] { if let Some(kc) = pws.x_to_free[c] { tb.add_structural(kc, nx_free + me + pos, v); } } }
        tb.add_structural(nx_free + me + pos, nx_free + me + pos, diag_w[nx_free + me + pos]);
    }

    let pat_changed = appended || pws.prev_cand_mask != cur_cand_mask || pws.cached_csc.as_ref().map_or(true, |c| c.n != n_kkt);
    let scattered = !pat_changed && pws.cached_csc.as_mut().is_some_and(|c| tb.scatter_into(c, &pws.cached_slots));
    if scattered { pws.scatter_hits += 1; } else {
        let (csc, slots) = tb.build_structural_with_map();
        pws.cached_diag_slots = csc.diag_slots(); pws.cached_slots = slots; pws.prev_cand_mask = cur_cand_mask;
        pws.cached_csc = Some(csc); pws.rebuilds += 1;
    }
    let (work_kkt, diag_slots) = (pws.cached_csc.as_mut().unwrap(), &pws.cached_diag_slots);
    pws.base_diag.resize(n_kkt, 0.0);
    for (i, &s) in diag_slots.iter().enumerate() { pws.base_diag[i] = work_kkt.values.get(s).copied().unwrap_or(0.0); }
    if !scattered || pws.sym.as_ref().map_or(true, |s| s.n != n_kkt) {
        let pat_hash = compute_pattern_hash(&work_kkt.col_ptr, &work_kkt.row_idx);
        if pws.sym.as_ref().map_or(true, |s| s.n != n_kkt || s.pattern_hash != pat_hash) {
            let sym = if let Some(prev) = pws.sym.as_ref().filter(|s| n_kkt > s.n) { SqdSymbolic::analyze_with_perm(work_kkt, insert_new_rows_perm(prev, work_kkt, n_kkt)) } else { SqdSymbolic::analyze(work_kkt) };
            pws.sqd_ws = Some(SqdWorkspace::new(&sym)); pws.sym = Some(sym); pws.scaling = None;
        }
    }
    let sc = pws.scaled_csc.get_or_insert_with(|| SymCscMatrix { n: n_kkt, col_ptr: Vec::new(), row_idx: Vec::new(), values: Vec::new(), pattern_hash: 0 });
    if !scattered || sc.n != n_kkt || sc.values.len() != work_kkt.values.len() {
        sc.n = n_kkt; sc.col_ptr.clear(); sc.col_ptr.extend_from_slice(&work_kkt.col_ptr);
        sc.row_idx.clear(); sc.row_idx.extend_from_slice(&work_kkt.row_idx); sc.values.resize(work_kkt.values.len(), 0.0); sc.pattern_hash = work_kkt.pattern_hash;
    }

    let (mut delta_h, mut delta_c) = pws.reg.init_attempt(1e-10, kkt_res);
    for attempt in 0..10 {
        for kf in 0..nx_free { work_kkt.values[diag_slots[kf]] = pws.base_diag[kf] + delta_h; }
        let dc_e = delta_c.max(1e-10);
        for r in 0..me { work_kkt.values[diag_slots[nx_free + r]] = pws.base_diag[nx_free + r] - dc_e; }
        for pos in 0..nc { work_kkt.values[diag_slots[nx_free + me + pos]] = pws.base_diag[nx_free + me + pos] - delta_c; }
        if pws.scaling.as_ref().map_or(true, |sc| sc.exponents.len() != n_kkt) { pws.scaling = Some(ruiz_equilibrate_pow2(work_kkt, 8)); }
        else if diag_needs_ruiz(&work_kkt.values, diag_slots, pws.scaling.as_ref().unwrap()) { ruiz_equilibrate_pow2_warm(work_kkt, pws.scaling.as_mut().unwrap(), 2, &mut pws.ruiz_norms); }
        let (scaling, sym, sqd_ws) = (pws.scaling.as_ref().unwrap(), pws.sym.as_ref().unwrap(), pws.sqd_ws.as_mut().unwrap());
        sqd_ws.ensure_for(sym); sym.pattern.scatter_scaled_pow2_into(&work_kkt.values, scaling, &mut sqd_ws.ap_vals);
        let inh = factorize_numeric_in_place(sym, sqd_ws, 1e-14)?;
        let l_ok = attempt >= 4 || sqd_ws.l_x.iter().all(|v| v.abs() <= 1e7);
        if inh.pos == nx_free && inh.neg == me + nc && inh.zero == 0 && l_ok {
            pws.reg.record_success(delta_h, 1e-10);
            let skkt = pws.scaled_csc.as_mut().unwrap();
            scale_sym_csc_pow2_into(work_kkt, scaling, &mut skkt.values);
            let srhs = scale_vec_pow2(&rhs, scaling);
            solve_gmres_ir_ws(skkt, &SqdFactorView { sym, ws: sqd_ws }, &srhs, GmresConfig { tol: 1e-11, max_iters: 8, restart: 4 }, &mut pws.gmres_ws, false);
            let step = recover_pdas_step_cond(model, st, ev, pws.cached_h_csc.as_ref().unwrap(), active_mask, &pws.free_to_x, &pws.cand_ineqs, &scale_vec_pow2(&pws.gmres_ws.x, scaling), &[]);
            *cache = Some(PdasFactorCache { inertia: inh, scaling: scaling.clone(), diag_weights: diag_w, active_mask_ref: active_mask.to_vec(), x_ref: st.x.clone(), chord_reuses: 0 });
            return Ok((step, false));
        }
        let inh_eff = if !l_ok && inh.zero == 0 && inh.pos == nx_free { Inertia { pos: nx_free.saturating_sub(1), neg: me + nc + 1, zero: 0 } } else { inh };
        (delta_h, delta_c) = pws.reg.next_attempt(attempt, inh_eff, nx_free, me + nc, delta_h, delta_c, 1e-10, kkt_res);
    }
    Err("PDAS SQD inertia correction exhausted".into())
}
