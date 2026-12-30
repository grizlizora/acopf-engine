use crate::kkt_condense::{build_condensed_kkt_triplets_from_map, build_condensed_rhs_into, recover_condensed_step_into};
use crate::kkt_reg::{diagnose_pivots, InertiaReg};
use crate::kkt_scatter::{scatter_condensed_kkt_into, update_condense_map_scaled};
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::{adaptive_gmres_tol, diag_needs_ruiz, factorize_numeric_sqd, factorize_numeric_sqd_guided, is_tier0_well_conditioned_bounds, parallel_spmv_nnz_threshold, ruiz_equilibrate_pow2, ruiz_equilibrate_pow2_warm_csr_buf, scale_sym_csc_pow2_into, scale_vec_pow2_into, solve_gmres_ir_ws, sync_csr_scaled_pow2_buf, GmresConfig, Inertia, SqdFactorView, SqdSymbolic, SqdWorkspace};
pub use crate::kkt_condense::{try_reuse_factored_kkt, KktSession, KktStep};

#[derive(Debug, Clone, Copy)]
pub struct FactoredKkt {
    pub n_kkt: usize, pub nx_free: usize, pub delta_h: f64, pub delta_c: f64, pub dh_gen: f64, pub mu: f64,
    pub kkt_res: f64, pub prox_rho: f64, pub skip_ir: bool, pub local_unreg: bool, pub guided_pert: bool,
    pub unreg_reverted: bool, pub last_fallback: bool, pub reused: bool, pub gm_tol: f64,
}

pub(crate) fn sync_kkt_operator(sess: &mut KktSession) {
    let (work_kkt, scaling) = (sess.cached_csc.as_ref().unwrap(), sess.scaling.as_ref().unwrap());
    if work_kkt.values.len() >= parallel_spmv_nnz_threshold() && sess.gmres_ws.gpu_mode == acopf_core::GpuMode::Cpu && work_kkt.pattern_hash != 0 { sync_csr_scaled_pow2_buf(work_kkt, scaling, &mut sess.gmres_ws.csr_cache, &mut sess.gmres_ws.p2_buf); sess.gmres_ws.csr_presynced = true; }
    else { sess.gmres_ws.csr_presynced = false; scale_sym_csc_pow2_into(work_kkt, scaling, &mut sess.scaled_csc.as_mut().unwrap().values); }
}

#[allow(clippy::too_many_arguments)]
pub fn factorize_sqd_kkt(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, mu: f64, kkt_res: f64,
    prox_rho: f64, deadbeat_dh: f64, reg: &mut InertiaReg, sess: &mut KktSession,
) -> Result<FactoredKkt, String> {
    let pat_changed = update_condense_map_scaled(model, st, ev, &sess.raw_diag, &mut sess.cond_map, &mut sess.ineq_condensed, &mut sess.exp_ineqs);
    sess.hessian_evals += 1;
    let (n_kkt, nx_free, m_dual, v_end) = (sess.cond_map.n_kkt, sess.cond_map.nx_free, model.me + sess.cond_map.exp_ineqs.len(), 2 * model.nb);
    let scattered = !pat_changed && sess.cached_csc.as_mut().is_some_and(|c| scatter_condensed_kkt_into(model, st, ev, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch, c, &sess.cached_slots));
    if scattered { sess.scatter_hits += 1; } else {
        let tb = build_condensed_kkt_triplets_from_map(model, st, ev, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch);
        let (csc, slots) = tb.build_structural_with_map();
        sess.cached_diag_slots = csc.diag_slots(); sess.cached_slots = slots; sess.scaled_csc = Some(csc.clone()); sess.cached_csc = Some(csc);
    }
    let work_kkt = sess.cached_csc.as_mut().unwrap();
    let diag_slots = &sess.cached_diag_slots;
    if sess.base_diag.len() != n_kkt { sess.base_diag.resize(n_kkt, 0.0); }
    for (i, &s) in diag_slots.iter().enumerate() { sess.base_diag[i] = work_kkt.values.get(s).copied().unwrap_or(0.0); }
    if sess.raw_diag.len() != nx_free { sess.raw_diag.resize(nx_free, 0.0); }
    for (kf, &i) in sess.cond_map.free_to_x.iter().enumerate() {
        let mut h = sess.base_diag[kf];
        if model.has_lb[i] { h -= st.z_l[i] / (st.x[i] - model.lb[i]).max(1e-15); }
        if model.has_ub[i] { h -= st.z_u[i] / (model.ub[i] - st.x[i]).max(1e-15); }
        sess.raw_diag[kf] = h;
    }
    for r in 0..model.mi { if sess.ineq_condensed[r] { let sig = sess.cond_map.sigma_i[r]; for &(_, c, v) in &ev.ji_triplets[sess.cond_map.ji_ptr[r]..sess.cond_map.ji_ptr[r + 1]] { if let Some(kc) = sess.cond_map.x_to_kkt[c] { sess.raw_diag[kc] -= sig * v * v; } } } }
    if sess.sym.as_ref().map_or(true, |s| s.n != n_kkt || s.pattern_hash != work_kkt.pattern_hash) {
        let sym = if let Some(prev) = sess.sym.as_ref().filter(|s| n_kkt > s.n) { SqdSymbolic::analyze_with_perm(work_kkt, crate::kkt_condense_rhs::insert_new_rows_perm(prev, work_kkt, n_kkt)) } else { sess.nd_analyses += 1; SqdSymbolic::analyze(work_kkt) };
        sess.sqd_ws = Some(SqdWorkspace::new(&sym)); sess.sym = Some(sym); sess.scaling = None; sess.symbolic_analyses += 1;
    }
    let rho_prox = ((1e-8 * prox_rho * mu.sqrt()).clamp(0.0, 1e-4)).max(deadbeat_dh);
    let (mut delta_h, mut delta_c) = reg.init_attempt(rho_prox, mu);
    let endgame = mu < 1e-6 && kkt_res < 1e-2;
    let pert_cap = if endgame { ((0.5 * (nx_free as f64).sqrt()).ceil() as usize).clamp(32, 256) } else { ((0.5 * (nx_free as f64).sqrt()).ceil() as usize).clamp(16, 128) };
    let (gm_tol, want_guided) = (adaptive_gmres_tol(mu, kkt_res), (kkt_res < sess.cal.guided_kkt_gate && mu < 1e-4) || (reg.reg_streak >= 2 && reg.delta_w_last >= 1e-2 && mu < 1e-1));
    let (gen_floor, mut gen_bad_seen) = ((1e-4 * mu.sqrt()).clamp(1e-8, 1e-5), false);
    for attempt in 0..16 {
        let (use_guided, dh_eff) = (attempt == 0 && want_guided && deadbeat_dh == 0.0 && delta_h <= rho_prox + 1e-15, delta_h.max(1e-12));
        let dh_gen = if gen_bad_seen { dh_eff } else { dh_eff.min(gen_floor.max(kkt_res.clamp(1e-8, 1e-3))) };
        for i in 0..nx_free { let s = diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] + if sess.cond_map.free_to_x[i] < v_end { dh_eff } else { dh_gen }; } }
        for i in nx_free..n_kkt { let s = diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] - delta_c; } }
        if sess.scaling.as_ref().map_or(true, |sc| sc.exponents.len() != n_kkt) { sess.scaling = Some(ruiz_equilibrate_pow2(work_kkt, 6)); sess.ruiz_norms.resize(n_kkt, 0.0); }
        else if attempt == 0 || diag_needs_ruiz(&work_kkt.values, diag_slots, sess.scaling.as_ref().unwrap()) {
            let csr_v = sess.gmres_ws.csr_cache.as_ref().filter(|(ch, v)| *ch != 0 && *ch == work_kkt.pattern_hash && v.n == n_kkt).map(|(_, v)| v);
            ruiz_equilibrate_pow2_warm_csr_buf(work_kkt, csr_v, sess.scaling.as_mut().unwrap(), 2, &mut sess.ruiz_norms, &mut sess.gmres_ws.p2_buf);
        }
        let (scaling, sym, sqd_ws) = (sess.scaling.as_ref().unwrap(), sess.sym.as_ref().unwrap(), sess.sqd_ws.as_mut().unwrap());
        sqd_ws.ensure_for(sym);
        sym.pattern.scatter_scaled_pow2_into(&work_kkt.values, scaling, &mut sqd_ws.ap_vals);
        sess.factor_calls += 1;
        let pfloor = if endgame { (1e-3 * mu.sqrt()).clamp(1e-8, 1e-6) } else { (1e-2 * mu.sqrt()).clamp(1e-8, 1e-2) };
        let (inh, pert) = if use_guided { factorize_numeric_sqd_guided(sym, sqd_ws, nx_free, 1e-14, pfloor)? }
            else if delta_c == 0.0 { (factorize_numeric_sqd(sym, sqd_ws, nx_free, 1e-14)?, 0) }
            else { (acopf_linalg::factorize_numeric_in_place(sym, sqd_ws, 1e-14)?, 0) };
        if inh.pos == nx_free && inh.neg == m_dual && inh.zero == 0 && pert <= pert_cap {
            reg.record_success(delta_h, rho_prox); reg.record_dual_reg(delta_c); sess.last_reg = reg.clone();
            let local_unreg = deadbeat_dh == 0.0 && dh_eff <= 1e-2 && (((dh_eff >= 1e-4 || pert > 0) && kkt_res < 0.25 && mu < 1e-4) || (pert > 0 && mu < 1e-2));
            let guided_pert = pert > 0 && !local_unreg;
            if local_unreg && dh_eff >= 1e-4 { let dh_u = (dh_eff * 1e-4).clamp(1e-10, 1e-7); for i in 0..nx_free { let s = diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] + dh_u; } } }
            let skip_ir = !local_unreg && pert == 0 && is_tier0_well_conditioned_bounds(sqd_ws.bounds, mu, false);
            if !skip_ir { sync_kkt_operator(sess); }
            return Ok(FactoredKkt { n_kkt, nx_free, delta_h: dh_eff, delta_c, dh_gen, mu, kkt_res, prox_rho, skip_ir, local_unreg, guided_pert, unreg_reverted: false, last_fallback: false, reused: false, gm_tol });
        }
        let pdiag = (!use_guided).then(|| diagnose_pivots(&sqd_ws.d, &sym.perm, &scaling.exponents, &sess.cond_map.free_to_x, v_end, nx_free, 1e-14));
        if pdiag.is_some_and(|p| p.gen_bad > 0) { gen_bad_seen = true; }
        let inh_reg = if use_guided && pert > pert_cap { Inertia { pos: nx_free.saturating_sub(pert), neg: m_dual + pert, zero: 0 } } else { inh };
        (delta_h, delta_c) = reg.next_attempt_diag(attempt, inh_reg, pdiag, nx_free, m_dual, dh_eff, delta_c, rho_prox, mu);
    }
    Err(format!("SQD inertia exhausted: n={n_kkt} mu={mu:.2e} kkt={kkt_res:.2e} dh={delta_h:.2e} dc={delta_c:.2e}"))
}

#[inline]
fn gmres_cfg(fk: &FactoredKkt, fast: bool) -> GmresConfig {
    let eg = fk.mu < 1e-6 && fk.kkt_res < 1e-2;
    let (max_iters, restart, tol) = if fk.reused { (6, 6, fk.gm_tol) }
        else if fk.local_unreg || fk.guided_pert { if fast { if eg { (12, 12, fk.gm_tol.max(1e-5)) } else { (8, 8, fk.gm_tol.max(1e-5)) } } else if eg { (32, 32, fk.gm_tol) } else { (16, 16, fk.gm_tol) } }
        else if fast { (1, 1, fk.gm_tol.max(1e-5)) } else { (6, 4, fk.gm_tol) };
    GmresConfig { tol, max_iters, restart }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_factored_rhs_into(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, fk: &mut FactoredKkt, rhs_full: &[f64], r_zl: &[f64], r_zu: &[f64], r_si: &[f64], fast_direct: bool, sess: &mut KktSession, out: &mut KktStep) -> Result<(), String> {
    build_condensed_rhs_into(model, st, ev, &sess.cond_map, &sess.ineq_condensed, rhs_full, &mut sess.rhs_cond, &mut sess.rhs_i_eff);
    let (n_kkt, cfg) = (fk.n_kkt, gmres_cfg(fk, fast_direct));
    if sess.srhs.len() != n_kkt { sess.srhs.resize(n_kkt, 0.0); sess.sol_unscaled.resize(n_kkt, 0.0); }
    scale_vec_pow2_into(&sess.rhs_cond, sess.scaling.as_ref().unwrap(), &mut sess.srhs);
    let view = SqdFactorView { sym: sess.sym.as_ref().unwrap(), ws: sess.sqd_ws.as_ref().unwrap() };
    let need = n_kkt + view.sym.fwd_spill_len; if sess.gmres_ws.solve_buf.len() < need { sess.gmres_ws.solve_buf.resize(need, 0.0); }
    let direct = !fk.reused && !fk.guided_pert && (fk.skip_ir || (fast_direct && !fk.local_unreg));
    let c = if direct { GmresConfig { tol: fk.gm_tol, max_iters: 0, restart: 1 } } else { cfg };
    let a_op = if sess.gmres_ws.csr_presynced { sess.cached_csc.as_ref().unwrap() } else { sess.scaled_csc.as_ref().unwrap() };
    let (rel, mut git) = solve_gmres_ir_ws(a_op, &view, &sess.srhs, c, &mut sess.gmres_ws, direct); fk.last_fallback = false;
    if (fk.reused && (rel > fk.gm_tol || !rel.is_finite())) || (fk.guided_pert && (!rel.is_finite() || rel > if fast_direct { 0.25 } else { 1e-4 })) { fk.last_fallback = true; }
    else if fk.local_unreg && (!rel.is_finite() || rel > if fast_direct { 0.25 } else { 1e-4 }) {
        if fk.delta_h >= 1e-4 {
            let (work_kkt, v_end) = (sess.cached_csc.as_mut().unwrap(), 2 * model.nb);
            for i in 0..fk.nx_free { let s = sess.cached_diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] + if sess.cond_map.free_to_x[i] < v_end { fk.delta_h } else { fk.dh_gen }; } }
            for i in fk.nx_free..n_kkt { let s = sess.cached_diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] - fk.delta_c; } }
            sync_kkt_operator(sess); fk.local_unreg = false; fk.unreg_reverted = true;
            let view2 = SqdFactorView { sym: sess.sym.as_ref().unwrap(), ws: sess.sqd_ws.as_ref().unwrap() };
            let a_op2 = if sess.gmres_ws.csr_presynced { sess.cached_csc.as_ref().unwrap() } else { sess.scaled_csc.as_ref().unwrap() };
            git += solve_gmres_ir_ws(a_op2, &view2, &sess.srhs, gmres_cfg(fk, fast_direct), &mut sess.gmres_ws, false).1;
        } else { fk.last_fallback = true; }
    }
    sess.gmres_iters += git;
    scale_vec_pow2_into(&sess.gmres_ws.x, sess.scaling.as_ref().unwrap(), &mut sess.sol_unscaled);
    recover_condensed_step_into(model, st, ev, &sess.cond_map, &sess.ineq_condensed, &sess.sol_unscaled, rhs_full, r_zl, r_zu, r_si, fk.delta_h, out);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn solve_factored_rhs(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, fk: &mut FactoredKkt, rhs_full: &[f64], r_zl: &[f64], r_zu: &[f64], r_si: &[f64], fast_direct: bool, sess: &mut KktSession) -> Result<KktStep, String> { let mut out = KktStep::zeros(model.nx, model.me, model.mi); solve_factored_rhs_into(model, st, ev, fk, rhs_full, r_zl, r_zu, r_si, fast_direct, sess, &mut out)?; Ok(out) }
