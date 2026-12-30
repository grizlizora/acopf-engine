use crate::nlp_eval::NlpEval;
use crate::nlp_hessian::{accumulate_lagrangian_hessian_cached, HessianScratch};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::{
    GmresWorkspace, Pow2Scaling, SqdSymbolic, SqdWorkspace, SymCscMatrix, TripletBuilder,
};

pub use crate::kkt_condense_rhs::{
    build_condensed_rhs, build_condensed_rhs_into, recover_condensed_step,
    recover_condensed_step_into,
};

#[derive(Debug, Clone, Default)]
pub struct KktStep {
    pub dx: Vec<f64>, pub dlam_e: Vec<f64>, pub dlam_i: Vec<f64>,
    pub ds_i: Vec<f64>, pub dz_l: Vec<f64>, pub dz_u: Vec<f64>, pub delta_h: f64,
}

impl KktStep {
    pub fn zeros(nx: usize, me: usize, mi: usize) -> Self {
        Self {
            dx: vec![0.0; nx], dlam_e: vec![0.0; me], dlam_i: vec![0.0; mi],
            ds_i: vec![0.0; mi], dz_l: vec![0.0; nx], dz_u: vec![0.0; nx], delta_h: 0.0,
        }
    }
    pub fn ensure(&mut self, nx: usize, me: usize, mi: usize) {
        if self.dx.len() != nx { self.dx.resize(nx, 0.0); self.dz_l.resize(nx, 0.0); self.dz_u.resize(nx, 0.0); }
        if self.dlam_e.len() != me { self.dlam_e.resize(me, 0.0); }
        if self.dlam_i.len() != mi { self.dlam_i.resize(mi, 0.0); self.ds_i.resize(mi, 0.0); }
    }
}

/// Persistent per-solve KKT session holding one-time `SqdSymbolic`, workspaces,
/// direct scatter map (`#06`), 4 reusable solve buffers (`#07`), and append-only `exp_ineqs` (`#09`).
#[derive(Default)]
pub struct KktSession {
    pub sym: Option<SqdSymbolic>, pub sqd_ws: Option<SqdWorkspace>, pub gmres_ws: GmresWorkspace,
    pub hess_scratch: HessianScratch, pub scaling: Option<Pow2Scaling>, pub ruiz_norms: Vec<f64>,
    pub ineq_condensed: Vec<bool>, pub exp_ineqs: Vec<usize>, pub cond_map: KktCondenseMap,
    pub cached_csc: Option<SymCscMatrix>, pub scaled_csc: Option<SymCscMatrix>,
    pub base_diag: Vec<f64>, pub raw_diag: Vec<f64>, pub cached_slots: Vec<u32>, pub cached_diag_slots: Vec<usize>,
    pub rhs_cond: Vec<f64>, pub rhs_i_eff: Vec<f64>, pub srhs: Vec<f64>, pub sol_unscaled: Vec<f64>,
    pub hessian_evals: usize, pub symbolic_analyses: usize, pub nd_analyses: usize,
    pub scatter_hits: usize, pub factor_calls: usize, pub gmres_iters: usize,
    pub last_reg: crate::kkt_reg::InertiaReg, pub cal: acopf_core::IpmCalib,
}

/// Selective Schur condensation & fixed-variable elimination map for the SQD KKT system.
#[derive(Debug, Clone, Default)]
pub struct KktCondenseMap {
    pub nx_free: usize,
    pub x_to_kkt: Vec<Option<usize>>,
    pub free_to_x: Vec<usize>,
    pub fixed_x: Vec<usize>,
    pub exp_ineqs: Vec<usize>,
    pub n_kkt: usize,
    pub ji_ptr: Vec<usize>,
    pub sigma_i: Vec<f64>,
}

/// Structural triplet builder for pattern-change iterations (append-only `exp_ineqs`, `#09`).
pub fn build_condensed_kkt_triplets_from_map(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    map: &KktCondenseMap, ineq_condensed: &[bool], scratch: &mut HessianScratch,
) -> TripletBuilder {
    let (nx_free, me, mi) = (map.nx_free, model.me, model.mi);
    let mut tb = TripletBuilder::new(map.n_kkt);
    accumulate_lagrangian_hessian_cached(
        model, &st.x, &st.lam_e, &st.lam_i, &ev.branch_evals, scratch, Some(&map.x_to_kkt), true, &mut tb,
    );
    for (kf, &i) in map.free_to_x.iter().enumerate() {
        let mut sig = 0.0;
        if model.has_lb[i] { sig += st.z_l[i] / (st.x[i] - model.lb[i]).max(1e-15); }
        if model.has_ub[i] { sig += st.z_u[i] / (model.ub[i] - st.x[i]).max(1e-15); }
        tb.add_structural(kf, kf, sig);
    }
    for &(r, c, v) in &ev.je_triplets {
        if let Some(kc) = map.x_to_kkt[c] { tb.add_structural(kc, nx_free + r, v); }
    }
    for r in 0..mi {
        if !ineq_condensed[r] { continue; }
        let (lo, hi, sig) = (map.ji_ptr[r], map.ji_ptr[r + 1], map.sigma_i[r]);
        for a in lo..hi {
            let Some(ka) = map.x_to_kkt[ev.ji_triplets[a].1] else { continue; };
            let va = ev.ji_triplets[a].2;
            for b in a..hi {
                let Some(kb) = map.x_to_kkt[ev.ji_triplets[b].1] else { continue; };
                tb.add_structural(ka, kb, sig * va * ev.ji_triplets[b].2);
            }
        }
    }
    for (exp_pos, &r) in map.exp_ineqs.iter().enumerate() {
        let row_kkt = nx_free + me + exp_pos;
        for p in map.ji_ptr[r]..map.ji_ptr[r + 1] {
            if let Some(kc) = map.x_to_kkt[ev.ji_triplets[p].1] {
                tb.add_structural(kc, row_kkt, ev.ji_triplets[p].2);
            }
        }
        let inv_sig = (st.s_i[r] / st.lam_i[r].max(1e-15)).max(1e-14);
        tb.add_structural(row_kkt, row_kkt, -inv_sig);
    }
    tb
}

/// Backward-compatible wrapper updating map & emitting triplets.
pub fn build_condensed_kkt_triplets(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    ineq_condensed: &mut Vec<bool>, exp_ineqs: &mut Vec<usize>, scratch: &mut HessianScratch,
) -> (KktCondenseMap, TripletBuilder, bool) {
    let mut map = KktCondenseMap::default();
    let pat = crate::kkt_scatter::update_condense_map_in_place(model, st, ev, &mut map, ineq_condensed, exp_ineqs);
    let tb = build_condensed_kkt_triplets_from_map(model, st, ev, &map, ineq_condensed, scratch);
    (map, tb, pat)
}

/// Late-IPM cached `LDL^T` reuse (`WP-D`): scatters updated KKT & solves via `f64` GMRES-IR (`max_iters = 6`).
pub fn try_reuse_factored_kkt(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, mu: f64, kkt_res: f64, prox_rho: f64, sess: &mut KktSession,
) -> Option<crate::kkt_assembly::FactoredKkt> {
    if sess.last_reg.delta_w_last != 0.0 || sess.last_reg.delta_c_last != 0.0 || sess.cached_csc.is_none() || sess.sym.is_none() || sess.sqd_ws.is_none() || sess.scaling.is_none() { return None; }
    let pat_changed = crate::kkt_scatter::update_condense_map_scaled(model, st, ev, &sess.raw_diag, &mut sess.cond_map, &mut sess.ineq_condensed, &mut sess.exp_ineqs);
    if pat_changed || sess.sym.as_ref().unwrap().n != sess.cond_map.n_kkt { return None; }
    let ok = sess.cached_csc.as_mut().unwrap().values.len() > 0 && crate::kkt_scatter::scatter_condensed_kkt_into(model, st, ev, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch, sess.cached_csc.as_mut().unwrap(), &sess.cached_slots);
    if !ok { return None; }
    sess.hessian_evals += 1; sess.scatter_hits += 1;
    let (n_kkt, nx_free) = (sess.cond_map.n_kkt, sess.cond_map.nx_free);
    let work_kkt = sess.cached_csc.as_mut().unwrap();
    if sess.base_diag.len() != n_kkt { sess.base_diag.resize(n_kkt, 0.0); }
    for (i, &s) in sess.cached_diag_slots.iter().enumerate() { sess.base_diag[i] = work_kkt.values.get(s).copied().unwrap_or(0.0); }
    for i in 0..nx_free { let s = sess.cached_diag_slots[i]; if s < work_kkt.values.len() { work_kkt.values[s] = sess.base_diag[i] + 1e-12; } }
    crate::kkt_assembly::sync_kkt_operator(sess);
    Some(crate::kkt_assembly::FactoredKkt { n_kkt, nx_free, delta_h: 1e-12, delta_c: 0.0, dh_gen: 1e-12, mu, kkt_res, prox_rho, skip_ir: false, local_unreg: false, guided_pert: false, unreg_reverted: false, last_fallback: false, reused: true, gm_tol: acopf_linalg::adaptive_gmres_tol(mu, kkt_res) })
}
