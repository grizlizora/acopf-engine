use crate::ipm_utils::kkt_residuals;
use crate::kkt_assembly::KktStep;
use crate::nlp_eval::{evaluate_nlp_from_evalbuf_into, NlpEval};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::{evaluate_trial_values, EvalBuf};
use acopf_linalg::norm_inf;

/// Zero-clone 2-Stage PDAS Full-KKT Merit Line Search (`#23`):
/// Reuses `trial_st` across iterations (0 `PrimalDualState::clone`), pre-filters on `(ft, c_new, l1_m)`
/// via values-only `EvalBuf`, and reuses `buf`'s `sin_cos` in `evaluate_nlp_from_evalbuf_into`.
pub struct PdasLineSearch {
    merit_hist: Vec<f64>,
    watchdog: usize,
    trial_st: Option<PrimalDualState>,
}

impl Default for PdasLineSearch {
    fn default() -> Self { Self { merit_hist: Vec::with_capacity(4), watchdog: 0, trial_st: None } }
}

impl PdasLineSearch {
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self, model: &AcOpfModel<'_>, st: &mut PrimalDualState, step: &KktStep,
        cur_feas: f64, cur_kkt: f64, cur_l1_merit: f64, step_cap: f64, tol_feas: f64,
        buf: &mut EvalBuf, ev_next: &mut NlpEval,
    ) -> Option<(f64, f64)> {
        if self.merit_hist.len() == 4 { self.merit_hist.remove(0); }
        self.merit_hist.push(cur_l1_merit);
        let m_ref = self.merit_hist.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let max_l = norm_inf(&st.lam_e).max(norm_inf(&st.lam_i)).max(1.0);
        let pen = 1.2 * max_l;
        let trial_st = self.trial_st.get_or_insert_with(|| st.clone());
        if trial_st.x.len() != model.nx || trial_st.s_i.len() != model.mi { *trial_st = st.clone(); }

        let mut alpha = step_cap;
        for _ in 0..8 {
            for i in 0..model.nx {
                if model.is_fixed[i] {
                    buf.x_trial[i] = 0.5 * (model.lb[i] + model.ub[i]);
                } else {
                    let mut xi = st.x[i] + alpha * step.dx[i];
                    if model.has_lb[i] { xi = xi.max(model.lb[i]); }
                    if model.has_ub[i] { xi = xi.min(model.ub[i]); }
                    buf.x_trial[i] = xi;
                }
            }
            // Stage 1: zero-alloc values-only `(ft, c_new_est, l1_m)` pre-filter
            evaluate_trial_values(model, buf);
            let mut ft = norm_inf(&buf.c_e);
            for k in 0..model.mi { ft = ft.max(buf.c_i[k].max(0.0)); }
            let l1_viol: f64 = buf.c_e.iter().map(|v| v.abs()).sum::<f64>()
                + buf.c_i.iter().map(|v| v.max(0.0)).sum::<f64>();
            let l1_m = buf.obj_scaled + pen * l1_viol;
            let m_sc = m_ref.abs().max(1.0);

            trial_st.x.copy_from_slice(&buf.x_trial);
            let mut c_est = 0.0f64;
            for k in 0..model.mi {
                let s = (-buf.c_i[k]).max(0.0);
                let l = (st.lam_i[k] + alpha * step.dlam_i[k]).max(0.0);
                trial_st.s_i[k] = s; trial_st.lam_i[k] = l;
                c_est = c_est.max((s * l).abs());
            }
            for i in 0..model.nx {
                if model.is_fixed[i] { trial_st.z_l[i] = 0.0; trial_st.z_u[i] = 0.0; continue; }
                if model.has_lb[i] {
                    let zl = (st.z_l[i] + alpha * step.dz_l[i]).max(0.0);
                    trial_st.z_l[i] = zl;
                    c_est = c_est.max(((trial_st.x[i] - model.lb[i]).max(0.0) * zl).abs());
                } else { trial_st.z_l[i] = 0.0; }
                if model.has_ub[i] {
                    let zu = (st.z_u[i] + alpha * step.dz_u[i]).max(0.0);
                    trial_st.z_u[i] = zu;
                    c_est = c_est.max(((model.ub[i] - trial_st.x[i]).max(0.0) * zu).abs());
                } else { trial_st.z_u[i] = 0.0; }
            }
            for k in 0..model.me { trial_st.lam_e[k] = st.lam_e[k] + alpha * step.dlam_e[k]; }
            let d_sc = (max_l / 100.0).max(1.0);
            let kkt_lb = ft.max(c_est / d_sc);
            let can_wd = alpha >= 0.5 * step_cap && self.watchdog < 2 && ft <= cur_feas.max(tol_feas) * 5.0;
            if !can_wd && ft > cur_feas.max(tol_feas) * 10.0 && l1_m > m_ref + 1e-6 * m_sc && kkt_lb > cur_kkt * 2.0 + 1e-8 * cur_kkt.max(1.0) {
                alpha *= 0.5;
                continue;
            }

            // Stage 2: Full KKT evaluation reusing `buf`'s cached `sin_cos`
            evaluate_nlp_from_evalbuf_into(model, &trial_st.x, buf, ev_next);
            let (f_new, d_new, c_new) = kkt_residuals(model, trial_st, ev_next);
            let kkt_new = f_new.max(d_new).max(c_new);

            let local_kkt_ok = kkt_new <= (1.0 - 0.05 * alpha) * cur_kkt + 1e-12 * cur_kkt.max(1.0);
            let armijo_ok = l1_m <= m_ref - 1e-4 * alpha * l1_viol.min(m_sc) + 1e-9 * m_sc
                && kkt_new <= cur_kkt * 2.0 + 1e-8 * cur_kkt.max(1.0);
            let watchdog_ok = alpha >= 0.5 * step_cap && self.watchdog < 2 && f_new <= cur_feas.max(tol_feas) * 5.0;

            if local_kkt_ok || armijo_ok || watchdog_ok {
                if local_kkt_ok || armijo_ok { self.watchdog = 0; } else { self.watchdog += 1; }
                std::mem::swap(st, trial_st);
                return Some((alpha, kkt_new));
            }
            alpha *= 0.5;
        }
        None
    }
}
