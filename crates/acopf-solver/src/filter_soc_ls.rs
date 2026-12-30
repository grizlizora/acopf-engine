use crate::filter_soc_recovery::{try_feasibility_restoration, try_pure_barrier_step};
use crate::ipm_scratch::IpmScratch;
use crate::ipm_utils::{barrier_dir_deriv, barrier_obj, fraction_to_boundary, infeas_rms, load_norm_scale};
use crate::kkt_assembly::{solve_factored_rhs_into, FactoredKkt, KktSession, KktStep};
use crate::lyapunov_bus::LyapunovBus;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::{evaluate_trial_values, EvalBuf};

pub enum LsOutcome { Accepted { alpha: f64, use_comb: bool }, InfeasibleStall }

/// Scale-invariant Wächter-Biegler Filter(theta_rms, phi) + SOC + Pure-Barrier + Restoration (`#19`/`B3`/`B5`).
#[allow(clippy::too_many_arguments)]
pub fn filter_soc_line_search(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev0: &NlpEval, use_mcc: bool,
    fk: &mut FactoredKkt, sess: &mut KktSession, scr: &mut IpmScratch, mu: f64, mu_curr: f64,
    ap_max: f64, tau: f64, tol_feas: f64, bus: &mut LyapunovBus, use_lyap: bool, buf: &mut EvalBuf,
) -> LsOutcome {
    buf.valid_for_accept = false;
    if !(ap_max > 0.0 && ap_max.is_finite()) { return LsOutcome::InfeasibleStall; }
    let (lscale, tol_linf) = (load_norm_scale(model), (tol_feas * 1e3).clamp(1e-7, 1e-6));
    let (th0, max_v0) = (infeas_rms(&ev0.c_e, &ev0.c_i, &st.s_i) / lscale, max_viol_linf(&ev0.c_e, &ev0.c_i, &st.s_i));
    let phi0 = barrier_obj(model, &st.x, &st.s_i, ev0.obj_scaled, mu);
    let dphi = barrier_dir_deriv(model, st, &ev0.grad_f, if use_mcc { &scr.mcc } else { &scr.cor }, mu);
    for k in 0..model.mi { buf.r_i_buf[k] = ev0.c_i[k] + st.s_i[k]; }
    let psi0 = bus.evaluate_merit(phi0, &ev0.c_e, &buf.r_i_buf);
    let (mut alpha, mut tried_soc) = (ap_max, false);
    for iter in 0..12 {
        eval_trial(model, st, if use_mcc { &scr.mcc } else { &scr.cor }, alpha, buf);
        let (tht, max_vt) = (infeas_rms(&buf.c_e, &buf.c_i, &buf.s_trial) / lscale, max_viol_linf(&buf.c_e, &buf.c_i, &buf.s_trial));
        let phit = barrier_obj(model, &buf.x_trial, &buf.s_trial, buf.obj_scaled, mu);
        if is_step_accepted(th0, max_v0, phi0, psi0, dphi, alpha, tht, max_vt, phit, tol_linf, buf, bus, use_lyap) {
            if use_lyap && phit >= phi0 { bus.add_to_filter(th0, phi0); }
            buf.valid_for_accept = true; return LsOutcome::Accepted { alpha, use_comb: false };
        }
        if iter == 0 && !tried_soc && (tht > th0 || (max_vt > max_v0 && max_vt > tol_linf)) && !fk.last_fallback && ap_max > 1e-4 {
            tried_soc = true;
            if let Some(a_soc) = try_soc_step(model, st, ev0, use_mcc, fk, sess, scr, mu, ap_max, tau, lscale, tol_linf, th0, max_v0, phi0, psi0, dphi, bus, use_lyap, buf) {
                buf.valid_for_accept = true; return LsOutcome::Accepted { alpha: a_soc, use_comb: true };
            }
        }
        alpha *= 0.5;
        if alpha < 1e-5 { break; }
    }
    if max_v0 <= 1e-4 && !fk.last_fallback {
        for k in 0..model.mi { buf.r_i_buf[k] = ev0.c_i[k] + st.s_i[k]; }
        let phi_c = barrier_obj(model, &st.x, &st.s_i, ev0.obj_scaled, mu_curr);
        let psi_c = bus.evaluate_merit(phi_c, &ev0.c_e, &buf.r_i_buf);
        if let Some(a_pb) = try_pure_barrier_step(model, st, ev0, fk, sess, scr, mu_curr, tau, lscale, tol_linf, th0, max_v0, phi_c, psi_c, bus, use_lyap, buf) {
            bus.reset_filter(); buf.valid_for_accept = true; return LsOutcome::Accepted { alpha: a_pb, use_comb: true };
        }
    }
    if max_v0 > 1e-8 {
        if let Some(a_rest) = try_feasibility_restoration(model, st, ev0, fk, sess, scr, tau, lscale, th0, buf) {
            bus.reset_filter(); buf.valid_for_accept = true; return LsOutcome::Accepted { alpha: a_rest, use_comb: true };
        }
    } else {
        let (mut a_min, a_floor) = ((ap_max * 1e-3).min(ap_max), (ap_max * 1e-10).max(1e-12));
        while a_min >= a_floor {
            eval_trial(model, st, if use_mcc { &scr.mcc } else { &scr.cor }, a_min, buf);
            if max_viol_linf(&buf.c_e, &buf.c_i, &buf.s_trial) <= 1e-6 { buf.valid_for_accept = true; return LsOutcome::Accepted { alpha: a_min, use_comb: false }; }
            a_min *= 0.25;
        }
    }
    LsOutcome::InfeasibleStall
}

pub(crate) fn eval_trial(model: &AcOpfModel<'_>, st: &PrimalDualState, step: &KktStep, alpha: f64, buf: &mut EvalBuf) {
    for i in 0..model.nx { buf.x_trial[i] = if model.is_fixed[i] { 0.5 * (model.lb[i] + model.ub[i]) } else { st.x[i] + alpha * step.dx[i] }; }
    for k in 0..model.mi { buf.s_trial[k] = (st.s_i[k] + alpha * step.ds_i[k]).max(1e-15); }
    evaluate_trial_values(model, buf);
}

pub(crate) fn max_viol_linf(c_e: &[f64], c_i: &[f64], s_i: &[f64]) -> f64 {
    c_e.iter().map(|v| v.abs()).chain(c_i.iter().zip(s_i).map(|(c, s)| (c + s).abs())).fold(0.0f64, f64::max)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn is_step_accepted(
    th0: f64, max_v0: f64, phi0: f64, psi0: f64, dphi: f64, alpha: f64,
    tht: f64, max_vt: f64, phit: f64, _tol_linf: f64, buf: &mut EvalBuf, bus: &LyapunovBus, use_lyap: bool,
) -> bool {
    if !tht.is_finite() || !phit.is_finite() { return false; }
    let armijo = dphi < 0.0 && phit <= phi0 + 1e-4 * alpha * dphi;
    if !use_lyap { return tht <= th0 * 0.999 + 1e-10 || (max_vt <= max_v0 + 1e-7 && (armijo || phit <= phi0)); }
    if tht < th0 * (1.0 - 1e-4) { return true; }
    if max_v0 <= 1e-5 && max_vt <= 1e-5 && (armijo || phit <= phi0) { return true; }
    for k in 0..buf.c_i.len() { buf.r_i_buf[k] = buf.c_i[k] + buf.s_trial[k]; }
    let psit = bus.evaluate_merit(phit, &buf.c_e, &buf.r_i_buf);
    (psit < psi0 - 1e-6 * th0.min(1.0)) || ((armijo || phit < phi0 - 1e-5 * th0) && bus.is_acceptable(tht, phit))
}

#[allow(clippy::too_many_arguments)]
fn try_soc_step(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev0: &NlpEval, use_mcc: bool,
    fk: &mut FactoredKkt, sess: &mut KktSession, scr: &mut IpmScratch, mu: f64, ap_max: f64, tau: f64,
    lscale: f64, tol_linf: f64, th0: f64, max_v0: f64, phi0: f64, psi0: f64, dphi: f64,
    bus: &mut LyapunovBus, use_lyap: bool, buf: &mut EvalBuf,
) -> Option<f64> {
    let (nx, me, mi, inv_ap, rem) = (model.nx, model.me, model.mi, 1.0 / ap_max, 1.0 - ap_max);
    scr.rhs_soc[..nx].fill(0.0);
    for r in 0..me { scr.rhs_soc[nx + r] = -(buf.c_e[r] - rem * ev0.c_e[r]) * inv_ap; }
    for r in 0..mi { scr.rhs_soc[nx + me + r] = -((buf.c_i[r] + buf.s_trial[r]) - rem * (ev0.c_i[r] + st.s_i[r])) * inv_ap; }
    solve_factored_rhs_into(model, st, ev0, fk, &scr.rhs_soc, &scr.zeros_x, &scr.zeros_x, &scr.zeros_i, true, sess, &mut scr.soc).ok()?;
    if fk.last_fallback { return None; }
    let base = if use_mcc { &scr.mcc } else { &scr.cor };
    for i in 0..nx { scr.comb.dx[i] = base.dx[i] + scr.soc.dx[i]; scr.comb.dz_l[i] = base.dz_l[i] + scr.soc.dz_l[i]; scr.comb.dz_u[i] = base.dz_u[i] + scr.soc.dz_u[i]; }
    for r in 0..me { scr.comb.dlam_e[r] = base.dlam_e[r] + scr.soc.dlam_e[r]; }
    for r in 0..mi { scr.comb.dlam_i[r] = base.dlam_i[r] + scr.soc.dlam_i[r]; scr.comb.ds_i[r] = base.ds_i[r] + scr.soc.ds_i[r]; }
    scr.comb.delta_h = base.delta_h;
    let (ap_soc, _, _) = fraction_to_boundary(model, st, &scr.comb.dx, &scr.comb.ds_i, &scr.comb.dz_l, &scr.comb.dz_u, &scr.comb.dlam_i, tau);
    eval_trial(model, st, &scr.comb, ap_soc, buf);
    let (tht, max_vt) = (infeas_rms(&buf.c_e, &buf.c_i, &buf.s_trial) / lscale, max_viol_linf(&buf.c_e, &buf.c_i, &buf.s_trial));
    let phit = barrier_obj(model, &buf.x_trial, &buf.s_trial, buf.obj_scaled, mu);
    if is_step_accepted(th0, max_v0, phi0, psi0, dphi, ap_soc, tht, max_vt, phit, tol_linf, buf, bus, use_lyap) {
        if use_lyap && phit >= phi0 { bus.add_to_filter(th0, phi0); }
        Some(ap_soc)
    } else { None }
}
