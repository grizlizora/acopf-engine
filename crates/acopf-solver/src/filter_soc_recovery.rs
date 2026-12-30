//! Pure-barrier fallback (`B3`) and feasibility restoration helpers for Filter-SOC line search.
use crate::filter_soc_ls::{eval_trial, is_step_accepted, max_viol_linf};
use crate::ipm_scratch::IpmScratch;
use crate::ipm_utils::{barrier_dir_deriv, barrier_obj, fraction_to_boundary, infeas_rms};
use crate::kkt_assembly::{solve_factored_rhs_into, FactoredKkt, KktSession};
use crate::kkt_rhs::build_kkt_rhs_from_rx_into;
use crate::lyapunov_bus::LyapunovBus;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::EvalBuf;

/// Solves ONE pure-barrier Newton RHS (`mu_curr`, zero Mehrotra/MCC cross-term) reusing factored `fk` (`B3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_pure_barrier_step(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev0: &NlpEval, fk: &mut FactoredKkt,
    sess: &mut KktSession, scr: &mut IpmScratch, mu_curr: f64, tau: f64, lscale: f64,
    tol_linf: f64, th0: f64, max_v0: f64, phi0: f64, psi0: f64, bus: &LyapunovBus,
    use_lyap: bool, buf: &mut EvalBuf,
) -> Option<f64> {
    build_kkt_rhs_from_rx_into(
        model, st, ev0, mu_curr, &scr.r_x, &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si,
    );
    solve_factored_rhs_into(
        model, st, ev0, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, false, sess, &mut scr.comb,
    ).ok()?;
    if fk.last_fallback { return None; }
    let (mut alpha, _, _) = fraction_to_boundary(
        model, st, &scr.comb.dx, &scr.comb.ds_i, &scr.comb.dz_l, &scr.comb.dz_u, &scr.comb.dlam_i, tau,
    );
    let dphi = barrier_dir_deriv(model, st, &ev0.grad_f, &scr.comb, mu_curr);
    for _ in 0..12 {
        eval_trial(model, st, &scr.comb, alpha, buf);
        let (tht, max_vt) = (
            infeas_rms(&buf.c_e, &buf.c_i, &buf.s_trial) / lscale,
            max_viol_linf(&buf.c_e, &buf.c_i, &buf.s_trial),
        );
        let phit = barrier_obj(model, &buf.x_trial, &buf.s_trial, buf.obj_scaled, mu_curr);
        if is_step_accepted(th0, max_v0, phi0, psi0, dphi, alpha, tht, max_vt, phit, tol_linf, buf, bus, use_lyap) {
            return Some(alpha);
        }
        alpha *= 0.5;
        if alpha < 1e-8 { break; }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_feasibility_restoration(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev0: &NlpEval, fk: &mut FactoredKkt,
    sess: &mut KktSession, scr: &mut IpmScratch, tau: f64, lscale: f64, th0: f64, buf: &mut EvalBuf,
) -> Option<f64> {
    let (nx, me, mi) = (model.nx, model.me, model.mi);
    scr.rhs_soc[..nx].fill(0.0);
    for r in 0..me { scr.rhs_soc[nx + r] = -ev0.c_e[r]; }
    for r in 0..mi { scr.rhs_soc[nx + me + r] = -(ev0.c_i[r] + st.s_i[r]); }
    solve_factored_rhs_into(model, st, ev0, fk, &scr.rhs_soc, &scr.zeros_x, &scr.zeros_x, &scr.zeros_i, true, sess, &mut scr.comb).ok()?;
    scr.comb.dlam_e.fill(0.0); scr.comb.dlam_i.fill(0.0); scr.comb.dz_l.fill(0.0); scr.comb.dz_u.fill(0.0);
    let (mut alpha, _, _) = fraction_to_boundary(model, st, &scr.comb.dx, &scr.comb.ds_i, &scr.comb.dz_l, &scr.comb.dz_u, &scr.comb.dlam_i, tau);
    for _ in 0..8 {
        eval_trial(model, st, &scr.comb, alpha, buf);
        if infeas_rms(&buf.c_e, &buf.c_i, &buf.s_trial) / lscale < th0 * (1.0 - 1e-4) { return Some(alpha); }
        alpha *= 0.5;
    }
    None
}
