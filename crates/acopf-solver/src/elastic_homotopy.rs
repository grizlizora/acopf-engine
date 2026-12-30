use crate::filter_soc_ls::{filter_soc_line_search, LsOutcome};
use crate::ipm_handoff::IpmSession;
use crate::ipm_utils::{apply_sync_step, average_mu, fraction_to_boundary, kkt_residuals_into, load_norm_scale};
use crate::kkt_assembly::factorize_sqd_kkt;
use crate::lyapunov_bus::LyapunovBus;
use crate::mehrotra::compute_mehrotra_step_into;
use crate::nlp_eval::{evaluate_nlp_from_evalbuf_into, evaluate_nlp_into};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::p7_snb_keller::try_p7_snb_intervention;
use acopf_linalg::norm_inf;

pub struct IpmOutcome {
    pub iterations: usize, pub mu: f64, pub max_kkt: f64, pub max_feas: f64,
    pub converged: bool, pub pdas_ready: bool, pub infeasible_stall: bool,
}

/// Zero-alloc Mehrotra Predictor-Corrector + Gondzio MCC + Wächter-Biegler Filter-SOC IPM + P7 SNB (`#16` / `#20`).
#[allow(clippy::too_many_arguments)]
pub fn run_elastic_ipm(
    model: &AcOpfModel<'_>, st: &mut PrimalDualState, bus: &mut LyapunovBus,
    sess: &mut IpmSession, max_iters: usize, mu_init: f64, allow_pdas_handoff: bool,
    tol_feas: f64, tol_opt: f64, enable_lyapunov: bool,
) -> Result<IpmOutcome, String> {
    sess.scratch.ensure(model.nx, model.me, model.mi);
    evaluate_nlp_into(model, &st.x, &mut sess.ev);
    let s_floor = mu_init.sqrt().clamp(1e-6, 0.25);
    for k in 0..model.mi { st.s_i[k] = (-sess.ev.c_i[k]).max(s_floor); }
    let (mu_floor, lscale) = (tol_opt * 0.05, load_norm_scale(model));
    let mut mu = average_mu(model, st).clamp(mu_floor, mu_init.max(0.1));
    let (mut filter_mu, mut iters, mut prev_feas, mut p7_tunnels, mut mu_escapes, mut gn_restores, mut last_alpha, mut reused_streak) = (mu, 0usize, f64::INFINITY, 0usize, 0usize, 0usize, 0.0f64, 0usize);
    let (mut it, mut iter_limit) = (0usize, max_iters);
    while it < iter_limit {
        let (feas, dual, comp) = kkt_residuals_into(model, st, &sess.ev, &mut sess.scratch.r_x);
        let max_kkt = feas.max(dual).max(comp);
        if feas <= tol_feas && max_kkt <= tol_opt { return Ok(IpmOutcome { iterations: it, mu, max_kkt, max_feas: feas, converged: true, pdas_ready: false, infeasible_stall: false }); }
        if allow_pdas_handoff && sess.gate.check_ready_into(model, st, mu, feas, dual, comp, &mut sess.scratch.mask_cur) { return Ok(IpmOutcome { iterations: it, mu, max_kkt, max_feas: feas, converged: false, pdas_ready: true, infeasible_stall: false }); }
        let prox_rho = if enable_lyapunov { bus.rho } else { 0.0 };
        let allow_reuse = sess.kkt.sym.as_ref().is_some_and(|s| s.nnz_l() >= 1_000_000);
        let mut fk = if allow_reuse && mu < 1e-2 && mu > 1e-8 && feas < 1e-2 && last_alpha >= 0.80 && reused_streak < 2 {
            match crate::kkt_assembly::try_reuse_factored_kkt(model, st, &sess.ev, mu, max_kkt, prox_rho, &mut sess.kkt) {
                Some(f) => { reused_streak += 1; f }
                None => { reused_streak = 0; factorize_sqd_kkt(model, st, &sess.ev, mu, max_kkt, prox_rho, 0.0, &mut sess.reg, &mut sess.kkt)? }
            }
        } else {
            reused_streak = 0;
            match factorize_sqd_kkt(model, st, &sess.ev, mu, max_kkt, prox_rho, 0.0, &mut sess.reg, &mut sess.kkt) {
                Ok(f) => f,
                Err(_) if feas > tol_feas && iters > 0 => return Ok(IpmOutcome { iterations: iters, mu, max_kkt, max_feas: feas, converged: false, pdas_ready: false, infeasible_stall: true }),
                Err(e) => return Err(e),
            }
        };
        let tau = (1.0 - mu).clamp(0.99, 0.9995);
        let dual_feas = if feas <= 1e-4 && dual > 1e-2 { dual } else { 0.0 };
        let (mut use_mcc, mut mu_tar) = compute_mehrotra_step_into(model, st, &sess.ev, &mut fk, &mut sess.kkt, &mut sess.scratch, tau, mu_floor, dual_feas)?;
        if (fk.reused || fk.guided_pert || (fk.local_unreg && fk.delta_h < 1e-4)) && fk.last_fallback {
            if !fk.reused { sess.reg.reg_streak = 2; sess.reg.delta_w_last = sess.reg.cal.reg_init_dh.max(1e-4); }
            reused_streak = 0;
            fk = factorize_sqd_kkt(model, st, &sess.ev, mu, max_kkt, prox_rho, 0.0, &mut sess.reg, &mut sess.kkt)?;
            (use_mcc, mu_tar) = compute_mehrotra_step_into(model, st, &sess.ev, &mut fk, &mut sess.kkt, &mut sess.scratch, tau, mu_floor, dual_feas)?;
        }

        if enable_lyapunov {
            let s_cur = if use_mcc { &sess.scratch.mcc } else { &sess.scratch.cor };
            let (ap0, _, _) = fraction_to_boundary(model, st, &s_cur.dx, &s_cur.ds_i, &s_cur.dz_l, &s_cur.dz_u, &s_cur.dlam_i, tau);
            if let Some(deadbeat_dh) = bus.detect_frenet_deadbeat(&s_cur.dx, fk.delta_h) {
                if it >= 6 && feas >= prev_feas * 0.98 && max_kkt > 0.1 && ap0 < 0.25 {
                    if let Ok(mut fk2) = factorize_sqd_kkt(model, st, &sess.ev, mu, max_kkt, prox_rho, deadbeat_dh, &mut sess.reg, &mut sess.kkt) {
                        if let Ok((m_flag, m2)) = compute_mehrotra_step_into(model, st, &sess.ev, &mut fk2, &mut sess.kkt, &mut sess.scratch, tau, mu_floor, dual_feas) {
                            fk = fk2; use_mcc = m_flag; mu_tar = m2;
                        }
                    }
                }
            }
            let s_cur = if use_mcc { &sess.scratch.mcc } else { &sess.scratch.cor };
            let max_lam = norm_inf(&st.lam_e).max(norm_inf(&st.lam_i));
            bus.update_spectral_rho(norm_inf(&s_cur.dlam_e), norm_inf(&s_cur.dx), max_lam, norm_inf(&sess.ev.grad_f));
        }
        prev_feas = feas;

        let (ap_max, az_max, al_max) = { let step = if use_mcc { &sess.scratch.mcc } else { &sess.scratch.cor }; fraction_to_boundary(model, st, &step.dx, &step.ds_i, &step.dz_l, &step.dz_u, &step.dlam_i, tau) };
        let ls = filter_soc_line_search(model, st, &sess.ev, use_mcc, &mut fk, &mut sess.kkt, &mut sess.scratch, mu_tar, mu, ap_max, tau, tol_feas, bus, enable_lyapunov, &mut sess.eval_buf);
        let alpha_acc = match ls {
            LsOutcome::Accepted { alpha, use_comb } => {
                let s_use = if use_comb { &sess.scratch.comb } else if use_mcc { &sess.scratch.mcc } else { &sess.scratch.cor };
                let (_, az_u, al_u) = if use_comb { fraction_to_boundary(model, st, &s_use.dx, &s_use.ds_i, &s_use.dz_l, &s_use.dz_u, &s_use.dlam_i, tau) } else { (ap_max, az_max, al_max) };
                apply_sync_step(model, st, s_use, alpha, az_u, al_u, mu_tar);
                if mu_tar < mu * 0.85 || mu < filter_mu * 0.1 || mu > filter_mu * 10.0 { bus.reset_filter(); filter_mu = mu_tar; }
                mu = average_mu(model, st).clamp(mu_floor, mu.max(mu_tar));
                alpha
            }
            LsOutcome::InfeasibleStall => {
                if feas <= tol_feas.max(1e-4) && mu_escapes < 2 {
                    mu = crate::ipm_init::barrier_recenter_escape(model, st, mu, dual);
                    bus.reset_filter(); filter_mu = mu; reused_streak = 0; sess.reg.reg_streak = 0; sess.reg.delta_w_last = 0.0;
                    mu_escapes += 1; it += 1; iters = it; sess.total_iters += 1; continue;
                } else if feas > 1e-5 && feas / lscale > 1e-4 && p7_tunnels < 2 {
                    let (ipr, local, tun) = try_p7_snb_intervention(model, st, &fk, &sess.kkt, &sess.ev.c_e, &mut sess.eval_buf, (it as u64).wrapping_add(17));
                    sess.p7_snb_activations += 1; sess.p7_min_ipr = sess.p7_min_ipr.min(ipr);
                    if local && tun > 0 {
                        p7_tunnels += 1; bus.reset_filter(); filter_mu = mu;
                        evaluate_nlp_into(model, &st.x, &mut sess.ev);
                        it += 1; iters = it; sess.total_iters += 1; continue;
                    }
                    if !local { sess.p7_systemic_collapse = true; }
                }
                if feas > tol_feas * 100.0 && gn_restores < 2 {
                    if let Some(mu_new) = crate::feas_restoration::try_gn_feasibility_restoration(model, st, bus, sess, 20) {
                        gn_restores += 1; iter_limit = iter_limit.max(it + 60).min(max_iters + 50); mu = mu_new; filter_mu = mu; reused_streak = 0; it += 1; iters = it; sess.total_iters += 1; continue;
                    }
                }
                return Ok(IpmOutcome { iterations: it + 1, mu, max_kkt, max_feas: feas, converged: false, pdas_ready: false, infeasible_stall: feas > 1e-5 });
            }
        };

        last_alpha = alpha_acc;
        let mut p7_modified = false;
        let feas_norm = feas / lscale;
        if p7_tunnels < 2 && it >= 12 && feas_norm > 0.05 && (alpha_acc < 0.05 || (fk.delta_h > 1e-1 && alpha_acc < 0.15)) {
            let sig = sess.p7_det.observe(max_kkt, alpha_acc, fk.delta_h);
            if sig.triggered {
                let (ipr, local, tun) = try_p7_snb_intervention(model, st, &fk, &sess.kkt, &sess.ev.c_e, &mut sess.eval_buf, (it as u64).wrapping_add(42));
                sess.p7_snb_activations += 1; sess.p7_min_ipr = sess.p7_min_ipr.min(ipr);
                if local && tun > 0 { p7_tunnels += 1; bus.reset_filter(); filter_mu = mu; p7_modified = true; }
                else if !local { sess.p7_systemic_collapse = true; }
            }
        }
        // Reuse accepted trial's `(flows, sin_d, cos_d, c_e, c_i, obj)` with 0 extra `sin_cos()` calls (`#16`)
        if !p7_modified && sess.eval_buf.valid_for_accept && st.x == sess.eval_buf.x_trial { evaluate_nlp_from_evalbuf_into(model, &st.x, &sess.eval_buf, &mut sess.ev); }
        else { evaluate_nlp_into(model, &st.x, &mut sess.ev); }
        it += 1; iters = it; sess.total_iters += 1;
    }
    let (feas, dual, comp) = kkt_residuals_into(model, st, &sess.ev, &mut sess.scratch.r_x);
    let max_kkt = feas.max(dual).max(comp);
    Ok(IpmOutcome { iterations: iters, mu, max_kkt, max_feas: feas, converged: feas <= tol_feas && max_kkt <= tol_opt, pdas_ready: false, infeasible_stall: false })
}
