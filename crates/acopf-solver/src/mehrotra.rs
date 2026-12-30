use crate::ipm_scratch::IpmScratch;
use crate::ipm_utils::{average_mu, fraction_to_boundary};
use crate::kkt_assembly::{solve_factored_rhs_into, FactoredKkt, KktSession, KktStep};
use crate::kkt_rhs::build_kkt_rhs_from_rx_into;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};

/// Zero-alloc Mehrotra Predictor-Corrector + Gondzio MCC reusing precomputed `scr.r_x` (`#15` / `#19` / `#20`).
#[allow(clippy::too_many_arguments)]
pub fn compute_mehrotra_step_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, fk: &mut FactoredKkt,
    sess: &mut KktSession, scr: &mut IpmScratch, tau: f64, mu_floor: f64, dual_feas: f64,
) -> Result<(bool, f64), String> {
    scr.ensure(model.nx, model.me, model.mi);
    let mu_curr = average_mu(model, st).max(mu_floor);

    // 1. Affine Predictor (reusing `scr.r_x` already computed in `kkt_residuals_into`!)
    build_kkt_rhs_from_rx_into(model, st, ev, 0.0, &scr.r_x, &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si);
    solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, true, sess, &mut scr.aff)?;
    // Sync operator if `local_unreg` reverted mid-predictor (`#19`)
    if fk.unreg_reverted {
        fk.unreg_reverted = false;
        solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, true, sess, &mut scr.aff)?;
    }
    if fk.last_fallback { return Ok((false, mu_curr)); }
    let cal = sess.cal;
    let mut mu_tar = compute_mu_tar(model, st, &scr.aff, mu_curr, mu_floor, fk.delta_h, dual_feas, &cal);

    // 2. Mehrotra Corrector
    build_corrector_rhs_from_rx_into(model, st, ev, &scr.r_x, &scr.aff, mu_tar, None, &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si);
    solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, false, sess, &mut scr.cor)?;
    if fk.last_fallback { return Ok((false, mu_tar)); }
    if fk.unreg_reverted {
        fk.unreg_reverted = false;
        build_kkt_rhs_from_rx_into(model, st, ev, 0.0, &scr.r_x, &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si);
        solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, true, sess, &mut scr.aff)?;
        if fk.last_fallback { return Ok((false, mu_tar)); }
        mu_tar = compute_mu_tar(model, st, &scr.aff, mu_curr, mu_floor, fk.delta_h, dual_feas, &cal);
        build_corrector_rhs_from_rx_into(model, st, ev, &scr.r_x, &scr.aff, mu_tar, None, &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si);
        solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, false, sess, &mut scr.cor)?;
        if fk.last_fallback { return Ok((false, mu_tar)); }
    }

    // 3. Optional 1–2 step Gondzio MCC with separate primal/dual trial step lengths
    let (mut ap_c, mut az_c, mut al_c) = fraction_to_boundary(model, st, &scr.cor.dx, &scr.cor.ds_i, &scr.cor.dz_l, &scr.cor.dz_u, &scr.cor.dlam_i, tau);
    let mut use_mcc = false;
    let max_mcc = if (fk.n_kkt >= 50_000 && ap_c >= 0.15) || ap_c >= 0.35 || fk.local_unreg { 1 } else { 2 };
    for _ in 0..max_mcc {
        let ad_c = az_c.min(al_c);
        if ap_c.min(ad_c) >= 0.85 || (fk.local_unreg && ap_c.min(ad_c) >= 0.5) { break; }
        let (a_p_tr, a_d_tr) = ((ap_c + cal.mcc_step_boost).min(1.0), (ad_c + cal.mcc_step_boost).min(1.0));
        if use_mcc { std::mem::swap(&mut scr.cor, &mut scr.mcc); }
        build_corrector_rhs_from_rx_into(model, st, ev, &scr.r_x, &scr.aff, mu_tar, Some((&scr.cor, a_p_tr, a_d_tr)), &mut scr.rhs_full, &mut scr.r_zl, &mut scr.r_zu, &mut scr.r_si);
        solve_factored_rhs_into(model, st, ev, fk, &scr.rhs_full, &scr.r_zl, &scr.r_zu, &scr.r_si, true, sess, &mut scr.mcc)?;
        if fk.unreg_reverted || fk.last_fallback { fk.unreg_reverted = false; fk.last_fallback = false; if use_mcc { std::mem::swap(&mut scr.cor, &mut scr.mcc); } break; }
        let (ap_m, az_m, al_m) = fraction_to_boundary(model, st, &scr.mcc.dx, &scr.mcc.ds_i, &scr.mcc.dz_l, &scr.mcc.dz_u, &scr.mcc.dlam_i, tau);
        if ap_m >= ap_c + cal.mcc_accept_delta || ap_m.min(az_m).min(al_m) >= ap_c.min(ad_c) + (cal.mcc_accept_delta + 0.01) {
            ap_c = ap_m; az_c = az_m; al_c = al_m; use_mcc = true;
        } else { if use_mcc { std::mem::swap(&mut scr.cor, &mut scr.mcc); } break; }
    }
    Ok((use_mcc, mu_tar))
}

pub fn compute_mehrotra_step(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    fk: &mut FactoredKkt, sess: &mut KktSession, tau: f64, mu_floor: f64,
) -> Result<(KktStep, f64), String> {
    let mut scr = IpmScratch::new(model);
    scr.r_x.copy_from_slice(&ev.grad_f);
    for &(row, col, val) in &ev.je_triplets { scr.r_x[col] += val * st.lam_e[row]; }
    for &(row, col, val) in &ev.ji_triplets { scr.r_x[col] += val * st.lam_i[row]; }
    let (use_mcc, mu_tar) = compute_mehrotra_step_into(model, st, ev, fk, sess, &mut scr, tau, mu_floor, 0.0)?;
    Ok((if use_mcc { scr.mcc } else { scr.cor }, mu_tar))
}

#[allow(clippy::too_many_arguments)]
fn compute_mu_tar(model: &AcOpfModel<'_>, st: &PrimalDualState, aff: &KktStep, mu_curr: f64, mu_floor: f64, delta_h: f64, dual_feas: f64, cal: &acopf_core::IpmCalib) -> f64 {
    let (ap, az, al) = fraction_to_boundary(model, st, &aff.dx, &aff.ds_i, &aff.dz_l, &aff.dz_u, &aff.dlam_i, 1.0);
    let (a_aff, mu_aff) = (ap.min(az).min(al), affine_mu(model, st, aff, ap, az.min(al)));
    let sigma_max = (0.95 - cal.sigma_aff_slope * a_aff).clamp(0.5, 0.95);
    let mut sigma = (mu_aff / mu_curr.max(1e-16)).clamp(0.0, 1.0).powi(3).clamp(1e-3, sigma_max);
    if delta_h > 1e-6 { sigma = sigma.max(cal.sigma_reg_floor); }
    let ratio = dual_feas / mu_curr.max(1e-16);
    if a_aff < 0.5 && dual_feas > 1e-2 && ratio > 1e4 {
        sigma = sigma.max((0.5 + 0.25 * (ratio.log10() - 4.0).clamp(0.0, 2.0)).min(0.95));
    }
    (sigma * mu_curr).max(mu_floor)
}

fn affine_mu(model: &AcOpfModel<'_>, st: &PrimalDualState, aff: &KktStep, ap: f64, ad: f64) -> f64 {
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if model.has_lb[i] { sum += (st.x[i] + ap * aff.dx[i] - model.lb[i]).max(0.0) * (st.z_l[i] + ad * aff.dz_l[i]).max(0.0); cnt += 1; }
        if model.has_ub[i] { sum += (model.ub[i] - (st.x[i] + ap * aff.dx[i])).max(0.0) * (st.z_u[i] + ad * aff.dz_u[i]).max(0.0); cnt += 1; }
    }
    for k in 0..model.mi { sum += (st.s_i[k] + ap * aff.ds_i[k]).max(0.0) * (st.lam_i[k] + ad * aff.dlam_i[k]).max(0.0); cnt += 1; }
    sum / (cnt.max(1) as f64)
}

#[allow(clippy::too_many_arguments)]
fn build_corrector_rhs_from_rx_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, r_x: &[f64], aff: &KktStep,
    mu_tar: f64, mcc: Option<(&KktStep, f64, f64)>, rhs: &mut [f64], r_zl: &mut [f64], r_zu: &mut [f64], r_si: &mut [f64],
) {
    let (nx, me, mi, lo, hi) = (model.nx, model.me, model.mi, 0.1 * mu_tar, 10.0 * mu_tar);
    for i in 0..nx {
        if model.is_fixed[i] { rhs[i] = 0.5 * (model.lb[i] + model.ub[i]) - st.x[i]; r_zl[i] = 0.0; r_zu[i] = 0.0; continue; }
        let mut rx = r_x[i] - st.z_l[i] + st.z_u[i];
        if model.has_lb[i] {
            let dl = (st.x[i] - model.lb[i]).max(1e-15);
            let mut r = dl * st.z_l[i] + aff.dx[i] * aff.dz_l[i] - mu_tar;
            if let Some((c, ap, ad)) = mcc { let v = (dl + ap * c.dx[i]) * (st.z_l[i] + ad * c.dz_l[i]); r -= v.clamp(lo, hi) - v; }
            r_zl[i] = r; rx += r / dl;
        } else { r_zl[i] = 0.0; }
        if model.has_ub[i] {
            let du = (model.ub[i] - st.x[i]).max(1e-15);
            let mut r = du * st.z_u[i] - aff.dx[i] * aff.dz_u[i] - mu_tar;
            if let Some((c, ap, ad)) = mcc { let v = (du - ap * c.dx[i]) * (st.z_u[i] + ad * c.dz_u[i]); r -= v.clamp(lo, hi) - v; }
            r_zu[i] = r; rx -= r / du;
        } else { r_zu[i] = 0.0; }
        rhs[i] = -rx;
    }
    for row in 0..me { rhs[nx + row] = -ev.c_e[row]; }
    for row in 0..mi {
        let mut r = st.s_i[row] * st.lam_i[row] + aff.ds_i[row] * aff.dlam_i[row] - mu_tar;
        if let Some((c, ap, ad)) = mcc { let v = (st.s_i[row] + ap * c.ds_i[row]) * (st.lam_i[row] + ad * c.dlam_i[row]); r -= v.clamp(lo, hi) - v; }
        r_si[row] = r;
        let r_i = ev.c_i[row] + st.s_i[row];
        rhs[nx + me + row] = -(r_i - r / st.lam_i[row].max(1e-15));
    }
}
