use crate::kkt_assembly::KktStep;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::norm_inf;

/// Load-normalization scale `1.0 + max_bus(|pd|, |qd|)` for scale-invariant feasibility checks.
pub fn load_norm_scale(model: &AcOpfModel<'_>) -> f64 {
    1.0 + model.net.buses.iter().fold(0.0f64, |m, b| m.max(b.pd.abs()).max(b.qd.abs()))
}

/// IPOPT average-L1 scaled KKT residuals `(feas_raw, dual_scaled, comp_scaled)`.
pub fn kkt_residuals_into(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, r_x: &mut [f64]) -> (f64, f64, f64) {
    let mut feas = norm_inf(&ev.c_e);
    for k in 0..model.mi { feas = feas.max((ev.c_i[k] + st.s_i[k]).abs()); }
    r_x.copy_from_slice(&ev.grad_f);
    for &(row, col, val) in &ev.je_triplets { r_x[col] += val * st.lam_e[row]; }
    for &(row, col, val) in &ev.ji_triplets { r_x[col] += val * st.lam_i[row]; }
    let (mut dual, mut comp, mut l1_z, mut n_free) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        n_free += 1;
        dual = dual.max((r_x[i] - st.z_l[i] + st.z_u[i]).abs());
        if model.has_lb[i] { comp = comp.max(((st.x[i] - model.lb[i]) * st.z_l[i]).abs()); l1_z += st.z_l[i].abs(); }
        if model.has_ub[i] { comp = comp.max(((model.ub[i] - st.x[i]) * st.z_u[i]).abs()); l1_z += st.z_u[i].abs(); }
    }
    let mut l1_lam = st.lam_e.iter().map(|v| v.abs()).sum::<f64>();
    for k in 0..model.mi { comp = comp.max((st.s_i[k] * st.lam_i[k]).abs()); l1_lam += st.lam_i[k].abs(); }
    let denom = 100.0 * (model.me + model.mi + 2 * n_free).max(1) as f64;
    let lam_inf = norm_inf(&st.lam_e).max(norm_inf(&st.lam_i));
    let s_d = 1.0f64.max((l1_lam + l1_z) / denom).max(norm_inf(&ev.grad_f) / 100.0).max(lam_inf / 100.0);
    (feas, dual / s_d, comp / s_d)
}

pub fn kkt_residuals(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval) -> (f64, f64, f64) {
    let mut r_x = vec![0.0; model.nx];
    kkt_residuals_into(model, st, ev, &mut r_x)
}

/// Average complementarity barrier `mu = sum_i (s_i z_i) / n_comp`.
pub fn average_mu(model: &AcOpfModel<'_>, st: &PrimalDualState) -> f64 {
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if model.has_lb[i] { sum += ((st.x[i] - model.lb[i]) * st.z_l[i]).max(0.0); cnt += 1; }
        if model.has_ub[i] { sum += ((model.ub[i] - st.x[i]) * st.z_u[i]).max(0.0); cnt += 1; }
    }
    for k in 0..model.mi { sum += (st.s_i[k] * st.lam_i[k]).max(0.0); cnt += 1; }
    sum / (cnt.max(1) as f64)
}
#[allow(clippy::too_many_arguments)]
pub fn fraction_to_boundary(
    model: &AcOpfModel<'_>, st: &PrimalDualState, dx: &[f64], ds_i: &[f64], dz_l: &[f64], dz_u: &[f64], dlam_i: &[f64], tau: f64,
) -> (f64, f64, f64) {
    let (mut ap, mut az, mut al) = (1.0f64, 1.0f64, 1.0f64);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if !dx[i].is_finite() { return (0.0, 0.0, 0.0); }
        if model.has_lb[i] {
            if !dz_l[i].is_finite() { return (0.0, 0.0, 0.0); }
            if dx[i] < 0.0 { ap = ap.min(-tau * (st.x[i] - model.lb[i]) / dx[i]); }
            if dz_l[i] < 0.0 { az = az.min(-tau * st.z_l[i] / dz_l[i]); }
        }
        if model.has_ub[i] {
            if !dz_u[i].is_finite() { return (0.0, 0.0, 0.0); }
            if dx[i] > 0.0 { ap = ap.min(tau * (model.ub[i] - st.x[i]) / dx[i]); }
            if dz_u[i] < 0.0 { az = az.min(-tau * st.z_u[i] / dz_u[i]); }
        }
    }
    for k in 0..model.mi {
        if !ds_i[k].is_finite() || !dlam_i[k].is_finite() { return (0.0, 0.0, 0.0); }
        if ds_i[k] < 0.0 { ap = ap.min(-tau * st.s_i[k] / ds_i[k]); }
        if dlam_i[k] < 0.0 { al = al.min(-tau * st.lam_i[k] / dlam_i[k]); }
    }
    (ap.clamp(1e-12, 1.0), az.clamp(1e-12, 1.0), al.clamp(1e-12, 1.0))
}

/// Scale-relative synchronized primal-dual step with IPOPT Eq. 16 barrier multiplier safeguard.
pub fn apply_sync_step(model: &AcOpfModel<'_>, st: &mut PrimalDualState, s: &KktStep, ap: f64, az_max: f64, al_max: f64, mu: f64) {
    let (a_lame, a_lami, a_z, kappa, mu_s) = (ap.min(al_max), ap.min(al_max), az_max.min(2.0 * ap), if mu < 1e-6 { 1e10 } else { 1e8 }, mu.max(1e-14));
    for i in 0..model.nx {
        if model.is_fixed[i] { st.x[i] = 0.5 * (model.lb[i] + model.ub[i]); continue; }
        st.x[i] += ap * s.dx[i];
        if model.has_lb[i] {
            let (dl, z) = ((st.x[i] - model.lb[i]).max(1e-15), (st.z_l[i] + a_z * s.dz_l[i]).max(1e-15));
            let hi = (kappa * mu_s / dl).min(1e12);
            st.z_l[i] = z.clamp((mu_s / (kappa * dl)).min(hi), hi);
        }
        if model.has_ub[i] {
            let (du, z) = ((model.ub[i] - st.x[i]).max(1e-15), (st.z_u[i] + a_z * s.dz_u[i]).max(1e-15));
            let hi = (kappa * mu_s / du).min(1e12);
            st.z_u[i] = z.clamp((mu_s / (kappa * du)).min(hi), hi);
        }
    }
    for k in 0..model.me { st.lam_e[k] += a_lame * s.dlam_e[k]; }
    for k in 0..model.mi {
        st.s_i[k] = (st.s_i[k] + ap * s.ds_i[k]).max(1e-14);
        let l = (st.lam_i[k] + a_lami * s.dlam_i[k]).max(1e-15);
        let hi = (kappa * mu_s / st.s_i[k]).min(1e12);
        st.lam_i[k] = l.clamp((mu_s / (kappa * st.s_i[k])).min(hi), hi);
    }
}

/// Dimension-normalized RMS constraint violation `sqrt((||c_e||_2^2 + ||c_i + s_i||_2^2) / m)`.
pub fn infeas_rms(c_e: &[f64], c_i: &[f64], s_i: &[f64]) -> f64 {
    let m = (c_e.len() + c_i.len()).max(1) as f64;
    let sq = c_e.iter().map(|v| v * v).sum::<f64>()
        + c_i.iter().zip(s_i).map(|(c, s)| { let r = c + s; r * r }).sum::<f64>();
    (sq / m).sqrt()
}

pub fn barrier_obj(model: &AcOpfModel<'_>, x: &[f64], s_i: &[f64], obj_scaled: f64, mu: f64) -> f64 {
    let mut b = 0.0;
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if model.has_lb[i] { b -= mu * (x[i] - model.lb[i]).max(1e-15).ln(); }
        if model.has_ub[i] { b -= mu * (model.ub[i] - x[i]).max(1e-15).ln(); }
    }
    for &s in s_i { b -= mu * s.max(1e-15).ln(); }
    obj_scaled + b
}

pub fn barrier_dir_deriv(model: &AcOpfModel<'_>, st: &PrimalDualState, grad_f: &[f64], s: &KktStep, mu: f64) -> f64 {
    let mut d = 0.0;
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        d += grad_f[i] * s.dx[i];
        if model.has_lb[i] { d -= mu * s.dx[i] / (st.x[i] - model.lb[i]).max(1e-15); }
        if model.has_ub[i] { d += mu * s.dx[i] / (model.ub[i] - st.x[i]).max(1e-15); }
    }
    for k in 0..model.mi { d -= mu * s.ds_i[k] / st.s_i[k].max(1e-15); }
    d
}
