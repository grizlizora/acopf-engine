use crate::fb_complementarity::fischer_burmeister_box;
use crate::kkt_assembly::KktStep;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::SymCscMatrix;

pub const W_ACT_BOX: f64 = 1e4;

/// Builds exact condensed PDAS KKT diagonal weights and RHS over `nx_free + me + cand_ineqs.len()` (`#23`).
pub fn build_pdas_diags_and_rhs_cond(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, active: &[bool],
    eps_fb: f64, free_to_x: &[usize], cand_ineqs: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let (nx, me, nb, ng) = (model.nx, model.me, model.nb, model.active_gens.len());
    let (nx_free, nc) = (free_to_x.len(), cand_ineqs.len());
    let mut r_x = ev.grad_f.clone();
    for &(r, c, v) in &ev.je_triplets { r_x[c] += v * st.lam_e[r]; }
    for &(r, c, v) in &ev.ji_triplets { if active[2 * nx + r] { r_x[c] += v * st.lam_i[r]; } }

    let (mut diag_w, mut rhs) = (vec![0.0; nx_free + me + nc], vec![0.0; nx_free + me + nc]);
    let q_start = 2 * nb + ng;
    for (kf, &i) in free_to_x.iter().enumerate() {
        let (act_l, act_u) = (model.has_lb[i] && active[2 * i], model.has_ub[i] && active[2 * i + 1]);
        if i >= q_start && model.has_lb[i] && model.has_ub[i] && !act_l && !act_u {
            let g_idx = model.active_gens[i - q_start];
            let w_g = st.lam_e[nb + model.net.generators[g_idx].bus_idx];
            let fb = fischer_burmeister_box(st.x[i], model.lb[i], model.ub[i], w_g, eps_fb);
            let dw_eff = fb.d_dw.min(fb.d_dq / 1e6).min(-1e-15);
            diag_w[kf] = (fb.d_dq / dw_eff).max(1e-10);
            rhs[kf] = -fb.value / dw_eff;
        } else if act_l {
            diag_w[kf] = W_ACT_BOX; rhs[kf] = W_ACT_BOX * (model.lb[i] - st.x[i]);
        } else if act_u {
            diag_w[kf] = W_ACT_BOX; rhs[kf] = W_ACT_BOX * (model.ub[i] - st.x[i]);
        } else {
            diag_w[kf] = 1e-10; rhs[kf] = -r_x[i];
        }
    }
    for r in 0..me { rhs[nx_free + r] = -ev.c_e[r]; }
    for &(r, c, v) in &ev.je_triplets {
        if model.is_fixed[c] { rhs[nx_free + r] -= v * (0.5 * (model.lb[c] + model.ub[c]) - st.x[c]); }
    }
    for (pos, &r) in cand_ineqs.iter().enumerate() {
        if active[2 * nx + r] { diag_w[nx_free + me + pos] = -1e-12; rhs[nx_free + me + pos] = -ev.c_i[r]; }
        else { diag_w[nx_free + me + pos] = -1.0; rhs[nx_free + me + pos] = st.lam_i[r]; }
    }
    (diag_w, rhs)
}

/// Linear-in-alpha consistent dual recovery from condensed PDAS KKT solution (`#23`).
#[allow(clippy::too_many_arguments)]
pub fn recover_pdas_step_cond(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, h_mat: &SymCscMatrix,
    active: &[bool], free_to_x: &[usize], cand_ineqs: &[usize], sol: &[f64], extra_dlam: &[(usize, f64)],
) -> KktStep {
    let (nx, me, mi, nx_free) = (model.nx, model.me, model.mi, free_to_x.len());
    let mut dx = vec![0.0; nx];
    for i in 0..nx { if model.is_fixed[i] { dx[i] = 0.5 * (model.lb[i] + model.ub[i]) - st.x[i]; } }
    for (kf, &i) in free_to_x.iter().enumerate() { dx[i] = sol[kf]; }
    let dlam_e = sol[nx_free..nx_free + me].to_vec();
    let mut dlam_i = vec![0.0; mi];
    for (pos, &r) in cand_ineqs.iter().enumerate() { dlam_i[r] = sol[nx_free + me + pos]; }
    for &(r, dl) in extra_dlam { dlam_i[r] = dl; }
    let (mut dz_l, mut dz_u, mut ds_i) = (vec![0.0; nx], vec![0.0; nx], vec![0.0; mi]);
    let mut g_plus = h_mat.matvec(&dx);
    for i in 0..nx { g_plus[i] += ev.grad_f[i]; }
    for &(r, c, v) in &ev.je_triplets { g_plus[c] += v * (st.lam_e[r] + dlam_e[r]); }
    for &(r, c, v) in &ev.ji_triplets {
        let li = if active[2 * nx + r] { (st.lam_i[r] + dlam_i[r]).max(0.0) } else { 0.0 };
        g_plus[c] += v * li;
    }
    let q_start = 2 * model.nb + model.active_gens.len();
    for i in 0..nx {
        if model.is_fixed[i] { continue; }
        let (act_l, act_u) = (model.has_lb[i] && active[2 * i], model.has_ub[i] && active[2 * i + 1]);
        let is_fb_q = i >= q_start && model.has_lb[i] && model.has_ub[i] && !act_l && !act_u;
        dz_l[i] = if act_l || is_fb_q { g_plus[i].max(0.0) - st.z_l[i] } else { -st.z_l[i] };
        dz_u[i] = if act_u || is_fb_q { (-g_plus[i]).max(0.0) - st.z_u[i] } else { -st.z_u[i] };
    }
    for k in 0..mi {
        if active[2 * nx + k] { ds_i[k] = -st.s_i[k]; }
        else { dlam_i[k] = -st.lam_i[k]; ds_i[k] = (-ev.c_i[k]).max(1e-12) - st.s_i[k]; }
    }
    KktStep { dx, dlam_e, dlam_i, ds_i, dz_l, dz_u, delta_h: 0.0 }
}
