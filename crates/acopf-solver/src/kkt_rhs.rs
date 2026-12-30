use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};

/// Zero-alloc primal-dual KKT RHS builder reusing precomputed `r_x = grad_f + J_e^T lam_e + J_i^T lam_i` (`#15`).
#[allow(clippy::too_many_arguments)]
pub fn build_kkt_rhs_from_rx_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, mu: f64,
    r_x: &[f64], rhs: &mut [f64], r_zl: &mut [f64], r_zu: &mut [f64], r_si: &mut [f64],
) {
    let (nx, me, mi) = (model.nx, model.me, model.mi);
    for i in 0..nx {
        if model.is_fixed[i] {
            rhs[i] = 0.5 * (model.lb[i] + model.ub[i]) - st.x[i];
            r_zl[i] = 0.0; r_zu[i] = 0.0;
            continue;
        }
        let mut rx = r_x[i] - st.z_l[i] + st.z_u[i];
        if model.has_lb[i] {
            let dl = (st.x[i] - model.lb[i]).max(1e-15);
            r_zl[i] = dl * st.z_l[i] - mu;
            rx += r_zl[i] / dl;
        } else { r_zl[i] = 0.0; }
        if model.has_ub[i] {
            let du = (model.ub[i] - st.x[i]).max(1e-15);
            r_zu[i] = du * st.z_u[i] - mu;
            rx -= r_zu[i] / du;
        } else { r_zu[i] = 0.0; }
        rhs[i] = -rx;
    }
    for row in 0..me { rhs[nx + row] = -ev.c_e[row]; }
    for row in 0..mi {
        r_si[row] = st.s_i[row] * st.lam_i[row] - mu;
        let r_i = ev.c_i[row] + st.s_i[row];
        rhs[nx + me + row] = -(r_i - r_si[row] / st.lam_i[row].max(1e-15));
    }
}

/// Zero-alloc primal-dual KKT RHS builder computing `r_x` from scratch (backward-compatible).
#[allow(clippy::too_many_arguments)]
pub fn build_kkt_rhs_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, mu: f64,
    r_x: &mut [f64], rhs: &mut [f64], r_zl: &mut [f64], r_zu: &mut [f64], r_si: &mut [f64],
) {
    r_x.copy_from_slice(&ev.grad_f);
    for &(row, col, val) in &ev.je_triplets { r_x[col] += val * st.lam_e[row]; }
    for &(row, col, val) in &ev.ji_triplets { r_x[col] += val * st.lam_i[row]; }
    build_kkt_rhs_from_rx_into(model, st, ev, mu, r_x, rhs, r_zl, r_zu, r_si);
}

pub fn build_kkt_rhs(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, mu: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (nx, me, mi) = (model.nx, model.me, model.mi);
    let (mut rx, mut rhs, mut rzl, mut rzu, mut rsi) = (vec![0.0; nx], vec![0.0; nx + me + mi], vec![0.0; nx], vec![0.0; nx], vec![0.0; mi]);
    build_kkt_rhs_into(model, st, ev, mu, &mut rx, &mut rhs, &mut rzl, &mut rzu, &mut rsi);
    (rhs, rzl, rzu, rsi)
}
