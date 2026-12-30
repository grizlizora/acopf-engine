use crate::fas_kkt_ctx::FasKktCtx;
use crate::nlp_eval::{evaluate_nlp_into, NlpEval};
use crate::nlp_model::{push_interior_eps, AcOpfModel, PrimalDualState};
use crate::nlp_values::{evaluate_trial_values, EvalBuf};
use acopf_linalg::norm_inf;

fn factor_pf_in_ctx(model: &AcOpfModel<'_>, ev: &NlpEval, sl_gen: Option<usize>, ctx: &mut FasKktCtx) -> bool {
    let (nb, ng, nx_free, n_eq) = (model.nb, model.active_gens.len(), ctx.map.nx_free, (2 * model.nb + 1).min(model.me));
    ctx.zero_values();
    for (kf, &x_idx) in ctx.map.free_to_x.iter().enumerate() {
        let is_pf_var = x_idx < 2 * nb || sl_gen.is_some_and(|sk| x_idx == 2 * nb + sk || x_idx == 2 * nb + ng + sk);
        ctx.csc.values[ctx.diag_slots[kf]] = if is_pf_var { 1e-3 } else { 1e6 };
    }
    for &(r, c, v) in &ev.je_triplets {
        if r >= n_eq { continue; }
        if let Some(kc) = ctx.map.x_to_kkt[c] { ctx.add_sym(kc, nx_free + r, v); }
    }
    for r in 0..model.me { ctx.csc.values[ctx.diag_slots[nx_free + r]] = if r < n_eq { -1e-7 } else { -1.0 }; }
    ctx.factor_numeric()
}

/// Dishonest Newton AC Power-Flow smoother reusing unified `FasKktCtx` (0 ND, 1 refresh, up to 6 steps, `#22`).
pub fn smooth_pf_dishonest_newton_ctx(
    model: &AcOpfModel<'_>, st: &mut PrimalDualState, ev: &mut NlpEval, ctx: &mut FasKktCtx,
) {
    let (nb, ng, nx_free) = (model.nb, model.active_gens.len(), ctx.map.nx_free);
    let sl_gen = model.active_gens.iter().position(|&gi| model.net.generators[gi].bus_idx == model.net.ref_bus_idx);
    let n_eq = (2 * nb + 1).min(model.me);
    let mut cur_norm = norm_inf(&ev.c_e[..n_eq]);
    if cur_norm < 1e-6 || !factor_pf_in_ctx(model, ev, sl_gen, ctx) { return; }

    let mut cur_ce = ev.c_e[..n_eq].to_vec();
    let mut buf = EvalBuf::new(model);
    let mut refreshed = false;
    for step in 0..6 {
        ctx.rhs.fill(0.0);
        for r in 0..n_eq { ctx.rhs[nx_free + r] = -cur_ce[r]; }
        ctx.solve_rhs();
        if !norm_inf(&ctx.sol[..nx_free]).is_finite() { break; }

        let (mut alpha, mut accepted) = (1.0f64, false);
        for _ in 0..6 {
            buf.x_trial.copy_from_slice(&st.x);
            for i in 0..nb {
                if i != model.net.ref_bus_idx {
                    if let Some(kc) = ctx.map.x_to_kkt[i] { buf.x_trial[i] += alpha * ctx.sol[kc]; }
                }
                if let Some(kc) = ctx.map.x_to_kkt[nb + i] {
                    buf.x_trial[nb + i] = push_interior_eps(st.x[nb + i] + alpha * ctx.sol[kc], model.lb[nb + i], model.ub[nb + i], model.is_fixed[nb + i], 1e-6);
                }
            }
            if let Some(sk) = sl_gen {
                for &idx in &[2 * nb + sk, 2 * nb + ng + sk] {
                    if let Some(kc) = ctx.map.x_to_kkt[idx] {
                        buf.x_trial[idx] = push_interior_eps(st.x[idx] + alpha * ctx.sol[kc], model.lb[idx], model.ub[idx], model.is_fixed[idx], 1e-6);
                    }
                }
            }
            evaluate_trial_values(model, &mut buf);
            let tr_norm = norm_inf(&buf.c_e[..n_eq]);
            if tr_norm < cur_norm * (1.0 - 1e-3 * alpha) {
                st.x.copy_from_slice(&buf.x_trial); cur_ce.copy_from_slice(&buf.c_e[..n_eq]);
                cur_norm = tr_norm; accepted = true; break;
            }
            alpha *= 0.5;
        }
        if cur_norm < 1e-6 { break; }
        if (!accepted || (step == 2 && alpha < 0.5)) && !refreshed {
            refreshed = true;
            evaluate_nlp_into(model, &st.x, ev);
            cur_ce.copy_from_slice(&ev.c_e[..n_eq]);
            cur_norm = norm_inf(&cur_ce);
            if factor_pf_in_ctx(model, ev, sl_gen, ctx) { continue; }
            break;
        }
        if !accepted { break; }
    }
}

/// Standalone wrapper preserving backward compatibility for direct callers/tests.
pub fn smooth_pf_dishonest_newton(model: &AcOpfModel<'_>, st: &mut PrimalDualState) {
    let mut ev = crate::nlp_eval::evaluate_nlp(model, &st.x);
    let mut ctx = FasKktCtx::build(model, st, &ev);
    smooth_pf_dishonest_newton_ctx(model, st, &mut ev, &mut ctx);
}
