use crate::fas_kkt_ctx::FasKktCtx;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::norm_inf;

/// Single-pass Physics-Consistent H4 Dual Prolongation reusing `FasKktCtx` (`#22`):
/// Schur-condenses active inequalities (`(1/reg_i) * J_{i,act}^T J_{i,act}`) directly into the
/// unified fine KKT pattern (0 extra ND!), solves for `(u, dlam_e)`, recovers `dlam_i`, and
/// applies `recover_bound_duals`.
pub fn prolongate_duals_free_ls_ctx(
    model: &AcOpfModel<'_>, st: &mut PrimalDualState, ev: &NlpEval, mu_ws: f64, ctx: &mut FasKktCtx,
) {
    let (nx, me, mi, nx_free) = (model.nx, model.me, model.mi, ctx.map.nx_free);
    let lam_cap = norm_inf(&ev.grad_f).max(norm_inf(&st.lam_e)).max(1.0) * 1e3;
    let s_floor = mu_ws.sqrt().max(1e-5);
    for k in 0..mi {
        st.s_i[k] = (-ev.c_i[k]).max(s_floor);
        st.lam_i[k] = (mu_ws / st.s_i[k]).clamp(1e-8, lam_cap);
    }

    let mut is_free = vec![false; nx];
    let mut n_free = 0usize;
    for i in 0..nx {
        if model.is_fixed[i] { continue; }
        let span = (model.ub[i] - model.lb[i]).abs().min(10.0).max(1e-3);
        let near_l = model.has_lb[i] && (st.x[i] - model.lb[i]) < 5e-3 * span;
        let near_u = model.has_ub[i] && (model.ub[i] - st.x[i]) < 5e-3 * span;
        if !near_l && !near_u { is_free[i] = true; n_free += 1; }
    }
    let act_ineq: Vec<usize> = (0..mi).filter(|&k| ev.c_i[k] > -1e-2).collect();
    let mut g_base = ev.grad_f.clone();
    for &(r, c, v) in &ev.je_triplets { g_base[c] += v * st.lam_e[r]; }
    for &(r, c, v) in &ev.ji_triplets { g_base[c] += v * st.lam_i[r]; }
    let g_free_before = (0..nx).filter(|&i| is_free[i]).map(|i| g_base[i].abs()).fold(0.0, f64::max);

    if n_free > 0 {
        let inv_reg_i = 100.0f64; // reg_i = 1e-2 -> Schur weight 1 / reg_i = 100.0
        ctx.zero_values();
        for (kf, &x_idx) in ctx.map.free_to_x.iter().enumerate() {
            ctx.csc.values[ctx.diag_slots[kf]] = if is_free[x_idx] { 1.0 } else { 1e6 };
        }
        for &(r, c, v) in &ev.je_triplets {
            if let Some(kc) = ctx.map.x_to_kkt[c] {
                if is_free[c] { ctx.add_sym(kc, nx_free + r, v); }
            }
        }
        for &k in &act_ineq {
            let (lo, hi) = (model.ji_ptr[k], model.ji_ptr[k + 1]);
            for a in lo..hi {
                let (_, ca, va) = ev.ji_triplets[a];
                if !is_free[ca] { continue; }
                let Some(ka) = ctx.map.x_to_kkt[ca] else { continue; };
                for b in a..hi {
                    let (_, cb, vb) = ev.ji_triplets[b];
                    if !is_free[cb] { continue; }
                    let Some(kb) = ctx.map.x_to_kkt[cb] else { continue; };
                    ctx.add_sym(ka, kb, inv_reg_i * va * vb);
                }
            }
        }
        for r in 0..me { ctx.csc.values[ctx.diag_slots[nx_free + r]] = -1e-2; }
        ctx.rhs.fill(0.0);
        for (kf, &x_idx) in ctx.map.free_to_x.iter().enumerate() {
            if is_free[x_idx] { ctx.rhs[kf] = -g_base[x_idx]; }
        }
        if ctx.factor_numeric() {
            ctx.solve_rhs();
            let dlam_e = &ctx.sol[nx_free..nx_free + me];
            let step_lim = 10.0 * norm_inf(&st.lam_e).max(10.0);
            if norm_inf(dlam_e).is_finite() && norm_inf(dlam_e) <= step_lim {
                let mut dlam_i = vec![0.0f64; act_ineq.len()];
                for (pos, &k) in act_ineq.iter().enumerate() {
                    let mut dot = 0.0;
                    for &(_, c, v) in &ev.ji_triplets[model.ji_ptr[k]..model.ji_ptr[k + 1]] {
                        if is_free[c] { if let Some(kc) = ctx.map.x_to_kkt[c] { dot += v * ctx.sol[kc]; } }
                    }
                    dlam_i[pos] = inv_reg_i * dot;
                }
                let mut g_try = g_base;
                for &(r, c, v) in &ev.je_triplets { g_try[c] += v * dlam_e[r]; }
                for (pos, &k) in act_ineq.iter().enumerate() {
                    let new_li = (st.lam_i[k] + dlam_i[pos]).clamp(1e-8, lam_cap);
                    let dl = new_li - st.lam_i[k];
                    for &(_, c, v) in &ev.ji_triplets[model.ji_ptr[k]..model.ji_ptr[k + 1]] { g_try[c] += v * dl; }
                }
                let g_free_after = (0..nx).filter(|&i| is_free[i]).map(|i| g_try[i].abs()).fold(0.0, f64::max);
                if g_free_after < g_free_before {
                    for r in 0..me { st.lam_e[r] += dlam_e[r]; }
                    for (pos, &k) in act_ineq.iter().enumerate() { st.lam_i[k] = (st.lam_i[k] + dlam_i[pos]).clamp(1e-8, lam_cap); }
                }
            }
        }
    }
    recover_bound_duals(model, st, ev, mu_ws);
}

pub fn prolongate_duals_free_ls(model: &AcOpfModel<'_>, st: &mut PrimalDualState, ev: &NlpEval, mu_ws: f64) {
    let mut ctx = FasKktCtx::build(model, st, ev);
    prolongate_duals_free_ls_ctx(model, st, ev, mu_ws, &mut ctx);
}

/// Exact stationarity recovery of `(z_l, z_u)` with positive barrier floor.
pub fn recover_bound_duals(model: &AcOpfModel<'_>, st: &mut PrimalDualState, ev: &NlpEval, mu_ws: f64) {
    let mut g = ev.grad_f.clone();
    for &(r, c, v) in &ev.je_triplets { g[c] += v * st.lam_e[r]; }
    for &(r, c, v) in &ev.ji_triplets { g[c] += v * st.lam_i[r]; }
    let (lam_cap, d_floor) = (norm_inf(&ev.grad_f).max(norm_inf(&st.lam_e)).max(1.0) * 1e3, mu_ws.sqrt().max(1e-4));
    for i in 0..model.nx {
        if model.is_fixed[i] { st.z_l[i] = 0.0; st.z_u[i] = 0.0; continue; }
        let (dl, du) = ((st.x[i] - model.lb[i]).max(d_floor), (model.ub[i] - st.x[i]).max(d_floor));
        if model.has_lb[i] { st.z_l[i] = g[i].max(mu_ws / dl).clamp(1e-8, lam_cap); }
        if model.has_ub[i] { st.z_u[i] = (-g[i]).max(mu_ws / du).clamp(1e-8, lam_cap); }
    }
}
