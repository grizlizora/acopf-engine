use crate::ipm_handoff::IpmSession;
use crate::kkt_reg::InertiaReg;
use crate::lyapunov_bus::LyapunovBus;
use crate::nlp_eval::evaluate_nlp_into;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::evaluate_values_only;
use acopf_linalg::{factorize_numeric_sqd, norm_inf, ruiz_equilibrate_pow2, ruiz_equilibrate_pow2_warm_csr, scale_vec_pow2_into, PrecondSolve, SqdFactorView, SymCscMatrix};

#[inline]
fn csc_add(csc: &mut SymCscMatrix, a: usize, b: usize, v: f64) {
    let (r, c) = if a <= b { (a, b) } else { (b, a) };
    let (lo, hi) = (csc.col_ptr[c], csc.col_ptr[c + 1]);
    if let Ok(off) = csc.row_idx[lo..hi].binary_search(&r) { csc.values[lo + off] += v; }
}
#[inline]
fn gn_merit(c_e: &[f64], c_i: &[f64]) -> (f64, f64, f64, f64) {
    let (mut ce_sq, mut ci_sq, mut max_ce, mut max_ci) = (0.0, 0.0, 0.0f64, 0.0f64);
    for &v in c_e { ce_sq += v * v; max_ce = max_ce.max(v.abs()); }
    for &v in c_i { if v > 0.0 { ci_sq += v * v; max_ci = max_ci.max(v); } }
    (0.5 * ci_sq + 50.0 * ce_sq, ce_sq, max_ce, max_ci)
}
#[inline]
fn clamp_box(model: &AcOpfModel<'_>, i: usize, v: f64) -> f64 {
    if model.is_fixed[i] { return 0.5 * (model.lb[i] + model.ub[i]); }
    let (mut lo, mut hi) = (if model.has_lb[i] { model.lb[i] + 1e-6 } else { f64::NEG_INFINITY }, if model.has_ub[i] { model.ub[i] - 1e-6 } else { f64::INFINITY });
    if lo >= hi { let m = 0.25 * (model.ub[i] - model.lb[i]).max(0.0); lo = model.lb[i] + m; hi = model.ub[i] - m; }
    v.clamp(lo, hi)
}
/// 2-regime Projected Gauss-Newton Feasibility Restoration reusing existing `SqdSymbolic` (`WP-A` / `F3`).
pub fn try_gn_feasibility_restoration(model: &AcOpfModel<'_>, st: &mut PrimalDualState, bus: &mut LyapunovBus, sess: &mut IpmSession, max_steps: usize) -> Option<f64> {
    if sess.kkt.cached_csc.is_none() || sess.kkt.sym.is_none() || sess.kkt.sqd_ws.is_none() { return None; }
    let (nx, me, mi, ref_bus, x_orig) = (model.nx, model.me, model.mi, model.net.ref_bus_idx, st.x.clone());
    let (m_before, ce_sq_before, ce_before, ci_before) = gn_merit(&sess.ev.c_e, &sess.ev.c_i);
    let (mut m_cur, mut ce_sq_cur, mut ce_cur, mut ci_cur) = (m_before, ce_sq_before, ce_before, ci_before);
    let (n_kkt, nx_free) = (sess.kkt.cond_map.n_kkt, sess.kkt.cond_map.nx_free);
    let (mut rhs, mut dx, mut x_trial) = (vec![0.0; n_kkt], vec![0.0; nx], vec![0.0; nx]);
    let (mut act, mut w_act, mut did_factor) = (vec![false; mi], vec![0.0; mi], false);
    for step in 0..max_steps {
        if ce_cur < 1e-5 && ci_cur < 1e-5 { break; }
        let w_ci = if ce_cur < 2.0 { 1.0 } else if ce_cur < 10.0 { 0.01 } else { 0.0 };
        for r in 0..mi { let c = sess.ev.c_i[r]; act[r] = c > -0.02 && w_ci > 0.0; w_act[r] = if act[r] { w_ci / (1.0 + c.max(0.0)).sqrt() } else { 0.0 }; }
        rhs.fill(0.0); let csc = sess.kkt.cached_csc.as_mut().unwrap(); csc.values.fill(0.0);
        let (map, dslots, mu_b) = (&sess.kkt.cond_map, &sess.kkt.cached_diag_slots, 1e-3);
        for (kf, &i) in map.free_to_x.iter().enumerate() {
            let (mut g, mut h) = (0.0, 1e-4);
            if model.has_lb[i] { let dl = (st.x[i] - model.lb[i]).max(1e-5); g -= mu_b / dl; h += mu_b / (dl * dl); }
            if model.has_ub[i] { let du = (model.ub[i] - st.x[i]).max(1e-5); g += mu_b / du; h += mu_b / (du * du); }
            csc.values[dslots[kf]] += h; rhs[kf] -= g;
        }
        for &(r, c, v) in &sess.ev.je_triplets { if let Some(kc) = map.x_to_kkt[c] { csc_add(csc, kc, nx_free + r, v); } }
        let dc = if ce_cur > 1.0 { 1e-6 } else { 1e-8 };
        for r in 0..me { csc.values[dslots[nx_free + r]] = -dc; rhs[nx_free + r] = -sess.ev.c_e[r]; }
        for r in 0..mi {
            if !sess.kkt.ineq_condensed[r] || !act[r] { continue; }
            let (lo, hi, w, r_act) = (map.ji_ptr[r], map.ji_ptr[r + 1], w_act[r], (sess.ev.c_i[r] + 0.02) * w_act[r]);
            for a in lo..hi {
                let Some(ka) = map.x_to_kkt[sess.ev.ji_triplets[a].1] else { continue; };
                let va = sess.ev.ji_triplets[a].2;
                rhs[ka] -= va * r_act;
                for b in a..hi { if let Some(kb) = map.x_to_kkt[sess.ev.ji_triplets[b].1] { csc_add(csc, ka, kb, w * va * sess.ev.ji_triplets[b].2); } }
            }
        }
        for (ep, &r) in map.exp_ineqs.iter().enumerate() {
            let rk = nx_free + me + ep;
            if act[r] {
                for p in map.ji_ptr[r]..map.ji_ptr[r + 1] { if let Some(kc) = map.x_to_kkt[sess.ev.ji_triplets[p].1] { csc_add(csc, kc, rk, sess.ev.ji_triplets[p].2); } }
                csc.values[dslots[rk]] = -1.0 / w_act[r].max(1e-12); rhs[rk] = -(sess.ev.c_i[r] + 0.02);
            } else { csc.values[dslots[rk]] = -1.0; }
        }
        if step == 0 || sess.kkt.scaling.as_ref().map_or(true, |sc| sc.exponents.len() != n_kkt) {
            sess.kkt.scaling = Some(ruiz_equilibrate_pow2(csc, 6)); sess.kkt.ruiz_norms.resize(n_kkt, 0.0);
        } else {
            let csr_v = sess.kkt.gmres_ws.csr_cache.as_ref().filter(|(ch, v)| *ch != 0 && *ch == csc.pattern_hash && v.n == n_kkt).map(|(_, v)| v);
            ruiz_equilibrate_pow2_warm_csr(csc, csr_v, sess.kkt.scaling.as_mut().unwrap(), 2, &mut sess.kkt.ruiz_norms);
        }
        let (sc, sym, ws) = (sess.kkt.scaling.as_ref().unwrap(), sess.kkt.sym.as_ref().unwrap(), sess.kkt.sqd_ws.as_mut().unwrap());
        ws.ensure_for(sym);
        sym.pattern.scatter_scaled_pow2_into(&csc.values, sc, &mut ws.ap_vals);
        sess.kkt.factor_calls += 1;
        let Ok(inh) = factorize_numeric_sqd(sym, ws, nx_free, 1e-14) else { break; };
        if inh.zero > 0 { break; }
        did_factor = true;
        if sess.kkt.srhs.len() != n_kkt { sess.kkt.srhs.resize(n_kkt, 0.0); sess.kkt.sol_unscaled.resize(n_kkt, 0.0); }
        sess.kkt.gmres_ws.ensure(n_kkt, 2); let need = n_kkt + sym.fwd_spill_len;
        if sess.kkt.gmres_ws.solve_buf.len() < need { sess.kkt.gmres_ws.solve_buf.resize(need, 0.0); }
        scale_vec_pow2_into(&rhs, sc, &mut sess.kkt.srhs);
        SqdFactorView { sym, ws }.solve_in_place(&sess.kkt.srhs, &mut sess.kkt.gmres_ws.x, &mut sess.kkt.gmres_ws.solve_buf);
        scale_vec_pow2_into(&sess.kkt.gmres_ws.x, sc, &mut sess.kkt.sol_unscaled);
        dx.fill(0.0); for (kf, &i) in map.free_to_x.iter().enumerate() { dx[i] = sess.kkt.sol_unscaled[kf]; }
        if !norm_inf(&dx).is_finite() || norm_inf(&dx) < 1e-12 { break; }
        let (mut alpha, mut accepted) = (1.0f64, false);
        for _ in 0..10 {
            for i in 0..nx { x_trial[i] = clamp_box(model, i, st.x[i] + alpha * dx[i]); }
            x_trial[ref_bus] = 0.0;
            evaluate_values_only(model, &x_trial, &mut sess.eval_buf);
            let (mt, ce_sq_t, cet, cit) = gn_merit(&sess.eval_buf.c_e, &sess.eval_buf.c_i);
            let ok = if w_ci == 0.0 { ce_sq_t.is_finite() && ce_sq_t < ce_sq_cur * (1.0 - 1e-4 * alpha) }
                else { (mt.is_finite() && mt < m_cur * (1.0 - 1e-4 * alpha)) || (cit < ci_cur * (1.0 - 1e-4 * alpha) && cet <= ce_cur.max(0.1)) };
            if ok { st.x.copy_from_slice(&x_trial); m_cur = mt; ce_sq_cur = ce_sq_t; ce_cur = cet; ci_cur = cit; accepted = true; break; }
            alpha *= 0.5;
        }
        if !accepted { break; }
        evaluate_nlp_into(model, &st.x, &mut sess.ev);
    }
    if (m_cur < 0.5 * m_before && (ce_cur < 0.5 * ce_before || ci_cur < 0.5 * ci_before))
        || (ce_cur < 0.1 * ce_before && ce_cur < 1.0 && ci_cur <= ci_before * 1.1) {
        let mu_new = 0.05;
        for k in 0..mi { st.s_i[k] = (-sess.ev.c_i[k]).max(1e-2); st.lam_i[k] = (mu_new / st.s_i[k]).clamp(1e-4, 1.0); }
        for i in 0..nx {
            st.z_l[i] = if !model.is_fixed[i] && model.has_lb[i] { (mu_new / (st.x[i] - model.lb[i]).max(1e-3)).clamp(1e-4, 10.0) } else { 0.0 };
            st.z_u[i] = if !model.is_fixed[i] && model.has_ub[i] { (mu_new / (model.ub[i] - st.x[i]).max(1e-3)).clamp(1e-4, 10.0) } else { 0.0 };
        }
        st.lam_e.fill(0.0);
        if did_factor {
            rhs.fill(0.0);
            for (kf, &i) in sess.kkt.cond_map.free_to_x.iter().enumerate() { rhs[kf] = -(sess.ev.grad_f[i] - st.z_l[i] + st.z_u[i]); }
            for &(r, c, v) in &sess.ev.ji_triplets { if let Some(kc) = sess.kkt.cond_map.x_to_kkt[c] { rhs[kc] -= v * st.lam_i[r]; } }
            let (sc, sym, ws) = (sess.kkt.scaling.as_ref().unwrap(), sess.kkt.sym.as_ref().unwrap(), sess.kkt.sqd_ws.as_ref().unwrap());
            scale_vec_pow2_into(&rhs, sc, &mut sess.kkt.srhs);
            SqdFactorView { sym, ws }.solve_in_place(&sess.kkt.srhs, &mut sess.kkt.gmres_ws.x, &mut sess.kkt.gmres_ws.solve_buf);
            scale_vec_pow2_into(&sess.kkt.gmres_ws.x, sc, &mut sess.kkt.sol_unscaled);
            let lam_ls = &sess.kkt.sol_unscaled[nx_free..nx_free + me];
            if norm_inf(lam_ls) <= 1e3 { st.lam_e.copy_from_slice(lam_ls); }
        }
        sess.kkt.scaling = None; bus.reset_filter(); bus.prev_dx = None; bus.rho = 10.0; bus.gamma_elastic = 10.0;
        let cal = sess.reg.cal; sess.reg = InertiaReg { cal, ..InertiaReg::default() }; sess.p7_systemic_collapse = false;
        return Some(mu_new);
    }
    sess.kkt.scaling = None; st.x.copy_from_slice(&x_orig); evaluate_nlp_into(model, &st.x, &mut sess.ev); None
}
