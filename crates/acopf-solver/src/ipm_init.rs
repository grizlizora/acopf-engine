//! Gauge-covariant harmonic voltage/angle initializer (`B1`) & barrier re-centering escape (`B4`).
use crate::nlp_model::{AcOpfModel, PrimalDualState};

#[derive(Clone, Copy)]
struct EdgeAdj { nbr: usize, wv: f64, tap_s: f64, wa: f64, shift: f64 }

/// Minimizes gauge-covariant branch-flow energy:
/// `E(v,th) = 0.5*sum |y|^2 (vi/tau - vj)^2 + 0.5*alpha_v*sum (vi - vi0)^2 + 0.5*sum |y|*(ti - tj - phi)^2`
/// via 25 deterministic symmetric Gauss-Seidel sweeps (`O(nbr)`, `< 1 ms`, immune to `x < 0`).
pub fn relax_gauge_harmonic(model: &AcOpfModel<'_>, x: &mut [f64]) {
    let nb = model.nb;
    if nb == 0 || model.active_branches.is_empty() { return; }
    let mut ebuf = crate::nlp_values::EvalBuf::new(model);
    crate::nlp_values::evaluate_values_only(model, x, &mut ebuf);
    let raw_ce = ebuf.c_e.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let raw_ci = ebuf.c_i.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if raw_ci <= 5.0 && raw_ce <= 100.0 { return; }
    let mut deg = vec![0usize; nb];
    let mut has_shift = false;
    for &e in &model.active_branches {
        let br = &model.net.branches[e];
        if br.from_idx == br.to_idx { continue; }
        deg[br.from_idx] += 1; deg[br.to_idx] += 1;
        if br.shift_rad.abs() > 1e-12 { has_shift = true; }
    }
    let mut ptr = vec![0usize; nb + 1];
    for i in 0..nb { ptr[i + 1] = ptr[i] + deg[i]; }
    let mut adj = vec![EdgeAdj { nbr: 0, wv: 0.0, tap_s: 1.0, wa: 0.0, shift: 0.0 }; ptr[nb]];
    let mut cur = ptr[..nb].to_vec();
    for &e in &model.active_branches {
        let br = &model.net.branches[e];
        let (u, v) = (br.from_idx, br.to_idx);
        if u == v { continue; }
        let y_mag = 1.0 / (br.r * br.r + br.x * br.x).max(1e-12).sqrt();
        let inv_t = 1.0 / br.tap.abs().max(1e-6);
        let wv_u = y_mag * y_mag * inv_t * inv_t;
        let wv_v = y_mag * y_mag;
        let pu = cur[u]; cur[u] += 1;
        adj[pu] = EdgeAdj { nbr: v, wv: wv_u, tap_s: br.tap.abs().max(1e-6), wa: y_mag, shift: br.shift_rad };
        let pv = cur[v]; cur[v] += 1;
        adj[pv] = EdgeAdj { nbr: u, wv: wv_v, tap_s: inv_t, wa: y_mag, shift: -br.shift_rad };
    }

    let (mut v0, mut vlo, mut vhi) = (vec![1.0; nb], vec![0.9; nb], vec![1.1; nb]);
    for i in 0..nb {
        v0[i] = x[nb + i];
        let (l, u) = (model.lb[nb + i], model.ub[nb + i]);
        if model.is_fixed[nb + i] || u - l <= 1e-7 {
            let m = 0.5 * (l + u); vlo[i] = m; vhi[i] = m;
        } else {
            let m = (0.05 * (u - l)).min(0.1);
            vlo[i] = l + m; vhi[i] = u - m;
        }
    }
    let (alpha_v, ref_bus) = (1e4_f64, model.net.ref_bus_idx);
    let va_sweep = |x_s: &mut [f64], i: usize| {
        if i == ref_bus || !has_shift { return; }
        let (mut num, mut den) = (0.0f64, 1e-12_f64);
        for a in &adj[ptr[i]..ptr[i + 1]] { num += a.wa * (x_s[a.nbr] + a.shift); den += a.wa; }
        x_s[i] = num / den;
    };
    let vm_sweep = |x_s: &mut [f64], i: usize| {
        if model.is_fixed[nb + i] { return; }
        let (mut num, mut den) = (alpha_v * v0[i], alpha_v);
        for a in &adj[ptr[i]..ptr[i + 1]] { num += a.wv * (a.tap_s * x_s[nb + a.nbr]); den += a.wv; }
        x_s[nb + i] = (num / den).clamp(vlo[i], vhi[i]);
    };
    let mut x_cand = x.to_vec();
    for _ in 0..25 {
        for i in 0..nb { vm_sweep(&mut x_cand, i); va_sweep(&mut x_cand, i); }
        for i in (0..nb).rev() { vm_sweep(&mut x_cand, i); va_sweep(&mut x_cand, i); }
    }
    if has_shift {
        x_cand[ref_bus] = 0.0;
        let mut scale = 1.0f64;
        for &e in &model.active_branches {
            let br = &model.net.branches[e];
            let dt = x_cand[br.from_idx] - x_cand[br.to_idx];
            if br.angmax_rad > 1e-6 && dt > 0.9 * br.angmax_rad { scale = scale.min(0.9 * br.angmax_rad / dt); }
            if br.angmin_rad < -1e-6 && dt < 0.9 * br.angmin_rad { scale = scale.min(0.9 * br.angmin_rad / dt); }
        }
        if scale < 1.0 { for v in &mut x_cand[..nb] { *v *= scale; } }
        x_cand[ref_bus] = 0.0;
    }
    crate::nlp_values::evaluate_values_only(model, &x_cand, &mut ebuf);
    let rel_ce = ebuf.c_e.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let rel_ci = ebuf.c_i.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (raw_ci > 5.0 && rel_ci < 0.5 * raw_ci) || (raw_ce > 100.0 && rel_ce < 0.5 * raw_ce) {
        x.copy_from_slice(&x_cand);
    }
}

/// Barrier re-centering escape (`B4`): lifts `mu` and re-clamps dual multipliers without touching `st.x`.
pub fn barrier_recenter_escape(model: &AcOpfModel<'_>, st: &mut PrimalDualState, mu: f64, dual: f64) -> f64 {
    let mu_new = (mu * 100.0).max((dual * 0.1).min(1e-2)).clamp(1e-5, 1e-2);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if model.has_lb[i] {
            let d = (st.x[i] - model.lb[i]).max(1e-12);
            let hi = (1e4 * mu_new / d).min(1e10);
            st.z_l[i] = st.z_l[i].clamp((mu_new / (1e4 * d)).min(hi), hi);
        }
        if model.has_ub[i] {
            let d = (model.ub[i] - st.x[i]).max(1e-12);
            let hi = (1e4 * mu_new / d).min(1e10);
            st.z_u[i] = st.z_u[i].clamp((mu_new / (1e4 * d)).min(hi), hi);
        }
    }
    for k in 0..model.mi {
        let d = st.s_i[k].max(1e-12);
        let hi = (1e4 * mu_new / d).min(1e10);
        st.lam_i[k] = st.lam_i[k].clamp((mu_new / (1e4 * d)).min(hi), hi);
    }
    mu_new
}
