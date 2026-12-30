//! Exact homogeneous angle, current-secant & Coffrin LNC-1/LNC-2 Hermitian cuts for Rump Shor PSD (`B6`/`WP-C`, `0` unsafe).
use crate::h1_neg_lmp::DualMoat;
use acopf_core::{AcOpfSolution, Branch, GridNetwork};
use std::f64::consts::PI;

pub fn extract_angle_hermitian_duals(net: &GridNetwork, sol: &AcOpfSolution) -> Vec<(f64, f64)> {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let mut out = vec![(0.0f64, 0.0f64); ne];
    let Some(k) = sol.kkt.as_ref() else { return out; };
    if sol.vm.len() != nb || k.lambda_ang_hi.len() != ne || k.lambda_ang_lo.len() != ne { return out; }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        if !br.angmax_rad.is_finite() || !br.angmin_rad.is_finite() || (br.angmax_rad - br.angmin_rad) >= PI - 1e-6 { continue; }
        let denom = (sol.vm[br.from_idx] * sol.vm[br.to_idx]).max(1e-6);
        let (eh, el) = (k.lambda_ang_hi[e].max(0.0) / denom, k.lambda_ang_lo[e].max(0.0) / denom);
        if eh.is_finite() && el.is_finite() { out[e] = (eh, el); }
    }
    out
}

#[inline] fn pos_fin(x: f64) -> f64 { if x.is_finite() { x.max(0.0) } else { 0.0 } }

#[inline]
pub fn apply_angle_cut(e: usize, br: &Branch, eta_hi: f64, eta_lo: f64, moat: &DualMoat, ac_p: &mut f64, as_p: &mut f64) -> f64 {
    let (eta_hi, eta_lo) = (pos_fin(eta_hi), pos_fin(eta_lo));
    let (d_lo, d_hi) = (moat.d_min.get(e).copied().unwrap_or(br.angmin_rad), moat.d_max.get(e).copied().unwrap_or(br.angmax_rad));
    if (eta_hi <= 0.0 && eta_lo <= 0.0) || !d_lo.is_finite() || !d_hi.is_finite() || (d_hi - d_lo) >= PI - 1e-6 { return 0.0; }
    let ((sh, ch), (sl, cl)) = (d_hi.sin_cos(), d_lo.sin_cos());
    let (dac, das) = (-eta_hi * sh + eta_lo * sl, eta_hi * ch - eta_lo * cl);
    *ac_p += dac; *as_p += das;
    0.5 * (dac.abs() + das.abs())
}

#[allow(clippy::too_many_arguments)]
pub fn add_current_secant_cut(
    br: &Branch, mu_f: f64, mu_t: f64, moat: &DualMoat,
    node_w: &mut [f64], mat_err: &mut [f64], ac_p: &mut f64, as_p: &mut f64,
) -> f64 {
    let (mu_f, mu_t) = (pos_fin(mu_f), pos_fin(mu_t));
    if (mu_f <= 0.0 && mu_t <= 0.0) || !br.status || br.from_idx == br.to_idx || br.rate_a <= 0.0 || !br.rate_a.is_finite() { return 0.0; }
    let (u, v, nb) = (br.from_idx, br.to_idx, node_w.len());
    let (g, b, b_sh, inv_t) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b, 1.0 / br.tap.abs().max(1e-12));
    let ((sp, cp), r2, mut pen) = (br.shift_rad.sin_cos(), br.rate_a * br.rate_a, 0.0f64);
    if mu_f > 0.0 && moat.v_lo[u] > 1e-6 && moat.v_hi[u] >= moat.v_lo[u] {
        let (wl, wh) = (moat.v_lo[u] * moat.v_lo[u], moat.v_hi[u] * moat.v_hi[u]);
        let (beta_u, alpha_u) = (1.0 / (wl * wh), (wl + wh) / (wl * wh));
        let (gf, bf, gft, bft) = (g * inv_t * inv_t, b_sh * inv_t * inv_t, -inv_t * (g * cp - b * sp), -inv_t * (g * sp + b * cp));
        let (du, dv) = (mu_f * (gf * gf + bf * bf + r2 * beta_u), mu_f * (gft * gft + bft * bft));
        let (dac, das) = (2.0 * mu_f * (gf * gft + bf * bft), 2.0 * mu_f * (gf * bft - bf * gft));
        node_w[u] += du; node_w[v] += dv; *ac_p += dac; *as_p += das;
        let off = 0.5 * (dac.abs() + das.abs());
        mat_err[u] += du.abs() + off; mat_err[nb + u] += du.abs() + off; mat_err[v] += dv.abs() + off; mat_err[nb + v] += dv.abs() + off;
        pen += mu_f * r2 * alpha_u;
    }
    if mu_t > 0.0 && moat.v_lo[v] > 1e-6 && moat.v_hi[v] >= moat.v_lo[v] {
        let (wl, wh) = (moat.v_lo[v] * moat.v_lo[v], moat.v_hi[v] * moat.v_hi[v]);
        let (beta_v, alpha_v) = (1.0 / (wl * wh), (wl + wh) / (wl * wh));
        let (gt, bt, gtf, btf) = (g, b_sh, -inv_t * (g * cp + b * sp), -inv_t * (-g * sp + b * cp));
        let (du, dv) = (mu_t * (gtf * gtf + btf * btf), mu_t * (gt * gt + bt * bt + r2 * beta_v));
        let (dac, das) = (2.0 * mu_t * (gtf * gt + btf * bt), 2.0 * mu_t * (gtf * bt - btf * gt));
        node_w[u] += du; node_w[v] += dv; *ac_p += dac; *as_p += das;
        let off = 0.5 * (dac.abs() + das.abs());
        mat_err[u] += du.abs() + off; mat_err[nb + u] += du.abs() + off; mat_err[v] += dv.abs() + off; mat_err[nb + v] += dv.abs() + off;
        pen += mu_t * r2 * alpha_v;
    }
    pen
}

/// Dimensionless Coffrin LNC-1 & LNC-2 parameters `(cos_b, sin_b, k1_u, k1_v, c1_pen, k2_u, k2_v, c2_pen)`.
/// Valid iff `delta_U - delta_L < PI - 1e-6` and `cos(delta_h).next_down() > 0`.
#[inline]
pub fn lnc_params(e: usize, br: &Branch, moat: &DualMoat) -> Option<(f64, f64, f64, f64, f64, f64, f64, f64)> {
    let (d_lo, d_hi) = (moat.d_min.get(e).copied().unwrap_or(br.angmin_rad), moat.d_max.get(e).copied().unwrap_or(br.angmax_rad));
    if !br.status || br.from_idx == br.to_idx || !d_lo.is_finite() || !d_hi.is_finite() { return None; }
    let span = d_hi - d_lo;
    if span <= 0.0 || span >= PI - 1e-6 { return None; }
    let (u, v) = (br.from_idx, br.to_idx);
    let (lu, uu, lv, uv) = (moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v]);
    if lu <= 1e-6 || lv <= 1e-6 || uu < lu || uv < lv { return None; }
    let (d_bar, d_h) = (0.5 * (d_lo + d_hi), 0.5 * span);
    let c_h = d_h.cos().next_down();
    if c_h <= 1e-9 { return None; }
    let (sin_b, cos_b) = d_bar.sin_cos();
    let (sig_u, sig_v) = (lu + uu, lv + uv);
    let diff = uu * uv - lu * lv;
    let s = sig_u * sig_v;
    let (k1_u, k1_v, c1_pen) = (uv * c_h / sig_u, uu * c_h / sig_v, (uu * uv * c_h * diff / s).next_up());
    let (k2_u, k2_v, c2_pen) = (lv * c_h / sig_u, lu * c_h / sig_v, -(lu * lv * c_h * diff / s).next_down());
    Some((cos_b, sin_b, k1_u, k1_v, c1_pen, k2_u, k2_v, c2_pen))
}

/// Applies Coffrin LNC-1 & LNC-2 cuts (`mu1, mu2 >= 0`), returning `(pen_sum_delta, pen_abs_delta)`.
/// Note `pen_sum_delta` can be negative (LNC-2 adds a positive constant to the lower bound!).
#[allow(clippy::too_many_arguments)]
pub fn add_lnc_cuts(
    e: usize, br: &Branch, mu1: f64, mu2: f64, moat: &DualMoat,
    node_w: &mut [f64], mat_err: &mut [f64], ac_p: &mut f64, as_p: &mut f64,
) -> (f64, f64) {
    let (m1, m2) = (pos_fin(mu1), pos_fin(mu2));
    if m1 <= 0.0 && m2 <= 0.0 { return (0.0, 0.0); }
    let Some((cos_b, sin_b, k1_u, k1_v, c1_pen, k2_u, k2_v, c2_pen)) = lnc_params(e, br, moat) else { return (0.0, 0.0); };
    let (u, v, nb) = (br.from_idx, br.to_idx, node_w.len());
    let (du, dv) = (m1 * k1_u + m2 * k2_u, m1 * k1_v + m2 * k2_v);
    let (dac, das) = (-(m1 + m2) * cos_b, -(m1 + m2) * sin_b);
    node_w[u] += du; node_w[v] += dv; *ac_p += dac; *as_p += das;
    let off = 0.5 * (dac.abs() + das.abs());
    mat_err[u] += du.abs() + off; mat_err[nb + u] += du.abs() + off;
    mat_err[v] += dv.abs() + off; mat_err[nb + v] += dv.abs() + off;
    let (p1, p2) = (m1 * c1_pen, m2 * c2_pen);
    (p1 + p2, p1.abs() + p2.abs())
}
