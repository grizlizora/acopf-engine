use crate::p1_edge_cone::{min_cs_sector_coeff, EdgeConeBound};

/// Provably sound exact global minimum of `q(vi, vj) = a_i vi^2 + a_j vj^2 + c_cs vi vj` over
/// `[vi_lo, vi_hi] x [vj_lo, vj_hi]` intersected with `vi * vj <= prod_cap` and `|vi/tap - vj| <= dv_max` (`#19`).
/// Evaluates all 4 clipped box edges, 2 diagonal segments, and the hyperbola arc with exact stationary points.
#[allow(clippy::too_many_arguments)]
pub fn min_quad_box_constrained(
    a_i: f64, a_j: f64, c_cs: f64, r_abs: f64,
    vi_lo: f64, vi_hi: f64, vj_lo: f64, vj_hi: f64,
    tier_c_w_prod_ub: f64, dv_max: f64, tap: f64,
) -> (f64, f64, f64, f64) {
    let t = tap.abs().max(1e-12);
    let prod_cap = if tier_c_w_prod_ub.is_finite() && tier_c_w_prod_ub > 0.0 {
        tier_c_w_prod_ub.sqrt().min(vi_hi * vj_hi)
    } else { vi_hi * vj_hi };
    let has_hyp = prod_cap < vi_hi * vj_hi * (1.0 - 1e-12) && vi_lo * vj_lo <= prod_cap * (1.0 + 1e-12);
    let has_dv = dv_max.is_finite() && dv_max >= 0.0 && (vi_lo / t <= vj_hi + dv_max) && (vi_hi / t >= vj_lo - dv_max);
    let tol = 1e-11;
    let in_dom = |vi: f64, vj: f64| -> bool {
        vi >= vi_lo - tol && vi <= vi_hi + tol && vj >= vj_lo - tol && vj <= vj_hi + tol
            && (!has_hyp || vi * vj <= prod_cap * (1.0 + tol))
            && (!has_dv || (vi / t - vj).abs() <= dv_max * (1.0 + tol) + tol)
    };
    let mut best = (f64::INFINITY, vi_lo, vj_lo);
    let mut consider = |vi: f64, vj: f64| {
        let (vi, vj) = (vi.clamp(vi_lo, vi_hi), vj.clamp(vj_lo, vj_hi));
        if in_dom(vi, vj) {
            let v = a_i * vi * vi + a_j * vj * vj + c_cs * vi * vj;
            if v < best.0 { best = (v, vi, vj); }
        }
    };
    for &vj in &[vj_lo, vj_hi] {
        let (mut lo, mut hi) = (vi_lo, vi_hi);
        if has_hyp { hi = hi.min(prod_cap / vj.max(1e-12)); }
        if has_dv { lo = lo.max(t * (vj - dv_max)); hi = hi.min(t * (vj + dv_max)); }
        if lo <= hi + tol {
            let (clo, chi) = (lo.min(hi), lo.max(hi));
            consider(clo, vj); consider(chi, vj);
            if a_i > 1e-15 { consider((-0.5 * c_cs * vj / a_i).clamp(clo, chi), vj); }
        }
    }
    for &vi in &[vi_lo, vi_hi] {
        let (mut lo, mut hi) = (vj_lo, vj_hi);
        if has_hyp { hi = hi.min(prod_cap / vi.max(1e-12)); }
        if has_dv { lo = lo.max(vi / t - dv_max); hi = hi.min(vi / t + dv_max); }
        if lo <= hi + tol {
            let (clo, chi) = (lo.min(hi), lo.max(hi));
            consider(vi, clo); consider(vi, chi);
            if a_j > 1e-15 { consider(vi, (-0.5 * c_cs * vi / a_j).clamp(clo, chi)); }
        }
    }
    if has_dv {
        for s in [-dv_max, dv_max] {
            let lo = vi_lo.max(t * (vj_lo - s));
            let mut hi = vi_hi.min(t * (vj_hi - s));
            if has_hyp {
                let disc = (s * s + 4.0 * prod_cap / t).max(0.0).sqrt();
                hi = hi.min(0.5 * t * (-s + disc));
            }
            if lo <= hi + tol {
                let (clo, chi) = (lo.min(hi), lo.max(hi));
                consider(clo, clo / t + s); consider(chi, chi / t + s);
                let (qa, qb) = (a_i + a_j / (t * t) + c_cs / t, (2.0 * a_j / t + c_cs) * s);
                if qa > 1e-15 { let vi_s = (-0.5 * qb / qa).clamp(clo, chi); consider(vi_s, vi_s / t + s); }
            }
        }
    }
    if has_hyp {
        let (h_lo, h_hi) = (vi_lo.max(prod_cap / vj_hi.max(1e-12)), vi_hi.min(prod_cap / vj_lo.max(1e-12)));
        if h_lo <= h_hi + tol {
            let (clo, chi) = (h_lo.min(h_hi), h_lo.max(h_hi));
            consider(clo, prod_cap / clo.max(1e-12)); consider(chi, prod_cap / chi.max(1e-12));
            if a_i > 1e-15 && a_j > 1e-15 {
                let vi_s = ((a_j / a_i).powf(0.25) * prod_cap.sqrt()).clamp(clo, chi);
                consider(vi_s, prod_cap / vi_s.max(1e-12));
            }
        }
    }
    if !best.0.is_finite() {
        for &vi in &[vi_lo, vi_hi] { for &vj in &[vj_lo, vj_hi] { let v = a_i * vi * vi + a_j * vj * vj + c_cs * vi * vj; if v < best.0 { best = (v, vi, vj); } } }
    }
    let abs_b = a_i.abs() * vi_hi * vi_hi + a_j.abs() * vj_hi * vj_hi + r_abs * vi_hi * vj_hi;
    (best.0, abs_b, best.1, best.2)
}

#[allow(clippy::too_many_arguments)]
pub fn min_quad_box(a_i: f64, a_j: f64, c_cs: f64, r_abs: f64, vi_lo: f64, vi_hi: f64, vj_lo: f64, vj_hi: f64, tier_c_w_prod_ub: f64) -> (f64, f64, f64, f64) {
    min_quad_box_constrained(a_i, a_j, c_cs, r_abs, vi_lo, vi_hi, vj_lo, vj_hi, tier_c_w_prod_ub, f64::INFINITY, 1.0)
}

#[allow(clippy::too_many_arguments)]
pub fn min_edge_cone_box(
    a_i: f64, a_j: f64, a_c: f64, a_s: f64, vi_lo: f64, vi_hi: f64, vj_lo: f64, vj_hi: f64,
    d_min: f64, d_max: f64, use_sector_cut: bool, tier_c_w_prod_ub: f64,
) -> EdgeConeBound {
    let r = a_c.hypot(a_s);
    let (c_cs, best_delta) = if use_sector_cut { min_cs_sector_coeff(a_c, a_s, d_min, d_max) } else { (-r, (-a_s).atan2(-a_c)) };
    let (lb, abs_b, bvi, bvj) = min_quad_box(a_i, a_j, c_cs, r, vi_lo, vi_hi, vj_lo, vj_hi, tier_c_w_prod_ub);
    EdgeConeBound { lower_bound: lb, abs_bound: abs_b, best_vi: bvi, best_vj: bvj, best_delta }
}
