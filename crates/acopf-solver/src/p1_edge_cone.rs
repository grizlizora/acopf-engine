pub use crate::p1_quad_box::{min_edge_cone_box, min_quad_box, min_quad_box_constrained};
use acopf_core::Branch;
use std::f64::consts::{PI, TAU};

#[derive(Debug, Clone, Copy)]
pub struct EdgeConeCoeffs { pub a_i: f64, pub a_j: f64, pub a_c: f64, pub a_s: f64, pub r_cs: f64 }

#[derive(Debug, Clone, Copy)]
pub struct EdgeConeBound { pub lower_bound: f64, pub abs_bound: f64, pub best_vi: f64, pub best_vj: f64, pub best_delta: f64 }

/// Witness for coupled `(v_i, v_j, delta)` edge-H1 lower bound (`#21`).
#[derive(Debug, Clone, Copy)]
pub struct EdgeH1Witness { pub lb: f64, pub abs_bound: f64, pub vi: f64, pub vj: f64, pub delta: f64 }

#[inline]
pub fn edge_lagrangian_coeffs(br: &Branch, lam_pi: f64, lam_qi: f64, lam_pj: f64, lam_qj: f64) -> EdgeConeCoeffs {
    let (g, b, b_sh) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
    let inv_t = 1.0 / br.tap.abs().max(1e-12);
    let a_i = (lam_pi * g - lam_qi * b_sh) * inv_t * inv_t;
    let a_j = lam_pj * g - lam_qj * b_sh;
    let a_c = (-(lam_pi + lam_pj) * g + (lam_qi + lam_qj) * b) * inv_t;
    let a_s = ((-lam_pi + lam_pj) * b + (-lam_qi + lam_qj) * g) * inv_t;
    EdgeConeCoeffs { a_i, a_j, a_c, a_s, r_cs: a_c.hypot(a_s) }
}

/// Exact S^1-sound closed-form minimum of `a_c * cos(d) + a_s * sin(d)` over unwrapped `[d_min, d_max]`.
#[inline]
pub fn min_cs_sector_coeff(a_c: f64, a_s: f64, d_min: f64, d_max: f64) -> (f64, f64) {
    let r = a_c.hypot(a_s);
    if r == 0.0 { return (0.0, 0.0); }
    let (d_lo, d_hi) = if d_min <= d_max { (d_min, d_max) } else { (d_max, d_min) };
    let d_star = (-a_s).atan2(-a_c);
    if !d_lo.is_finite() || !d_hi.is_finite() || (d_hi - d_lo) >= TAU - 1e-12 { return (-r, d_star); }
    let d_cand = d_star + ((d_lo - d_star) / TAU).ceil() * TAU;
    if d_cand >= d_lo - 1e-12 && d_cand <= d_hi + 1e-12 { return (-r, d_cand.clamp(d_lo, d_hi)); }
    let (v_lo, v_hi) = (a_c * d_lo.cos() + a_s * d_lo.sin(), a_c * d_hi.cos() + a_s * d_hi.sin());
    if v_lo <= v_hi { (v_lo, d_lo) } else { (v_hi, d_hi) }
}

#[inline]
pub fn min_trig_plus_linear_argmin(p: f64, a_c: f64, a_s: f64, c0: f64, nu: f64, d_lo: f64, d_hi: f64) -> (f64, f64) {
    let (lo, hi) = if d_lo <= d_hi { (d_lo, d_hi) } else { (d_hi, d_lo) };
    let eval = |d: f64| -> f64 { p * (a_c * d.cos() + a_s * d.sin() - c0) + nu * d };
    let (v_lo, v_hi) = (eval(lo), eval(hi));
    let mut best = if v_lo <= v_hi { (v_lo, lo) } else { (v_hi, hi) };
    let (aa, bb) = (p * a_c, p * a_s);
    let r = aa.hypot(bb);
    if r > 1e-15 && nu.abs() <= r {
        let (alpha, beta) = (bb.atan2(aa), (nu / r).clamp(-1.0, 1.0).asin());
        for base in [alpha + beta, alpha + PI - beta] {
            for anchor in [lo, (hi - TAU).max(lo)] {
                let k = ((anchor - base) / TAU).ceil();
                for step in 0..=1 {
                    let d = base + (k + step as f64) * TAU;
                    if d >= lo && d <= hi { let v = eval(d); if v < best.0 { best = (v, d); } }
                }
            }
        }
    }
    best
}

#[inline]
pub fn min_trig_plus_linear(p: f64, a_c: f64, a_s: f64, c0: f64, nu: f64, d_lo: f64, d_hi: f64) -> f64 {
    min_trig_plus_linear_argmin(p, a_c, a_s, c0, nu, d_lo, d_hi).0
}

/// Provably sound 8-leaf complete-partition coupled lower bound for
/// `a_i v_i^2 + a_j v_j^2 + v_i v_j (a_c cos d + a_s sin d) + nu * d` over `[li, hi] x [lj, hj] x [d_lo, d_hi]` (`#21`).
#[allow(clippy::too_many_arguments)]
pub fn eval_edge_h1_coupled(
    a_i: f64, a_j: f64, a_c: f64, a_s: f64, r_cs: f64, nu: f64,
    li: f64, hi: f64, lj: f64, hj: f64, d_lo: f64, d_hi: f64,
    prod_cap: f64, dv_cap: f64, tap: f64,
) -> EdgeH1Witness {
    if nu.abs() <= 1e-15 {
        let (ccs, d_opt) = min_cs_sector_coeff(a_c, a_s, d_lo, d_hi);
        let (lb, abs_bound, vi, vj) = min_quad_box_constrained(a_i, a_j, ccs, r_cs, li, hi, lj, hj, prod_cap, dv_cap, tap);
        return EdgeH1Witness { lb, abs_bound, vi, vj, delta: d_opt };
    }
    let (da, db) = if d_lo <= d_hi { (d_lo, d_hi) } else { (d_hi, d_lo) };
    let (mi, mj, md) = (0.5 * (li + hi), 0.5 * (lj + hj), 0.5 * (da + db));
    let vi_halves = if hi - li > 1e-9 { [(li, mi), (mi, hi)] } else { [(li, hi), (li, hi)] };
    let vj_halves = if hj - lj > 1e-9 { [(lj, mj), (mj, hj)] } else { [(lj, hj), (lj, hj)] };
    let d_halves = if db - da > 1e-9 && (db - da) < TAU { [(da, md), (md, db)] } else { [(da, db), (da, db)] };
    let n_vi = if hi - li > 1e-9 { 2 } else { 1 };
    let n_vj = if hj - lj > 1e-9 { 2 } else { 1 };
    let n_d = if db - da > 1e-9 && (db - da) < TAU { 2 } else { 1 };
    let prod_root = if prod_cap.is_finite() { prod_cap.sqrt().next_up() } else { f64::INFINITY };

    let mut best = EdgeH1Witness { lb: f64::INFINITY, abs_bound: 0.0, vi: li, vj: lj, delta: da };
    for &(uli, uhi) in &vi_halves[..n_vi] {
        for &(vlj, vhj) in &vj_halves[..n_vj] {
            let p_lo = uli * vlj;
            let p_hi = (uhi * vhj).min(prod_root).max(p_lo);
            if p_lo > prod_root { continue; }
            for &(dl, dh) in &d_halves[..n_d] {
                let (c_min, _) = min_cs_sector_coeff(a_c, a_s, dl, dh);
                let dm = 0.5 * (dl + dh);
                let c_mid = a_c * dm.cos() + a_s * dm.sin();
                let mut leaf = EdgeH1Witness { lb: f64::NEG_INFINITY, abs_bound: 0.0, vi: uli, vj: vlj, delta: dl };
                for c0 in [c_min, c_mid] {
                    let (q_lb, q_abs, vi_q, vj_q) = min_quad_box_constrained(a_i, a_j, c0, c0.abs(), uli, uhi, vlj, vhj, prod_cap, dv_cap, tap);
                    if !q_lb.is_finite() { continue; }
                    let (r_lo, d_l) = min_trig_plus_linear_argmin(p_lo, a_c, a_s, c0, nu, dl, dh);
                    let (r_hi, d_h) = min_trig_plus_linear_argmin(p_hi, a_c, a_s, c0, nu, dl, dh);
                    let (r_lb, d_w) = if r_lo <= r_hi { (r_lo, d_l) } else { (r_hi, d_h) };
                    let cand_lb = q_lb + r_lb;
                    let cand_abs = q_abs + p_hi * (r_cs + c0.abs()) + nu.abs() * dl.abs().max(dh.abs());
                    if cand_lb > leaf.lb { leaf = EdgeH1Witness { lb: cand_lb, abs_bound: cand_abs, vi: vi_q, vj: vj_q, delta: d_w }; }
                }
                if leaf.lb.is_finite() && leaf.lb < best.lb { best = leaf; }
                else if leaf.abs_bound > best.abs_bound { best.abs_bound = leaf.abs_bound; }
            }
        }
    }
    if !best.lb.is_finite() {
        let (q_lb, q_abs, vi_q, vj_q) = min_quad_box_constrained(a_i, a_j, -r_cs, r_cs, li, hi, lj, hj, prod_cap, dv_cap, tap);
        best = EdgeH1Witness { lb: q_lb + (nu * da).min(nu * db), abs_bound: q_abs + nu.abs() * da.abs().max(db.abs()), vi: vi_q, vj: vj_q, delta: da };
    }
    best
}

/// Sound max of coupled 8-leaf bound and exact `c0`-centered `q_lb + r_lb` bound (`#26`).
#[allow(clippy::too_many_arguments)]
pub fn eval_edge_h1_tight(a_i: f64, a_j: f64, a_c: f64, a_s: f64, r_cs: f64, c0: f64, nu: f64, li: f64, hi: f64, lj: f64, hj: f64, d_lo: f64, d_hi: f64, prod_cap: f64, dv_cap: f64, tap: f64) -> (f64, f64) {
    let w = eval_edge_h1_coupled(a_i, a_j, a_c, a_s, r_cs, nu, li, hi, lj, hj, d_lo, d_hi, prod_cap, dv_cap, tap);
    let (q_lb, q_abs, _, _) = min_quad_box_constrained(a_i, a_j, c0, c0.abs(), li, hi, lj, hj, prod_cap, dv_cap, tap);
    let p_lo = li * lj;
    let p_hi = (hi * hj).min(if prod_cap.is_finite() { prod_cap.sqrt().next_up() } else { f64::INFINITY }).max(p_lo);
    let r_lb = min_trig_plus_linear(p_lo, a_c, a_s, c0, nu, d_lo, d_hi).min(min_trig_plus_linear(p_hi, a_c, a_s, c0, nu, d_lo, d_hi));
    let (qr_lb, qr_abs) = (q_lb + r_lb, q_abs + p_hi * (r_cs + c0.abs()) + nu.abs() * d_lo.abs().max(d_hi.abs()));
    if qr_lb.is_finite() && qr_lb > w.lb { (qr_lb, qr_abs) } else { (w.lb, w.abs_bound) }
}
