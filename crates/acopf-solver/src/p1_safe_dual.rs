use crate::h1_neg_lmp::DualMoat;
use crate::p1_edge_cone::{edge_lagrangian_coeffs, eval_edge_h1_tight, min_cs_sector_coeff, min_quad_box_constrained};
use acopf_core::GridNetwork;

const SCALE_Q40: f64 = 1_099_511_627_776.0;
const INV_SCALE_Q40: f64 = 1.0 / SCALE_Q40;
const UNIT_ROUNDOFF: f64 = 1.110_223_024_625_156_5e-16;

#[derive(Debug, Clone, Copy)]
pub struct SafeDualEval {
    pub c_dual_safe: f64, pub raw_dual: f64, pub higham_margin: f64, pub farkas_ray_detected: bool,
}

pub struct SafeDualOpts<'a> {
    pub v_ref: Option<&'a [f64]>,
    pub th_dual: Option<&'a [(f64, f64, f64, f64)]>,
    pub nu_h1: Option<(&'a [f64], &'a [f64], f64)>,
    pub mu_w: Option<&'a [(f64, f64)]>,
    pub use_h1_sector: bool,
    pub check_farkas: bool,
}

#[inline]
pub fn round_down_safe(x: f64) -> f64 { if !x.is_finite() { f64::NEG_INFINITY } else { x.next_down().next_down() } }

#[inline]
pub fn higham_gamma(n: usize) -> f64 { let nu = (n.max(1) as f64) * UNIT_ROUNDOFF; if nu >= 0.5 { 0.5 } else { nu / (1.0 - nu) } }

pub fn evaluate_safe_dual_bound(net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], moat: &DualMoat) -> SafeDualEval {
    let opts = SafeDualOpts { v_ref: None, th_dual: None, nu_h1: None, mu_w: None, use_h1_sector: true, check_farkas: true };
    evaluate_safe_dual_bound_opts(net, lam_p, lam_q, moat, &opts)
}

/// Neumaier-Shcherbina safe dual bound with 8-leaf coupled `eval_edge_h1_coupled` and uniform `mu_w` (`#21`).
pub fn evaluate_safe_dual_bound_opts(
    net: &GridNetwork, lam_p: &[f64], lam_q: &[f64], moat: &DualMoat, opts: &SafeDualOpts<'_>,
) -> SafeDualEval {
    let (nb, ng, ne) = (net.buses.len(), net.generators.len(), net.branches.len());
    let (mut acc_q40, mut raw_abs_sum, mut n_terms, mut overflow) = (0i128, 0.0f64, 0usize, false);
    let mut push_lb = |val: f64, pre_abs: f64| {
        if !val.is_finite() || !pre_abs.is_finite() { overflow = true; return; }
        let safe = round_down_safe(val);
        let scaled = (safe * SCALE_Q40).floor();
        if !scaled.is_finite() || scaled.abs() > 1e35 { overflow = true; return; }
        if let Some(s) = acc_q40.checked_add(scaled as i128) { acc_q40 = s; } else { overflow = true; return; }
        raw_abs_sum += pre_abs.max(safe.abs());
        n_terms += 1;
    };

    for g in &net.generators {
        if !g.status { continue; }
        let (lp, lq) = (lam_p[g.bus_idx], lam_q[g.bus_idx]);
        let lin_p = g.c1_pu - lp;
        let p_opt = if g.c2_pu > 1e-15 { (-lin_p / (2.0 * g.c2_pu)).clamp(g.pmin, g.pmax) } else if lin_p >= 0.0 { g.pmin } else { g.pmax };
        let gp = (g.c2_pu * p_opt * p_opt + lin_p * p_opt + g.c0)
            .min(g.c2_pu * g.pmin * g.pmin + lin_p * g.pmin + g.c0)
            .min(g.c2_pu * g.pmax * g.pmax + lin_p * g.pmax + g.c0);
        let gq = (-lq * g.qmin).min(-lq * g.qmax);
        let (pm, qm) = (g.pmin.abs().max(g.pmax.abs()), g.qmin.abs().max(g.qmax.abs()));
        push_lb(gp + gq, g.c2_pu.abs() * pm * pm + (g.c1_pu.abs() + lp.abs()) * pm + g.c0.abs() + lq.abs() * qm);
    }

    let mut node_w: Vec<f64> = (0..nb).map(|i| lam_p[i] * net.buses[i].gs - lam_q[i] * net.buses[i].bs).collect();
    let mut node_w_abs: Vec<f64> = (0..nb).map(|i| (lam_p[i] * net.buses[i].gs).abs() + (lam_q[i] * net.buses[i].bs).abs()).collect();

    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let (gpf, gqf, gpt, gqt) = if u != v && br.rate_a > 0.0 && moat.tier_b_smax_sq[e].is_finite() {
            opts.th_dual.and_then(|t| t.get(e).copied()).unwrap_or((0.0, 0.0, 0.0, 0.0))
        } else { (0.0, 0.0, 0.0, 0.0) };
        let c = edge_lagrangian_coeffs(br, lam_p[u] - gpf, lam_q[u] - gqf, lam_p[v] - gpt, lam_q[v] - gqt);
        if u == v {
            let (sd, cd) = (-br.shift_rad).sin_cos();
            node_w[u] += c.a_i + c.a_j + c.a_c * cd + c.a_s * sd;
            node_w_abs[u] += c.a_i.abs() + c.a_j.abs() + c.r_cs;
            continue;
        }
        let (d_lo, d_hi) = (moat.d_min[e] - br.shift_rad, moat.d_max[e] - br.shift_rad);
        let use_sec = opts.use_h1_sector && (moat.is_neg_lmp[e] || (d_hi - d_lo < std::f64::consts::PI) || moat.tier_a_cos_min[e] > -1.0 + 1e-9);
        let (mut ai, mut aj) = (c.a_i, c.a_j);
        let dv_cap = if opts.use_h1_sector { moat.tier_b_dv_max[e] } else { f64::INFINITY };
        let prod_cap = if opts.use_h1_sector { moat.tier_c_w_prod_ub[e] } else { f64::INFINITY };

        // Apply `mu_w` uniformly BEFORE both `nu_h1` and `nu == 0` paths (`#21`)
        if let Some(mw) = opts.mu_w {
            let (du, dv) = mw[e];
            ai += du; aj += dv; node_w[u] -= du; node_w[v] -= dv; node_w_abs[u] += du.abs(); node_w_abs[v] += dv.abs();
        }

        let (mut edge_lb, mut edge_abs) = if let Some((nu_v, c0_v, _)) = opts.nu_h1 {
            let (nu, c0) = (nu_v[e], c0_v[e]);
            if opts.mu_w.is_none() {
                if let Some(vr) = opts.v_ref {
                    let (vu, vv) = (vr[u].clamp(moat.v_lo[u], moat.v_hi[u]), vr[v].clamp(moat.v_lo[v], moat.v_hi[v]));
                    let (dai, daj) = (-0.5 * c0 * vv / vu.max(1e-6) - ai, -0.5 * c0 * vu / vv.max(1e-6) - aj);
                    ai += dai; aj += daj; node_w[u] -= dai; node_w[v] -= daj; node_w_abs[u] += dai.abs(); node_w_abs[v] += daj.abs();
                }
            }
            let (lb_h, abs_h) = eval_edge_h1_tight(ai, aj, c.a_c, c.a_s, c.r_cs, c0, nu, moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v], d_lo, d_hi, prod_cap, dv_cap, br.tap);
            (lb_h + nu * br.shift_rad, abs_h + nu.abs() * br.shift_rad.abs())
        } else {
            let ccs = if use_sec { min_cs_sector_coeff(c.a_c, c.a_s, d_lo, d_hi).0 } else { -c.r_cs };
            if opts.mu_w.is_none() {
                if let Some(vr) = opts.v_ref {
                    let (vu, vv) = (vr[u].clamp(moat.v_lo[u], moat.v_hi[u]), vr[v].clamp(moat.v_lo[v], moat.v_hi[v]));
                    let (dai, daj) = (-0.5 * ccs * vv / vu.max(1e-6) - ai, -0.5 * ccs * vu / vv.max(1e-6) - aj);
                    ai += dai; aj += daj; node_w[u] -= dai; node_w[v] -= daj; node_w_abs[u] += dai.abs(); node_w_abs[v] += daj.abs();
                }
            }
            let (lb, ab, _, _) = min_quad_box_constrained(ai, aj, ccs, c.r_cs, moat.v_lo[u], moat.v_hi[u], moat.v_lo[v], moat.v_hi[v], prod_cap, dv_cap, br.tap);
            (lb, ab)
        };
        if br.rate_a > 0.0 && moat.tier_b_smax_sq[e].is_finite() {
            let th_pen = br.rate_a * (gpf.hypot(gqf) + gpt.hypot(gqt));
            edge_lb -= th_pen; edge_abs += th_pen;
        }
        push_lb(edge_lb, edge_abs);
    }

    for (i, b) in net.buses.iter().enumerate() {
        let (w_lo, w_hi) = (moat.v_lo[i] * moat.v_lo[i], moat.v_hi[i] * moat.v_hi[i]);
        let val = lam_p[i] * b.pd + lam_q[i] * b.qd + (node_w[i] * w_lo).min(node_w[i] * w_hi);
        push_lb(val, (lam_p[i] * b.pd).abs() + (lam_q[i] * b.qd).abs() + node_w_abs[i] * w_hi);
    }
    if let Some((_, _, div_margin)) = opts.nu_h1 { if div_margin > 0.0 || !div_margin.is_finite() { push_lb(-div_margin, div_margin); } }
    if overflow { return SafeDualEval { c_dual_safe: f64::NEG_INFINITY, raw_dual: f64::NEG_INFINITY, higham_margin: f64::INFINITY, farkas_ray_detected: false }; }
    let raw_dual = (acc_q40 as f64) * INV_SCALE_Q40;
    let margin = (higham_gamma(n_terms.max(nb + ng + ne)) * raw_abs_sum + 1e-11 * raw_abs_sum.max(1.0)).next_up();
    let farkas = if opts.check_farkas { crate::p1_dual_duals::detect_farkas_ray(net, lam_p, lam_q, moat) } else { false };
    SafeDualEval { c_dual_safe: round_down_safe(raw_dual - margin), raw_dual, higham_margin: margin, farkas_ray_detected: farkas }
}
