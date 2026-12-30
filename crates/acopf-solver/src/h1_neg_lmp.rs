use crate::p1_edge_cone::min_cs_sector_coeff;
use acopf_core::GridNetwork;
use std::f64::consts::TAU;

/// Zero-allocation DualMoat workspace for H1 Negative-LMP 3-tier upper envelopes (A/B/C) + sound FBBT.
#[derive(Debug, Clone)]
pub struct DualMoat {
    pub is_neg_lmp: Vec<bool>,
    pub neg_lmp_count: usize,
    pub v_lo: Vec<f64>,
    pub v_hi: Vec<f64>,
    pub d_min: Vec<f64>,
    pub d_max: Vec<f64>,
    pub tier_a_cos_min: Vec<f64>,
    pub tier_b_smax_sq: Vec<f64>,
    pub tier_b_dv_max: Vec<f64>,
    pub tier_c_w_prod_ub: Vec<f64>,
}

impl DualMoat {
    /// Sound 2-pass FBBT + exact Tier-A (`cos_min`), Tier-B (`|V_u/t - V_v| <= dv_max`), Tier-C (`w_u*w_v <= ub`) (`#19`).
    pub fn build(net: &GridNetwork, lam_p: &[f64]) -> Self {
        let ne = net.branches.len();
        let mut v_lo: Vec<f64> = net.buses.iter().map(|b| b.vmin.max(1e-6)).collect();
        let mut v_hi: Vec<f64> = net.buses.iter().map(|b| b.vmax.max(b.vmin)).collect();
        let (mut is_neg_lmp, mut neg_lmp_count) = (vec![false; ne], 0usize);
        let (mut d_min, mut d_max) = (vec![-std::f64::consts::FRAC_PI_2; ne], vec![std::f64::consts::FRAC_PI_2; ne]);
        let (mut tier_a_cos_min, mut tier_b_smax_sq) = (vec![-1.0f64; ne], vec![f64::INFINITY; ne]);
        let (mut tier_b_dv_max, mut tier_c_w_prod_ub) = (vec![f64::INFINITY; ne], vec![f64::INFINITY; ne]);

        for (e, br) in net.branches.iter().enumerate() {
            if !br.status { continue; }
            let neg = lam_p[br.from_idx] < 0.0 || lam_p[br.to_idx] < 0.0;
            is_neg_lmp[e] = neg;
            if neg { neg_lmp_count += 1; }
            d_min[e] = br.angmin_rad;
            d_max[e] = br.angmax_rad.max(br.angmin_rad);
            if br.rate_a > 0.0 { tier_b_smax_sq[e] = br.rate_a * br.rate_a; }
        }

        // 2-pass sound FBBT + Tier-A/B/C thermal-cone tightening
        for _ in 0..2 {
            for (e, br) in net.branches.iter().enumerate() {
                if !br.status || br.from_idx == br.to_idx { continue; }
                let (u, v) = (br.from_idx, br.to_idx);
                let (a0, a1) = (d_min[e] - br.shift_rad, d_max[e] - br.shift_rad);
                let cos_min_ang = min_cs_sector_coeff(1.0, 0.0, a0, a1).0;
                tier_a_cos_min[e] = tier_a_cos_min[e].max(cos_min_ang);
                if br.rate_a <= 0.0 { continue; }
                let z = br.impedance_norm();
                if z <= 1e-12 || !z.is_finite() { continue; }
                let tap = br.tap.abs().max(1e-12);
                let (x_lo, x_hi) = ((v_lo[u] / tap).max(1e-6), (v_hi[u] / tap).max(1e-6));
                let (y_lo, y_hi) = (v_lo[v].max(1e-6), v_hi[v].max(1e-6));
                let s_u = br.rate_a + 0.5 * br.b.abs() * x_hi * x_hi;
                let s_v = br.rate_a + 0.5 * br.b.abs() * y_hi * y_hi;
                let i_max = (s_u / x_lo).min(s_v / y_lo);
                let d_max_sq = (z * i_max) * (z * i_max) * (1.0 + 1e-12);
                if !d_max_sq.is_finite() { continue; }

                // Tier-A: exact min of (x^2 + y^2 - d_max_sq) / (2 x y) over [x_lo,x_hi] x [y_lo,y_hi]
                let f_cos = |x: f64, y: f64| -> f64 { (x * x + y * y - d_max_sq) / (2.0 * x * y) };
                let mut f_min = f_cos(x_lo, y_lo).min(f_cos(x_lo, y_hi)).min(f_cos(x_hi, y_lo)).min(f_cos(x_hi, y_hi));
                for &y in &[y_lo, y_hi] {
                    if y * y > d_max_sq { f_min = f_min.min(f_cos((y * y - d_max_sq).sqrt().clamp(x_lo, x_hi), y)); }
                }
                for &x in &[x_lo, x_hi] {
                    if x * x > d_max_sq { f_min = f_min.min(f_cos(x, (x * x - d_max_sq).sqrt().clamp(y_lo, y_hi))); }
                }
                let cos_min_th = f_min.clamp(-1.0, 1.0);
                tier_a_cos_min[e] = tier_a_cos_min[e].max(cos_min_th);
                if cos_min_th > cos_min_ang && tier_a_cos_min[e] > -1.0 + 1e-12 {
                    let alpha = (tier_a_cos_min[e] - 1e-12).clamp(-1.0, 1.0).acos() + 1e-9;
                    let (k_lo, k_hi) = (((a0 - alpha) / TAU).ceil(), ((a1 + alpha) / TAU).floor());
                    if k_lo == k_hi {
                        let (n_lo, n_hi) = (d_min[e].max(k_lo * TAU - alpha + br.shift_rad), d_max[e].min(k_lo * TAU + alpha + br.shift_rad));
                        if n_lo <= n_hi { d_min[e] = n_lo; d_max[e] = n_hi; }
                    }
                }

                // Tier-B: |V_u/t - V_v| <= dv_max using cancellation-free `1 - cos_max = 2 sin^2(d_best/2)`
                let (m_neg_cos, d_best) = min_cs_sector_coeff(-1.0, 0.0, d_min[e] - br.shift_rad, d_max[e] - br.shift_rad);
                let _cos_max = (-m_neg_cos).clamp(-1.0, 1.0);
                let s_half = (0.5 * d_best).sin();
                let one_m_cos = (2.0 * s_half * s_half).next_down().max(0.0);
                let dv_max = (d_max_sq - 2.0 * x_lo * y_lo * one_m_cos).max(0.0).sqrt() * (1.0 + 1e-9);
                if dv_max.is_finite() {
                    tier_b_dv_max[e] = tier_b_dv_max[e].min(dv_max);
                    if dv_max < 2.0 {
                        let (u_lo, u_hi) = (((v_lo[v] - dv_max) * tap).max(v_lo[u]), ((v_hi[v] + dv_max) * tap).min(v_hi[u]));
                        if u_lo <= u_hi { v_lo[u] = u_lo; v_hi[u] = u_hi; }
                        let (vl, vh) = ((v_lo[u] / tap - dv_max).max(v_lo[v]), (v_hi[u] / tap + dv_max).min(v_hi[v]));
                        if vl <= vh { v_lo[v] = vl; v_hi[v] = vh; }
                    }
                }

                // Tier-C: when 1 - cos_max > 0, x*y <= d_max_sq / (2*(1 - cos_max)) => w_u*w_v cap
                if one_m_cos > 1e-9 {
                    let prod_ub = (tap * d_max_sq / (2.0 * one_m_cos)).min(v_hi[u] * v_hi[v]);
                    if prod_ub.is_finite() && prod_ub > 0.0 {
                        tier_c_w_prod_ub[e] = tier_c_w_prod_ub[e].min(prod_ub * prod_ub);
                    }
                }
            }
        }
        for (e, br) in net.branches.iter().enumerate() {
            if !br.status { continue; }
            let box_cap = (v_hi[br.from_idx] * v_hi[br.to_idx]).powi(2);
            tier_c_w_prod_ub[e] = tier_c_w_prod_ub[e].min(box_cap);
        }
        Self { is_neg_lmp, neg_lmp_count, v_lo, v_hi, d_min, d_max, tier_a_cos_min, tier_b_smax_sq, tier_b_dv_max, tier_c_w_prod_ub }
    }
}
