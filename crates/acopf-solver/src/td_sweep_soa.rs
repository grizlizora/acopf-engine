use crate::td_envelope::SweepWorkspace;
pub use crate::td_soa_pack::{pack_and_envelope_soa, RadialSoaPhysics};
use acopf_linalg::nan_max;

/// Real-root-frame L1-resident SoA FBS + AA(2) sweep with pre-sliced NEON-friendly loops (`WP-F`).
fn run_fbs_aa2_soa(soa: &RadialSoaPhysics, a0: usize, m: usize, v_root: f64, ws: &mut SweepWorkspace) -> usize {
    let (pd, qd, r, x, pl) = (&soa.pd[a0..a0 + m], &soa.qd[a0..a0 + m], &soa.r[a0..a0 + m], &soa.x[a0..a0 + m], &soa.parent_local[a0..a0 + m]);
    let (mut hist, mut iters) = (0usize, 0usize);
    for _ in 0..25 {
        iters += 1;
        {
            let (vr, vi, ir, ii, gr, gi) = (&ws.vr[..m], &ws.vi[..m], &mut ws.ir[..m], &mut ws.ii[..m], &mut ws.g_r[..m], &mut ws.g_i[..m]);
            if soa.has_shunts {
                let (gs, bs, bch) = (&soa.gs[a0..a0 + m], &soa.bs[a0..a0 + m], &soa.b_ch[a0..a0 + m]);
                for k in 0..m {
                    let (vrk, vik) = (vr[k], vi[k]);
                    let v2 = (vrk * vrk + vik * vik).max(1e-12);
                    let (p_l, q_l, inv) = (pd[k] + gs[k] * v2, qd[k] - bs[k] * v2, 1.0 / v2);
                    ir[k] = (p_l * vrk + q_l * vik) * inv; ii[k] = (p_l * vik - q_l * vrk) * inv;
                }
                for k in (0..m).rev() {
                    let hb = 0.5 * bch[k];
                    ir[k] += -hb * vi[k]; ii[k] += hb * vr[k];
                    let pk = pl[k] as usize;
                    if pk < m { ir[pk] += ir[k] - hb * vi[pk]; ii[pk] += ii[k] + hb * vr[pk]; }
                }
            } else {
                for k in 0..m {
                    let (vrk, vik) = (vr[k], vi[k]);
                    let inv = 1.0 / (vrk * vrk + vik * vik).max(1e-12);
                    ir[k] = (pd[k] * vrk + qd[k] * vik) * inv; ii[k] = (pd[k] * vik - qd[k] * vrk) * inv;
                }
                for k in (0..m).rev() {
                    let pk = pl[k] as usize;
                    if pk < m { ir[pk] += ir[k]; ii[pk] += ii[k]; }
                }
            }
            let mut max_dv2 = 0.0f64;
            for k in 0..m {
                let pk = pl[k] as usize;
                let (pr, pi) = if pk < m { (gr[pk], gi[pk]) } else { (v_root, 0.0) };
                let (rk, xk, irk, iik) = (r[k], x[k], ir[k], ii[k]);
                gr[k] = pr - (rk * irk - xk * iik); gi[k] = pi - (rk * iik + xk * irk);
                let (dr, di) = (gr[k] - vr[k], gi[k] - vi[k]);
                max_dv2 = nan_max(max_dv2, dr * dr + di * di);
            }
            if !max_dv2.is_finite() { break; }
            if max_dv2 < 1e-26 { ws.vr[..m].copy_from_slice(&ws.g_r[..m]); ws.vi[..m].copy_from_slice(&ws.g_i[..m]); break; }
        }
        ws.aa2_step(m, hist);
        hist = (hist + 1).min(2);
    }
    iters
}

/// U(1)-invariant SoA warm sweep (`M6`/`WP-F`): restricts root-edge loop to `0..n_rc` direct root children.
#[allow(clippy::too_many_arguments)]
pub fn sweep_tau_warm_soa(
    soa: &RadialSoaPhysics, a0: usize, m: usize, n_rc: usize, p_eq_lin: f64, q_eq_lin: f64, v_root: f64,
    vr_flat: &mut [f64], vi_flat: &mut [f64], root_vm_prev: &mut f64, tau_prev: &mut (f64, f64), ws: &mut SweepWorkspace,
) -> (f64, f64, usize) {
    if *root_vm_prev > 0.0 && (v_root - *root_vm_prev).abs() <= 1e-12 { return (tau_prev.0, tau_prev.1, 0); }
    ws.ensure(m);
    if *root_vm_prev > 1e-3 && (0.5..=2.0).contains(&(v_root / *root_vm_prev)) {
        let sc = v_root / *root_vm_prev;
        for k in 0..m { ws.vr[k] = sc * vr_flat[k]; ws.vi[k] = sc * vi_flat[k]; }
    } else {
        for k in 0..m { ws.vr[k] = v_root; ws.vi[k] = 0.0; }
    }
    let iters = run_fbs_aa2_soa(soa, a0, m, v_root, ws);
    vr_flat.copy_from_slice(&ws.vr[..m]); vi_flat.copy_from_slice(&ws.vi[..m]);
    let (mut p_root, mut q_root) = (0.0, 0.0);
    for k in 0..n_rc.min(m) {
        let idx = a0 + k;
        let (rk, xk) = (soa.r[idx], soa.x[idx]);
        let inv_z2 = 1.0 / (rk * rk + xk * xk).max(1e-24);
        let (gs, bs) = (rk * inv_z2, -xk * inv_z2);
        let (dvr, dvi) = (v_root - ws.vr[k], -ws.vi[k]);
        let hb = if soa.has_shunts { 0.5 * soa.b_ch[idx] } else { 0.0 };
        let (ir_p, ii_p) = (dvr * gs - dvi * bs, dvr * bs + dvi * gs + hb * v_root);
        p_root += v_root * ir_p; q_root += -v_root * ii_p;
    }
    let tau = (p_root - p_eq_lin, q_root - q_eq_lin);
    *root_vm_prev = v_root; *tau_prev = tau;
    (tau.0, tau.1, iters)
}

/// In-place exact Kirchhoff check + polar conversion using L1 SoA `lim` (`WP-3`, zero `net.branches` scatter).
#[allow(clippy::too_many_arguments)]
pub fn verify_and_to_polar_soa_inplace(
    soa: &RadialSoaPhysics, a0: usize, m: usize, v_root: f64, theta_root: f64,
    vr_vm: &mut [f64], vi_va: &mut [f64], ws: &mut SweepWorkspace,
) -> (f64, f64) {
    ws.ensure(m);
    let (vr, vi, p_bal, q_bal) = (&mut ws.vr[..m], &mut ws.vi[..m], &mut ws.p_bal[..m], &mut ws.q_bal[..m]);
    vr.copy_from_slice(&vr_vm[..m]); vi.copy_from_slice(&vi_va[..m]);
    let mut max_vio = 0.0f64;
    for k in 0..m {
        let (idx, v2) = (a0 + k, vr[k] * vr[k] + vi[k] * vi[k]);
        vr_vm[k] = v2.sqrt(); vi_va[k] = vi[k].atan2(vr[k]) + theta_root;
        let (gs, bs) = if soa.has_shunts { (soa.gs[idx], soa.bs[idx]) } else { (0.0, 0.0) };
        p_bal[k] = -soa.pd[idx] - gs * v2; q_bal[k] = -soa.qd[idx] + bs * v2;
    }
    for k in 0..m {
        let idx = a0 + k;
        max_vio = nan_max(max_vio, nan_max(soa.vmin[idx] - vr_vm[k], vr_vm[k] - soa.vmax[idx]));
        let pk = soa.parent_local[idx] as usize;
        let (pr, pi, tp) = if pk < m { (vr[pk], vi[pk], vi_va[pk]) } else { (v_root, 0.0, theta_root) };
        let (rk, xk) = (soa.r[idx], soa.x[idx]);
        let inv_z2 = 1.0 / (rk * rk + xk * xk).max(1e-24);
        let (dvr, dvi, g_s, b_s) = (pr - vr[k], pi - vi[k], rk * inv_z2, -xk * inv_z2);
        let hb = if soa.has_shunts { 0.5 * soa.b_ch[idx] } else { 0.0 };
        let (ir_p, ii_p) = (dvr * g_s - dvi * b_s - hb * pi, dvr * b_s + dvi * g_s + hb * pr);
        let (ir_c, ii_c) = (-dvr * g_s + dvi * b_s - hb * vi[k], -dvr * b_s - dvi * g_s + hb * vr[k]);
        let (pf_p, qf_p) = (pr * ir_p + pi * ii_p, pi * ir_p - pr * ii_p);
        let (pf_c, qf_c) = (vr[k] * ir_c + vi[k] * ii_c, vi[k] * ir_c - vr[k] * ii_c);
        p_bal[k] -= pf_c; q_bal[k] -= qf_c;
        if pk < m { p_bal[pk] -= pf_p; q_bal[pk] -= qf_p; }
        let [rate_a, angmin_rad, angmax_rad] = soa.lim[idx];
        if rate_a > 0.0 {
            let s2 = nan_max(pf_p * pf_p + qf_p * qf_p, pf_c * pf_c + qf_c * qf_c);
            if !s2.is_finite() || s2 > rate_a * rate_a { max_vio = nan_max(max_vio, s2.sqrt() - rate_a); }
        }
        let dth = if soa.from_is_parent[idx] != 0 { tp - vi_va[k] } else { vi_va[k] - tp };
        max_vio = nan_max(max_vio, nan_max(angmin_rad - dth, dth - angmax_rad));
    }
    let max_mis = p_bal[..m].iter().chain(q_bal[..m].iter()).fold(0.0f64, |acc, &v| nan_max(acc, v.abs()));
    (max_vio, max_mis)
}
