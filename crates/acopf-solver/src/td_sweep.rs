use crate::td_envelope::{RadialFeeder, RadialNode};
use crate::td_reconstruct::evaluate_feeder_exact;
use acopf_core::GridNetwork;

#[derive(Debug, Clone)]
pub struct FeederSweepResult {
    pub vm: Vec<f64>, pub va: Vec<f64>, pub p_root_exact: f64, pub q_root_exact: f64,
    pub tau_p: f64, pub tau_q: f64, pub max_limit_violation: f64, pub max_sweep_mismatch: f64,
}
#[derive(Debug, Clone, Default)]
pub struct SweepWorkspace {
    pub vr: Vec<f64>, pub vi: Vec<f64>, pub(crate) ir: Vec<f64>, pub(crate) ii: Vec<f64>, pub(crate) g_r: Vec<f64>, pub(crate) g_i: Vec<f64>,
    prev_gr1: Vec<f64>, prev_gi1: Vec<f64>, prev_fr1: Vec<f64>, prev_fi1: Vec<f64>,
    prev_gr2: Vec<f64>, prev_gi2: Vec<f64>, prev_fr2: Vec<f64>, prev_fi2: Vec<f64>,
    pub p_bal: Vec<f64>, pub q_bal: Vec<f64>,
}
impl SweepWorkspace {
    pub fn ensure(&mut self, m: usize) {
        if self.vr.len() >= m { return; }
        for v in [
            &mut self.vr, &mut self.vi, &mut self.ir, &mut self.ii, &mut self.g_r, &mut self.g_i,
            &mut self.prev_gr1, &mut self.prev_gi1, &mut self.prev_fr1, &mut self.prev_fi1,
            &mut self.prev_gr2, &mut self.prev_gi2, &mut self.prev_fr2, &mut self.prev_fi2,
            &mut self.p_bal, &mut self.q_bal,
        ] { v.resize(m, 0.0); }
    }
    pub(crate) fn aa2_step(&mut self, m: usize, hist: usize) {
        let (mut c1, mut c2) = (0.0f64, 0.0f64);
        if hist >= 1 {
            let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for k in 0..m {
                let (fr, fi) = (self.g_r[k] - self.vr[k], self.g_i[k] - self.vi[k]);
                let (df1r, df1i) = (fr - self.prev_fr1[k], fi - self.prev_fi1[k]);
                a11 += df1r * df1r + df1i * df1i; b1 += df1r * fr + df1i * fi;
                if hist >= 2 {
                    let (df2r, df2i) = (self.prev_fr1[k] - self.prev_fr2[k], self.prev_fi1[k] - self.prev_fi2[k]);
                    a12 += df1r * df2r + df1i * df2i; a22 += df2r * df2r + df2i * df2i; b2 += df2r * fr + df2i * fi;
                }
            }
            let det = a11 * a22 - a12 * a12;
            if hist >= 2 && det > 1e-12 * a11 * a22 && det > 1e-36 {
                c1 = ((a22 * b1 - a12 * b2) / det).clamp(-1.5, 2.0); c2 = ((a11 * b2 - a12 * b1) / det).clamp(-1.5, 2.0);
            } else if a11 > 1e-28 { c1 = (b1 / a11).clamp(-1.0, 1.5); }
        }
        for k in 0..m {
            let (fr, fi, gr, gi) = (self.g_r[k] - self.vr[k], self.g_i[k] - self.vi[k], self.g_r[k], self.g_i[k]);
            let (nvr, nvi) = if hist >= 2 && (c1 != 0.0 || c2 != 0.0) {
                (gr - c1 * (gr - self.prev_gr1[k]) - c2 * (self.prev_gr1[k] - self.prev_gr2[k]),
                 gi - c1 * (gi - self.prev_gi1[k]) - c2 * (self.prev_gi1[k] - self.prev_gi2[k]))
            } else if hist >= 1 && c1 != 0.0 {
                (gr - c1 * (gr - self.prev_gr1[k]), gi - c1 * (gi - self.prev_gi1[k]))
            } else { (gr, gi) };
            self.prev_gr2[k] = self.prev_gr1[k]; self.prev_gi2[k] = self.prev_gi1[k];
            self.prev_fr2[k] = self.prev_fr1[k]; self.prev_fi2[k] = self.prev_fi1[k];
            self.prev_gr1[k] = gr; self.prev_gi1[k] = gi; self.prev_fr1[k] = fr; self.prev_fi1[k] = fi;
            self.vr[k] = nvr; self.vi[k] = nvi;
        }
    }
}
pub fn forward_backward_exact_ac(net: &GridNetwork, feeder: &RadialFeeder, v_root: f64, theta_root: f64) -> FeederSweepResult {
    sweep_in_place(net, feeder, v_root, theta_root, &mut SweepWorkspace::default())
}

fn run_fbs_aa2_slice(net: &GridNetwork, nodes: &[RadialNode], v_root_r: f64, v_root_i: f64, ws: &mut SweepWorkspace) -> usize {
    let (m, mut hist, mut iters) = (nodes.len(), 0usize, 0usize);
    for _it in 0..25 {
        iters += 1;
        for (k, nd) in nodes.iter().enumerate() {
            let b = &net.buses[nd.bus_idx];
            let v2 = (ws.vr[k] * ws.vr[k] + ws.vi[k] * ws.vi[k]).max(1e-12);
            let (p_l, q_l) = (b.pd + b.gs * v2, b.qd - b.bs * v2);
            ws.ir[k] = (p_l * ws.vr[k] + q_l * ws.vi[k]) / v2; ws.ii[k] = (p_l * ws.vi[k] - q_l * ws.vr[k]) / v2;
        }
        for k in (0..m).rev() {
            let (nd, hb) = (&nodes[k], 0.5 * net.branches[nodes[k].branch_idx].b);
            ws.ir[k] += -hb * ws.vi[k]; ws.ii[k] += hb * ws.vr[k];
            if let Some(pk) = nd.parent_local_idx { ws.ir[pk] += ws.ir[k] - hb * ws.vi[pk]; ws.ii[pk] += ws.ii[k] + hb * ws.vr[pk]; }
        }
        let mut max_dv2 = 0.0f64;
        for (k, nd) in nodes.iter().enumerate() {
            let br = &net.branches[nd.branch_idx];
            let (pr, pi) = nd.parent_local_idx.map_or((v_root_r, v_root_i), |pk| (ws.g_r[pk], ws.g_i[pk]));
            ws.g_r[k] = pr - (br.r * ws.ir[k] - br.x * ws.ii[k]); ws.g_i[k] = pi - (br.r * ws.ii[k] + br.x * ws.ir[k]);
            let (dr, di) = (ws.g_r[k] - ws.vr[k], ws.g_i[k] - ws.vi[k]);
            max_dv2 = acopf_linalg::nan_max(max_dv2, dr * dr + di * di);
        }
        if !max_dv2.is_finite() { break; }
        if max_dv2 < 1e-26 { ws.vr[..m].copy_from_slice(&ws.g_r[..m]); ws.vi[..m].copy_from_slice(&ws.g_i[..m]); break; }
        ws.aa2_step(m, hist);
        hist = (hist + 1).min(2);
    }
    iters
}

/// Zero-alloc slice-based warm rectangular FBS sweep for flat `RadialFeederArena` (`#28`).
#[allow(clippy::too_many_arguments)]
pub fn sweep_tau_warm_slice(
    net: &GridNetwork, root_bus: usize, nodes: &[RadialNode], p_eq_lin: f64, q_eq_lin: f64,
    v_root: f64, theta_root: f64, vr_flat: &mut [f64], vi_flat: &mut [f64], root_prev: &mut (f64, f64), ws: &mut SweepWorkspace,
) -> (f64, f64, usize) {
    let (m, (s, c)) = (nodes.len(), theta_root.sin_cos());
    let (v_root_r, v_root_i) = (v_root * c, v_root * s);
    ws.ensure(m);
    let (old_n2, new_n2) = (root_prev.0 * root_prev.0 + root_prev.1 * root_prev.1, v_root_r * v_root_r + v_root_i * v_root_i);
    if old_n2 > 1e-6 && (0.25..=4.0).contains(&(new_n2 / old_n2)) {
        let inv = 1.0 / old_n2;
        let (qr, qi) = ((v_root_r * root_prev.0 + v_root_i * root_prev.1) * inv, (v_root_i * root_prev.0 - v_root_r * root_prev.1) * inv);
        for k in 0..m { ws.vr[k] = qr * vr_flat[k] - qi * vi_flat[k]; ws.vi[k] = qr * vi_flat[k] + qi * vr_flat[k]; }
    } else { for k in 0..m { ws.vr[k] = v_root_r; ws.vi[k] = v_root_i; } }
    let iters = run_fbs_aa2_slice(net, nodes, v_root_r, v_root_i, ws);
    vr_flat.copy_from_slice(&ws.vr[..m]); vi_flat.copy_from_slice(&ws.vi[..m]); *root_prev = (v_root_r, v_root_i);
    let (mut p_root, mut q_root) = (0.0, 0.0);
    for (k, nd) in nodes.iter().enumerate() {
        if nd.parent_local_idx.is_none() {
            let br = &net.branches[nd.branch_idx];
            let (vm_k, va_k) = ((ws.vr[k] * ws.vr[k] + ws.vi[k] * ws.vi[k]).sqrt(), ws.vi[k].atan2(ws.vr[k]));
            let (pf, qf) = if br.from_idx == root_bus { let fl = acopf_core::branch_flows(br, v_root, vm_k, theta_root, va_k); (fl.p_f, fl.q_f) }
                else { let fl = acopf_core::branch_flows(br, vm_k, v_root, va_k, theta_root); (fl.p_t, fl.q_t) };
            p_root += pf; q_root += qf;
        }
    }
    (p_root - p_eq_lin, q_root - q_eq_lin, iters)
}

#[allow(clippy::too_many_arguments)]
pub fn sweep_tau_warm_iters(net: &GridNetwork, f: &RadialFeeder, vr: f64, tr: f64, vrf: &mut [f64], vif: &mut [f64], rp: &mut (f64, f64), ws: &mut SweepWorkspace) -> (f64, f64, usize) { sweep_tau_warm_slice(net, f.root_bus, &f.nodes, f.p_eq_lin, f.q_eq_lin, vr, tr, vrf, vif, rp, ws) }
#[allow(clippy::too_many_arguments)]
pub fn sweep_tau_warm(net: &GridNetwork, f: &RadialFeeder, vr: f64, tr: f64, vrf: &mut [f64], vif: &mut [f64], rp: &mut (f64, f64), ws: &mut SweepWorkspace) -> (f64, f64) { let (tp, tq, _) = sweep_tau_warm_iters(net, f, vr, tr, vrf, vif, rp, ws); (tp, tq) }
pub fn sweep_in_place(net: &GridNetwork, f: &RadialFeeder, vr: f64, tr: f64, ws: &mut SweepWorkspace) -> FeederSweepResult {
    let (m, (s, c)) = (f.nodes.len(), tr.sin_cos()); let (vrr, vri) = (vr * c, vr * s); ws.ensure(m);
    for k in 0..m { ws.vr[k] = vrr; ws.vi[k] = vri; }
    let _ = run_fbs_aa2_slice(net, &f.nodes, vrr, vri, ws);
    evaluate_feeder_exact(net, f, vrr, vri, tr, &ws.vr[..m], &ws.vi[..m], &mut ws.p_bal[..m], &mut ws.q_bal[..m])
}
