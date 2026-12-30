use crate::p6_sheaf_part::SheafPartition;
use acopf_core::{branch_flows, Branch, BranchFlow, GridNetwork};
use rayon::prelude::*;

/// Fixed-point quantization scale `2^40` for exact bit-conserving `i128` seam reflux accounting.
pub const SCALE_Q40: f64 = 1_099_511_627_776.0;
const INV_SCALE_Q40: f64 = 1.0 / SCALE_Q40;

#[inline]
pub fn quantize_q40(val: f64) -> i128 {
    if !val.is_finite() { return 0; }
    (val * SCALE_Q40).round() as i128
}

#[inline]
pub fn dequantize_q40(q: i128) -> f64 { (q as f64) * INV_SCALE_Q40 }

/// Exact series-midpoint split of a pi-model branch `u -> m_e -> v` with endpoint shunts preserved.
#[derive(Debug, Clone, Copy)]
pub struct MidpointSplit {
    pub fu: BranchFlow, pub fv: BranchFlow,
    pub p_f_u: f64, pub q_f_u: f64, pub p_t_v: f64, pub q_t_v: f64,
    pub loss_p: f64, pub loss_q: f64, pub mism_p: f64, pub mism_q: f64,
}

/// Exact electrical midpoint phasor `m_e = 0.5 * (V_u/tap * e^{j(va_u-shift)} + V_v * e^{j va_v})`.
#[inline]
pub fn exact_midpoint_voltage(br: &Branch, vm_u: f64, va_u: f64, vm_v: f64, va_v: f64) -> (f64, f64) {
    let inv_t = 1.0 / br.tap;
    let (su, cu) = (va_u - br.shift_rad).sin_cos();
    let (sv, cv) = va_v.sin_cos();
    let mr = 0.5 * (vm_u * inv_t * cu + vm_v * cv);
    let mi = 0.5 * (vm_u * inv_t * su + vm_v * sv);
    (mr.hypot(mi).max(1e-6), mi.atan2(mr))
}

/// Evaluates half-branch flows `(u -> m_e, m_e -> v)` with exact `(vi, vj, ti, tj)` arguments
/// and endpoint shunt charging `0.5*b` assigned to buses `u` and `v` (zero shunt at midpoint `m_e`).
pub fn midpoint_branch_split(
    br: &Branch, vm_u: f64, va_u: f64, vm_m: f64, va_m: f64, vm_v: f64, va_v: f64,
) -> MidpointSplit {
    let (gh, bh) = Branch::series_admittance(0.5 * br.r, 0.5 * br.x);
    let half_u = Branch {
        from_idx: br.from_idx, to_idx: br.to_idx, from_id: br.from_id, to_id: br.to_id,
        r: 0.5 * br.r, x: 0.5 * br.x, b: 0.0, g_ser: gh, b_ser: bh,
        tap: br.tap, shift_rad: br.shift_rad, rate_a: br.rate_a,
        angmin_rad: br.angmin_rad, angmax_rad: br.angmax_rad, status: true,
    };
    let half_v = Branch {
        from_idx: br.from_idx, to_idx: br.to_idx, from_id: br.from_id, to_id: br.to_id,
        r: 0.5 * br.r, x: 0.5 * br.x, b: 0.0, g_ser: gh, b_ser: bh,
        tap: 1.0, shift_rad: 0.0, rate_a: br.rate_a,
        angmin_rad: br.angmin_rad, angmax_rad: br.angmax_rad, status: true,
    };
    let fu = branch_flows(&half_u, vm_u, vm_m, va_u, va_m);
    let fv = branch_flows(&half_v, vm_m, vm_v, va_m, va_v);
    let inv_t = 1.0 / br.tap;
    let q_f_u = fu.q_f - 0.5 * br.b * (vm_u * inv_t) * (vm_u * inv_t);
    let q_t_v = fv.q_t - 0.5 * br.b * vm_v * vm_v;
    let loss_p = (fu.p_f + fu.p_t) + (fv.p_f + fv.p_t);
    let loss_q = (fu.q_f + fu.q_t) + (fv.q_f + fv.q_t);
    MidpointSplit {
        fu, fv, p_f_u: fu.p_f, q_f_u, p_t_v: fv.p_t, q_t_v, loss_p, loss_q,
        mism_p: fu.p_t + fv.p_f, mism_q: fu.q_t + fv.q_f,
    }
}

/// Zero-alloc antisymmetric `i128` seam-flux ledger guaranteeing `net_sum_i128() == (0, 0)` (`#24`).
#[derive(Debug, Clone)]
pub struct AntisymSeamLedger {
    pub n_domains: usize,
    pub seam_dp_q40: Vec<i128>, pub seam_dq_q40: Vec<i128>,
    pub seam_mism_p: Vec<f64>, pub seam_mism_q: Vec<f64>,
    pub dom_p_q40: Vec<i128>, pub dom_q_q40: Vec<i128>,
    pub max_seam_mismatch: f64,
    eval_buf: Vec<(i128, i128, f64, f64)>,
}

impl AntisymSeamLedger {
    pub fn new(n_domains: usize, n_seams: usize) -> Self {
        Self {
            n_domains, seam_dp_q40: vec![0; n_seams], seam_dq_q40: vec![0; n_seams],
            seam_mism_p: vec![0.0; n_seams], seam_mism_q: vec![0.0; n_seams],
            dom_p_q40: vec![0; n_domains], dom_q_q40: vec![0; n_domains],
            max_seam_mismatch: 0.0, eval_buf: vec![(0, 0, 0.0, 0.0); n_seams],
        }
    }

    /// Evaluates midpoint seam fluxes in parallel into reusable `self.eval_buf` (0 per-tick heap alloc).
    pub fn accumulate_midpoint_fluxes_at(
        &mut self, net: &GridNetwork, part: &SheafPartition,
        vm: &[f64], va: &[f64], vm_m: &[f64], va_m: &[f64],
    ) {
        if self.eval_buf.len() != part.seams.len() { self.eval_buf.resize(part.seams.len(), (0, 0, 0.0, 0.0)); }
        self.eval_buf.par_iter_mut().enumerate().for_each(|(k, slot)| {
            let se = &part.seams[k];
            let br = &net.branches[se.branch_idx];
            let sp = midpoint_branch_split(br, vm[se.u], va[se.u], vm_m[k], va_m[k], vm[se.v], va[se.v]);
            *slot = (quantize_q40(0.5 * (sp.fv.p_f - sp.fu.p_t)), quantize_q40(0.5 * (sp.fv.q_f - sp.fu.q_t)), sp.mism_p, sp.mism_q);
        });

        self.dom_p_q40.fill(0);
        self.dom_q_q40.fill(0);
        self.max_seam_mismatch = 0.0;
        for (k, (&se, &(dp, dq, mp, mq))) in part.seams.iter().zip(&self.eval_buf).enumerate() {
            self.seam_dp_q40[k] = dp; self.seam_dq_q40[k] = dq;
            self.seam_mism_p[k] = mp; self.seam_mism_q[k] = mq;
            self.dom_p_q40[se.dom_u] += dp; self.dom_p_q40[se.dom_v] -= dp;
            self.dom_q_q40[se.dom_u] += dq; self.dom_q_q40[se.dom_v] -= dq;
            self.max_seam_mismatch = acopf_linalg::nan_max(self.max_seam_mismatch, acopf_linalg::nan_max(mp.abs(), mq.abs()));
        }
    }

    pub fn accumulate_midpoint_fluxes(&mut self, net: &GridNetwork, part: &SheafPartition, vm: &[f64], va: &[f64]) {
        let (mut vm_m, mut va_m) = (Vec::with_capacity(part.seams.len()), Vec::with_capacity(part.seams.len()));
        for se in &part.seams {
            let (m_v, m_a) = exact_midpoint_voltage(&net.branches[se.branch_idx], vm[se.u], va[se.u], vm[se.v], va[se.v]);
            vm_m.push(m_v); va_m.push(m_a);
        }
        self.accumulate_midpoint_fluxes_at(net, part, vm, va, &vm_m, &va_m);
    }

    pub fn net_sum_i128(&self) -> (i128, i128) {
        (self.dom_p_q40.iter().copied().sum(), self.dom_q_q40.iter().copied().sum())
    }

    pub fn reflux_drift_i128(&self) -> i128 {
        let (sp, sq) = self.net_sum_i128();
        sp.abs() + sq.abs()
    }
}
