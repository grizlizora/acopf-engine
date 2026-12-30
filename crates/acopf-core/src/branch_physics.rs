use crate::network::Branch;

#[derive(Debug, Clone, Copy, Default)]
pub struct BranchFlow { pub p_f: f64, pub q_f: f64, pub p_t: f64, pub q_t: f64 }

#[derive(Debug, Clone, Copy, Default)]
pub struct BranchGrads {
    pub flow: BranchFlow, pub sin_d: f64, pub cos_d: f64,
    pub dpf_dti: f64, pub dpf_dtj: f64, pub dpf_dvi: f64, pub dpf_dvj: f64,
    pub dqf_dti: f64, pub dqf_dtj: f64, pub dqf_dvi: f64, pub dqf_dvj: f64,
    pub dpt_dti: f64, pub dpt_dtj: f64, pub dpt_dvi: f64, pub dpt_dvj: f64,
    pub dqt_dti: f64, pub dqt_dtj: f64, pub dqt_dvi: f64, pub dqt_dvj: f64,
}

/// Exact PGLib-OPF MODEL.tex pi-model branch power flows + `(sin_d, cos_d)` (`#16`).
#[inline]
pub fn branch_flows_sc(br: &Branch, vi: f64, vj: f64, ti: f64, tj: f64) -> (BranchFlow, f64, f64) {
    let (g, b, b_sh) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
    let inv_t = 1.0 / br.tap;
    let inv_t2 = inv_t * inv_t;
    let (s, c) = (ti - tj - br.shift_rad).sin_cos();
    let vivj_t = vi * vj * inv_t;
    let p_f = g * inv_t2 * vi * vi - vivj_t * (g * c + b * s);
    let q_f = -b_sh * inv_t2 * vi * vi - vivj_t * (g * s - b * c);
    let p_t = g * vj * vj - vivj_t * (g * c - b * s);
    let q_t = -b_sh * vj * vj + vivj_t * (g * s + b * c);
    (BranchFlow { p_f, q_f, p_t, q_t }, s, c)
}

/// Exact PGLib-OPF MODEL.tex pi-model branch power flows (p.u.).
#[inline]
pub fn branch_flows(br: &Branch, vi: f64, vj: f64, ti: f64, tj: f64) -> BranchFlow {
    branch_flows_sc(br, vi, vj, ti, tj).0
}

/// Computes exact `BranchGrads` from cached `(flow, sin_d, cos_d)` with `0` `sin_cos()` calls and `0` ULP drift (`#16`).
#[inline]
pub fn branch_grads_from_flow_sc(br: &Branch, vi: f64, vj: f64, flow: BranchFlow, s: f64, c: f64) -> BranchGrads {
    let (g, b, b_sh) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
    let inv_t = 1.0 / br.tap;
    let inv_t2 = inv_t * inv_t;
    let vivj_t = vi * vj * inv_t;
    let (f_pc, f_ps, t_pc, t_ps) = (g * c + b * s, g * s - b * c, g * c - b * s, g * s + b * c);
    let (dpf_dti, dqf_dti, dpt_dti, dqt_dti) = (vivj_t * f_ps, -vivj_t * f_pc, vivj_t * t_ps, vivj_t * t_pc);
    BranchGrads {
        flow, sin_d: s, cos_d: c,
        dpf_dti, dpf_dtj: -dpf_dti,
        dpf_dvi: 2.0 * g * inv_t2 * vi - vj * inv_t * f_pc,
        dpf_dvj: -vi * inv_t * f_pc,
        dqf_dti, dqf_dtj: -dqf_dti,
        dqf_dvi: -2.0 * b_sh * inv_t2 * vi - vj * inv_t * f_ps,
        dqf_dvj: -vi * inv_t * f_ps,
        dpt_dti, dpt_dtj: -dpt_dti,
        dpt_dvi: -vj * inv_t * t_pc,
        dpt_dvj: 2.0 * g * vj - vi * inv_t * t_pc,
        dqt_dti, dqt_dtj: -dqt_dti,
        dqt_dvi: vj * inv_t * t_ps,
        dqt_dvj: -2.0 * b_sh * vj + vi * inv_t * t_ps,
    }
}

/// Exact PGLib-OPF MODEL.tex branch flows and first partial derivatives.
#[inline]
pub fn branch_flows_and_grads(br: &Branch, vi: f64, vj: f64, ti: f64, tj: f64) -> BranchGrads {
    let (flow, s, c) = branch_flows_sc(br, vi, vj, ti, tj);
    branch_grads_from_flow_sc(br, vi, vj, flow, s, c)
}
