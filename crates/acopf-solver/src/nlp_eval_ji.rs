use crate::nlp_model::{AcOpfModel, IneqKind};
use acopf_core::BranchGrads;

/// Parallel recursive `c_i` & `ji_triplets` filler using precomputed `model.ji_ptr` (`#15`, 0 ULP drift).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_ji_rec(
    model: &AcOpfModel<'_>, x: &[f64], bgs: &[BranchGrads],
    r0: usize, r1: usize, c_i: &mut [f64], ji: &mut [(usize, usize, f64)], par: bool, write_ci: bool,
) {
    if par && r1 - r0 >= 4096 {
        let mid = r0 + (r1 - r0) / 2;
        let (cl, cr) = c_i.split_at_mut(mid - r0);
        let (jl, jr) = ji.split_at_mut(model.ji_ptr[mid] - model.ji_ptr[r0]);
        rayon::join(
            || fill_ji_rec(model, x, bgs, r0, mid, cl, jl, true, write_ci),
            || fill_ji_rec(model, x, bgs, mid, r1, cr, jr, true, write_ci),
        );
        return;
    }
    let (nb, base_p) = (model.nb, model.ji_ptr[r0]);
    for row in r0..r1 {
        let off = model.ji_ptr[row] - base_p;
        match model.ineqs[row] {
            IneqKind::ThermalFrom { branch_idx, active_pos, th_scale, th_rhs } => {
                let (br, bg) = (&model.net.branches[branch_idx], &bgs[active_pos]);
                let (i, j, pf, qf, s) = (br.from_idx, br.to_idx, bg.flow.p_f, bg.flow.q_f, 2.0 * th_scale);
                if write_ci { c_i[row - r0] = (pf * pf + qf * qf) * th_scale - th_rhs; }
                ji[off] = (row, i, s * (pf * bg.dpf_dti + qf * bg.dqf_dti));
                ji[off + 1] = (row, j, s * (pf * bg.dpf_dtj + qf * bg.dqf_dtj));
                ji[off + 2] = (row, nb + i, s * (pf * bg.dpf_dvi + qf * bg.dqf_dvi));
                ji[off + 3] = (row, nb + j, s * (pf * bg.dpf_dvj + qf * bg.dqf_dvj));
            }
            IneqKind::ThermalTo { branch_idx, active_pos, th_scale, th_rhs } => {
                let (br, bg) = (&model.net.branches[branch_idx], &bgs[active_pos]);
                let (i, j, pt, qt, s) = (br.from_idx, br.to_idx, bg.flow.p_t, bg.flow.q_t, 2.0 * th_scale);
                if write_ci { c_i[row - r0] = (pt * pt + qt * qt) * th_scale - th_rhs; }
                ji[off] = (row, i, s * (pt * bg.dpt_dti + qt * bg.dqt_dti));
                ji[off + 1] = (row, j, s * (pt * bg.dpt_dtj + qt * bg.dqt_dtj));
                ji[off + 2] = (row, nb + i, s * (pt * bg.dpt_dvi + qt * bg.dqt_dvi));
                ji[off + 3] = (row, nb + j, s * (pt * bg.dpt_dvj + qt * bg.dqt_dvj));
            }
            IneqKind::AngleUpper { branch_idx, limit } => {
                let br = &model.net.branches[branch_idx];
                if write_ci { c_i[row - r0] = (x[br.from_idx] - x[br.to_idx]) - limit; }
                ji[off] = (row, br.from_idx, 1.0); ji[off + 1] = (row, br.to_idx, -1.0);
            }
            IneqKind::AngleLower { branch_idx, limit } => {
                let br = &model.net.branches[branch_idx];
                if write_ci { c_i[row - r0] = limit - (x[br.from_idx] - x[br.to_idx]); }
                ji[off] = (row, br.from_idx, -1.0); ji[off + 1] = (row, br.to_idx, 1.0);
            }
        }
    }
}
