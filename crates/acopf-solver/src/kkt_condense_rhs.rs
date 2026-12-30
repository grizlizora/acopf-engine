use crate::kkt_assembly::KktStep;
use crate::kkt_condense::KktCondenseMap;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use rayon::prelude::*;

/// Zero-alloc condensed RHS builder reusing `rhs_out` & `rhs_i_eff` (`#07`, `#09`).
#[allow(clippy::too_many_arguments)]
pub fn build_condensed_rhs_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    map: &KktCondenseMap, ineq_condensed: &[bool], rhs_full: &[f64],
    rhs_out: &mut Vec<f64>, rhs_i_eff: &mut Vec<f64>,
) {
    let (nx, me, mi, nxf) = (model.nx, model.me, model.mi, map.nx_free);
    if rhs_out.len() != map.n_kkt { rhs_out.resize(map.n_kkt, 0.0); } else { rhs_out.fill(0.0); }
    if rhs_i_eff.len() != mi { rhs_i_eff.resize(mi, 0.0); }
    for (kf, &i) in map.free_to_x.iter().enumerate() { rhs_out[kf] = rhs_full[i]; }
    for r in 0..me { rhs_out[nxf + r] = rhs_full[nx + r]; }
    rhs_i_eff.copy_from_slice(&rhs_full[nx + me..nx + me + mi]);
    if map.fixed_x.iter().any(|&c| 0.5 * (model.lb[c] + model.ub[c]) - st.x[c] != 0.0) {
        for &(r, c, v) in &ev.je_triplets { if model.is_fixed[c] { rhs_out[nxf + r] -= v * (0.5 * (model.lb[c] + model.ub[c]) - st.x[c]); } }
        for &(r, c, v) in &ev.ji_triplets { if model.is_fixed[c] { rhs_i_eff[r] -= v * (0.5 * (model.lb[c] + model.ub[c]) - st.x[c]); } }
    }
    for r in 0..mi {
        if !ineq_condensed[r] { continue; }
        let w = map.sigma_i[r] * rhs_i_eff[r];
        for p in map.ji_ptr[r]..map.ji_ptr[r + 1] {
            if let Some(kc) = map.x_to_kkt[ev.ji_triplets[p].1] { rhs_out[kc] += w * ev.ji_triplets[p].2; }
        }
    }
    for (exp_pos, &r) in map.exp_ineqs.iter().enumerate() { rhs_out[nxf + me + exp_pos] = rhs_i_eff[r]; }
}

pub fn build_condensed_rhs(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    map: &KktCondenseMap, ineq_condensed: &[bool], rhs_full: &[f64],
) -> Vec<f64> {
    let (mut rhs, mut tmp) = (Vec::new(), Vec::new());
    build_condensed_rhs_into(model, st, ev, map, ineq_condensed, rhs_full, &mut rhs, &mut tmp);
    rhs
}

/// Zero-alloc recovery of full `KktStep` from condensed solution `sol` into `out` (`#07`, `#09`).
#[allow(clippy::too_many_arguments)]
pub fn recover_condensed_step_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, map: &KktCondenseMap,
    ineq_condensed: &[bool], sol: &[f64], rhs_full: &[f64],
    r_zl: &[f64], r_zu: &[f64], r_si: &[f64], delta_h: f64, out: &mut KktStep,
) {
    let (nx, me, mi, nxf) = (model.nx, model.me, model.mi, map.nx_free);
    out.ensure(nx, me, mi);
    out.delta_h = delta_h;
    if nx >= 16_384 && rayon::current_num_threads() > 1 {
        out.dx.par_chunks_mut(1024).zip(out.dz_l.par_chunks_mut(1024)).zip(out.dz_u.par_chunks_mut(1024)).enumerate().for_each(|(blk, ((dxc, dzlc), dzuc))| {
            let base = blk * 1024;
            for k in 0..dxc.len() {
                let i = base + k;
                if let Some(kf) = map.x_to_kkt[i] {
                    let dx = sol[kf]; dxc[k] = dx;
                    dzlc[k] = if model.has_lb[i] { -(st.z_l[i] * dx + r_zl[i]) / (st.x[i] - model.lb[i]).max(1e-15) } else { 0.0 };
                    dzuc[k] = if model.has_ub[i] { (st.z_u[i] * dx - r_zu[i]) / (model.ub[i] - st.x[i]).max(1e-15) } else { 0.0 };
                } else { dxc[k] = 0.5 * (model.lb[i] + model.ub[i]) - st.x[i]; dzlc[k] = 0.0; dzuc[k] = 0.0; }
            }
        });
    } else {
        for i in 0..nx {
            if let Some(kf) = map.x_to_kkt[i] {
                let dx = sol[kf]; out.dx[i] = dx;
                out.dz_l[i] = if model.has_lb[i] { -(st.z_l[i] * dx + r_zl[i]) / (st.x[i] - model.lb[i]).max(1e-15) } else { 0.0 };
                out.dz_u[i] = if model.has_ub[i] { (st.z_u[i] * dx - r_zu[i]) / (model.ub[i] - st.x[i]).max(1e-15) } else { 0.0 };
            } else { out.dx[i] = 0.5 * (model.lb[i] + model.ub[i]) - st.x[i]; out.dz_l[i] = 0.0; out.dz_u[i] = 0.0; }
        }
    }
    out.dlam_e.copy_from_slice(&sol[nxf..nxf + me]);
    if mi >= 8192 && rayon::current_num_threads() > 1 {
        let dx_ro = &out.dx;
        out.dlam_i.par_chunks_mut(1024).enumerate().for_each(|(blk, ch)| {
            for (k, dst) in ch.iter_mut().enumerate() {
                let r = blk * 1024 + k; if !ineq_condensed[r] { continue; }
                let mut jdx = 0.0;
                for p in map.ji_ptr[r]..map.ji_ptr[r + 1] { let (_, c, v) = ev.ji_triplets[p]; jdx += v * dx_ro[c]; }
                *dst = map.sigma_i[r] * (jdx - rhs_full[nx + me + r]);
            }
        });
    } else {
        for r in 0..mi {
            if !ineq_condensed[r] { continue; }
            let mut jdx = 0.0;
            for p in map.ji_ptr[r]..map.ji_ptr[r + 1] { let (_, c, v) = ev.ji_triplets[p]; jdx += v * out.dx[c]; }
            out.dlam_i[r] = map.sigma_i[r] * (jdx - rhs_full[nx + me + r]);
        }
    }
    for (exp_pos, &r) in map.exp_ineqs.iter().enumerate() { out.dlam_i[r] = sol[nxf + me + exp_pos]; }
    if mi >= 8192 && rayon::current_num_threads() > 1 {
        out.ds_i.par_chunks_mut(1024).zip(out.dlam_i.par_chunks(1024)).enumerate().for_each(|(blk, (dsc, dlc))| {
            for k in 0..dsc.len() { let r = blk * 1024 + k; dsc[k] = -(st.s_i[r] * dlc[k] + r_si[r]) / st.lam_i[r].max(1e-15); }
        });
    } else { for k in 0..mi { out.ds_i[k] = -(st.s_i[k] * out.dlam_i[k] + r_si[k]) / st.lam_i[k].max(1e-15); } }
}

#[allow(clippy::too_many_arguments)]
pub fn recover_condensed_step(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, map: &KktCondenseMap,
    ineq_condensed: &[bool], sol: &[f64], rhs_full: &[f64],
    r_zl: &[f64], r_zu: &[f64], r_si: &[f64], delta_h: f64,
) -> KktStep {
    let mut out = KktStep::zeros(model.nx, model.me, model.mi);
    recover_condensed_step_into(model, st, ev, map, ineq_condensed, sol, rhs_full, r_zl, r_zu, r_si, delta_h, &mut out);
    out
}

/// Extends an existing fill-reducing permutation by inserting newly appended rows after their max neighbor.
pub fn insert_new_rows_perm(prev: &acopf_linalg::SqdSymbolic, csc: &acopf_linalg::SymCscMatrix, n_kkt: usize) -> Vec<usize> {
    let mut inv = vec![0usize; prev.n];
    for (pos, &old) in prev.perm.iter().enumerate() { inv[old] = pos; }
    let mut ins: Vec<(usize, usize)> = (prev.n..n_kkt).map(|c| {
        let pos = csc.row_idx[csc.col_ptr[c]..csc.col_ptr[c + 1]]
            .iter().filter(|&&r| r < prev.n).map(|&r| inv[r]).max().unwrap_or(prev.n - 1);
        (pos, c)
    }).collect();
    ins.sort_unstable();
    let (mut p, mut k) = (Vec::with_capacity(n_kkt), 0usize);
    for (pos, &old) in prev.perm.iter().enumerate() {
        p.push(old);
        while k < ins.len() && ins[k].0 == pos { p.push(ins[k].1); k += 1; }
    }
    p
}
