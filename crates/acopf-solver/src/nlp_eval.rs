use crate::nlp_eval_ji::fill_ji_rec;
use crate::nlp_model::AcOpfModel;
use crate::nlp_values::EvalBuf;
use acopf_core::{branch_flows_and_grads, branch_grads_from_flow_sc, BranchGrads};
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct NlpEval {
    pub obj_raw: f64, pub obj_scaled: f64, pub grad_f: Vec<f64>, pub c_e: Vec<f64>, pub c_i: Vec<f64>,
    pub je_triplets: Vec<(usize, usize, f64)>, pub ji_triplets: Vec<(usize, usize, f64)>,
    pub branch_evals: Vec<BranchGrads>,
}
impl NlpEval {
    pub fn empty(model: &AcOpfModel<'_>) -> Self {
        let je_len = model.je_branch_offset + model.active_branches.len() * 16;
        let ji_len = *model.ji_ptr.last().unwrap_or(&0);
        Self {
            obj_raw: 0.0, obj_scaled: 0.0, grad_f: vec![0.0; model.nx], c_e: vec![0.0; model.me], c_i: vec![0.0; model.mi],
            je_triplets: vec![(0, 0, 0.0); je_len], ji_triplets: vec![(0, 0, 0.0); ji_len],
            branch_evals: vec![BranchGrads::default(); model.active_branches.len()],
        }
    }
}
pub fn evaluate_nlp(model: &AcOpfModel<'_>, x: &[f64]) -> NlpEval { let mut ev = NlpEval::empty(model); evaluate_nlp_into(model, x, &mut ev); ev }
pub fn evaluate_nlp_into(model: &AcOpfModel<'_>, x: &[f64], ev: &mut NlpEval) { evaluate_nlp_mode_into(model, x, ev, true); }

/// Pre-indexed parallel NLP evaluation (fused `branch_evals + je_triplets` + parallel `ji_triplets`, `#15`).
pub fn evaluate_nlp_mode_into(model: &AcOpfModel<'_>, x: &[f64], ev: &mut NlpEval, allow_parallel: bool) {
    let (nb, inv_sf, nbr) = (model.nb, 1.0 / model.obj_scale, model.active_branches.len());
    ensure_ev_lens(model, ev);
    ev.obj_raw = 0.0; ev.grad_f.fill(0.0); ev.c_e.fill(0.0);
    let jcur = fill_bus_gen_header(model, x, ev, inv_sf, true);
    let je_br = &mut ev.je_triplets[jcur..jcur + nbr * 16];
    let use_par = allow_parallel && nbr >= 4096 && rayon::current_num_threads() > 1;
    if use_par {
        let (act, brs) = (&model.active_branches, &model.net.branches);
        ev.branch_evals.par_chunks_mut(1024).zip(je_br.par_chunks_mut(1024 * 16)).enumerate().for_each(|(blk, (bc, jc))| {
            let base = blk * 1024;
            for k in 0..bc.len() {
                let br = &brs[act[base + k]]; let (i, j) = (br.from_idx, br.to_idx);
                let bg = branch_flows_and_grads(br, x[nb + i], x[nb + j], x[i], x[j]);
                bc[k] = bg; write_branch_je(&mut jc[k * 16..(k + 1) * 16], i, j, nb, &bg);
            }
        });
    } else {
        for (pos, &e) in model.active_branches.iter().enumerate() {
            let br = &model.net.branches[e]; let (i, j) = (br.from_idx, br.to_idx);
            let bg = branch_flows_and_grads(br, x[nb + i], x[nb + j], x[i], x[j]);
            ev.branch_evals[pos] = bg; write_branch_je(&mut je_br[pos * 16..(pos + 1) * 16], i, j, nb, &bg);
        }
    }
    for (pos, &e) in model.active_branches.iter().enumerate() {
        let br = &model.net.branches[e]; let (i, j, fl) = (br.from_idx, br.to_idx, ev.branch_evals[pos].flow);
        ev.c_e[i] -= fl.p_f; ev.c_e[nb + i] -= fl.q_f; ev.c_e[j] -= fl.p_t; ev.c_e[nb + j] -= fl.q_t;
    }
    fill_ji_rec(model, x, &ev.branch_evals, 0, model.mi, &mut ev.c_i, &mut ev.ji_triplets, use_par, true);
    ev.obj_scaled = ev.obj_raw * inv_sf;
}

/// Accepted-step zero-`sin_cos` NLP upgrade reusing cached `(flows, sin_d, cos_d, c_e, c_i, obj)` from `EvalBuf` (`#16`).
pub fn evaluate_nlp_from_evalbuf_into(model: &AcOpfModel<'_>, x: &[f64], buf: &EvalBuf, ev: &mut NlpEval) {
    let (nb, inv_sf, nbr) = (model.nb, 1.0 / model.obj_scale, model.active_branches.len());
    ensure_ev_lens(model, ev);
    ev.obj_raw = buf.obj_raw; ev.obj_scaled = buf.obj_scaled;
    ev.c_e.copy_from_slice(&buf.c_e); ev.c_i.copy_from_slice(&buf.c_i);
    ev.grad_f.fill(0.0);
    let jcur = fill_bus_gen_header(model, x, ev, inv_sf, false);
    let je_br = &mut ev.je_triplets[jcur..jcur + nbr * 16];
    let use_par = nbr >= 4096 && rayon::current_num_threads() > 1;
    if use_par {
        let (act, brs) = (&model.active_branches, &model.net.branches);
        ev.branch_evals.par_chunks_mut(1024).zip(je_br.par_chunks_mut(1024 * 16)).enumerate().for_each(|(blk, (bc, jc))| {
            let base = blk * 1024;
            for k in 0..bc.len() {
                let p = base + k; let br = &brs[act[p]]; let (i, j) = (br.from_idx, br.to_idx);
                let bg = branch_grads_from_flow_sc(br, x[nb + i], x[nb + j], buf.flows[p], buf.sin_d[p], buf.cos_d[p]);
                bc[k] = bg; write_branch_je(&mut jc[k * 16..(k + 1) * 16], i, j, nb, &bg);
            }
        });
    } else {
        for (pos, &e) in model.active_branches.iter().enumerate() {
            let br = &model.net.branches[e]; let (i, j) = (br.from_idx, br.to_idx);
            let bg = branch_grads_from_flow_sc(br, x[nb + i], x[nb + j], buf.flows[pos], buf.sin_d[pos], buf.cos_d[pos]);
            ev.branch_evals[pos] = bg; write_branch_je(&mut je_br[pos * 16..(pos + 1) * 16], i, j, nb, &bg);
        }
    }
    fill_ji_rec(model, x, &ev.branch_evals, 0, model.mi, &mut ev.c_i, &mut ev.ji_triplets, use_par, false);
}

fn ensure_ev_lens(model: &AcOpfModel<'_>, ev: &mut NlpEval) {
    let (je_len, ji_len, nbr) = (model.je_branch_offset + model.active_branches.len() * 16, *model.ji_ptr.last().unwrap_or(&0), model.active_branches.len());
    if ev.je_triplets.len() != je_len { ev.je_triplets.resize(je_len, (0, 0, 0.0)); }
    if ev.ji_triplets.len() != ji_len { ev.ji_triplets.resize(ji_len, (0, 0, 0.0)); }
    if ev.branch_evals.len() != nbr { ev.branch_evals.resize(nbr, BranchGrads::default()); }
}

fn fill_bus_gen_header(model: &AcOpfModel<'_>, x: &[f64], ev: &mut NlpEval, inv_sf: f64, write_vals: bool) -> usize {
    let (nb, ng, mut cur) = (model.nb, model.active_gens.len(), 0usize);
    for (i, bus) in model.net.buses.iter().enumerate() {
        let vi = x[nb + i];
        if write_vals { ev.c_e[i] = -bus.pd - bus.gs * vi * vi; ev.c_e[nb + i] = -bus.qd + bus.bs * vi * vi; }
        if bus.gs != 0.0 { ev.je_triplets[cur] = (i, nb + i, -2.0 * bus.gs * vi); cur += 1; }
        if bus.bs != 0.0 { ev.je_triplets[cur] = (nb + i, nb + i, 2.0 * bus.bs * vi); cur += 1; }
    }
    if write_vals { ev.c_e[2 * nb] = x[model.net.ref_bus_idx]; }
    ev.je_triplets[cur] = (2 * nb, model.net.ref_bus_idx, 1.0); cur += 1;
    for (k, &gi) in model.active_gens.iter().enumerate() {
        let g = &model.net.generators[gi]; let (pg, qg) = (x[2 * nb + k], x[2 * nb + ng + k]);
        if write_vals { ev.obj_raw += g.c2_pu * pg * pg + g.c1_pu * pg + g.c0; ev.c_e[g.bus_idx] += pg; ev.c_e[nb + g.bus_idx] += qg; }
        ev.grad_f[2 * nb + k] = (2.0 * g.c2_pu * pg + g.c1_pu) * inv_sf;
        ev.je_triplets[cur] = (g.bus_idx, 2 * nb + k, 1.0); cur += 1;
        ev.je_triplets[cur] = (nb + g.bus_idx, 2 * nb + ng + k, 1.0); cur += 1;
    }
    cur
}

#[inline]
fn write_branch_je(dst: &mut [(usize, usize, f64)], i: usize, j: usize, nb: usize, bg: &BranchGrads) {
    dst[0] = (i, i, -bg.dpf_dti); dst[1] = (i, j, -bg.dpf_dtj); dst[2] = (i, nb + i, -bg.dpf_dvi); dst[3] = (i, nb + j, -bg.dpf_dvj);
    dst[4] = (nb + i, i, -bg.dqf_dti); dst[5] = (nb + i, j, -bg.dqf_dtj); dst[6] = (nb + i, nb + i, -bg.dqf_dvi); dst[7] = (nb + i, nb + j, -bg.dqf_dvj);
    dst[8] = (j, i, -bg.dpt_dti); dst[9] = (j, j, -bg.dpt_dtj); dst[10] = (j, nb + i, -bg.dpt_dvi); dst[11] = (j, nb + j, -bg.dpt_dvj);
    dst[12] = (nb + j, i, -bg.dqt_dti); dst[13] = (nb + j, j, -bg.dqt_dtj); dst[14] = (nb + j, nb + i, -bg.dqt_dvi); dst[15] = (nb + j, nb + j, -bg.dqt_dvj);
}
