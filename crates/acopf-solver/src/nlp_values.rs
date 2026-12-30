use crate::nlp_model::{AcOpfModel, IneqKind};
use acopf_core::{branch_flows_sc, BranchFlow};
use rayon::prelude::*;

/// Zero-allocation buffer for values-only line-search evaluations caching `(flows, sin_d, cos_d)` (`#16`).
#[derive(Debug, Clone)]
pub struct EvalBuf {
    pub obj_raw: f64,
    pub obj_scaled: f64,
    pub c_e: Vec<f64>,
    pub c_i: Vec<f64>,
    pub flows: Vec<BranchFlow>,
    pub sin_d: Vec<f64>,
    pub cos_d: Vec<f64>,
    pub x_trial: Vec<f64>,
    pub s_trial: Vec<f64>,
    pub r_i_buf: Vec<f64>,
    pub valid_for_accept: bool,
}

impl EvalBuf {
    pub fn new(model: &AcOpfModel<'_>) -> Self {
        let nbr = model.active_branches.len();
        Self {
            obj_raw: 0.0, obj_scaled: 0.0,
            c_e: vec![0.0; model.me], c_i: vec![0.0; model.mi],
            flows: vec![BranchFlow::default(); nbr],
            sin_d: vec![0.0; nbr], cos_d: vec![0.0; nbr],
            x_trial: vec![0.0; model.nx], s_trial: vec![0.0; model.mi],
            r_i_buf: vec![0.0; model.mi], valid_for_accept: false,
        }
    }
}

/// Evaluates objective and `(c_e, c_i)` at `buf.x_trial` (0 Jacobian triplets, 0 allocs).
pub fn evaluate_trial_values(model: &AcOpfModel<'_>, buf: &mut EvalBuf) {
    let x = std::mem::take(&mut buf.x_trial);
    evaluate_values_only(model, &x, buf);
    buf.x_trial = x;
}

/// Evaluates objective and `(c_e, c_i)` without Jacobian triplets; parallel branch physics for `nbr >= 4096` (`#16`).
pub fn evaluate_values_only(model: &AcOpfModel<'_>, x: &[f64], buf: &mut EvalBuf) {
    evaluate_values_only_mode(model, x, buf, true);
}

pub fn evaluate_values_only_mode(model: &AcOpfModel<'_>, x: &[f64], buf: &mut EvalBuf, allow_parallel: bool) {
    let (nb, ng, inv_sf) = (model.nb, model.active_gens.len(), 1.0 / model.obj_scale);
    let nbr = model.active_branches.len();
    buf.obj_raw = 0.0;
    buf.c_e.fill(0.0);
    buf.c_i.fill(0.0);
    if buf.flows.len() != nbr { buf.flows.resize(nbr, BranchFlow::default()); buf.sin_d.resize(nbr, 0.0); buf.cos_d.resize(nbr, 0.0); }

    for (i, bus) in model.net.buses.iter().enumerate() {
        let vi = x[nb + i];
        buf.c_e[i] = -bus.pd - bus.gs * vi * vi;
        buf.c_e[nb + i] = -bus.qd + bus.bs * vi * vi;
    }
    buf.c_e[2 * nb] = x[model.net.ref_bus_idx];

    for (k, &gi) in model.active_gens.iter().enumerate() {
        let g = &model.net.generators[gi];
        let pg = x[2 * nb + k];
        buf.obj_raw += g.c2_pu * pg * pg + g.c1_pu * pg + g.c0;
        buf.c_e[g.bus_idx] += pg;
        buf.c_e[nb + g.bus_idx] += x[2 * nb + ng + k];
    }

    if allow_parallel && nbr >= 4096 && rayon::current_num_threads() > 1 {
        let (act, brs) = (&model.active_branches, &model.net.branches);
        let chunk = (nbr / (4 * rayon::current_num_threads())).max(512);
        buf.flows.par_chunks_mut(chunk).zip(buf.sin_d.par_chunks_mut(chunk)).zip(buf.cos_d.par_chunks_mut(chunk)).enumerate().for_each(|(blk, ((fc, sc), cc))| {
            let base = blk * chunk;
            for k in 0..fc.len() {
                let br = &brs[act[base + k]];
                let (i, j) = (br.from_idx, br.to_idx);
                let (fl, s, c) = branch_flows_sc(br, x[nb + i], x[nb + j], x[i], x[j]);
                fc[k] = fl; sc[k] = s; cc[k] = c;
            }
        });
    } else {
        for (pos, &e) in model.active_branches.iter().enumerate() {
            let br = &model.net.branches[e];
            let (i, j) = (br.from_idx, br.to_idx);
            let (fl, s, c) = branch_flows_sc(br, x[nb + i], x[nb + j], x[i], x[j]);
            buf.flows[pos] = fl; buf.sin_d[pos] = s; buf.cos_d[pos] = c;
        }
    }

    for (pos, &e) in model.active_branches.iter().enumerate() {
        let br = &model.net.branches[e];
        let (i, j, fl) = (br.from_idx, br.to_idx, buf.flows[pos]);
        buf.c_e[i] -= fl.p_f; buf.c_e[nb + i] -= fl.q_f;
        buf.c_e[j] -= fl.p_t; buf.c_e[nb + j] -= fl.q_t;
    }

    for (row, &kind) in model.ineqs.iter().enumerate() {
        match kind {
            IneqKind::ThermalFrom { active_pos, th_scale, th_rhs, .. } => {
                let fl = buf.flows[active_pos];
                buf.c_i[row] = (fl.p_f * fl.p_f + fl.q_f * fl.q_f) * th_scale - th_rhs;
            }
            IneqKind::ThermalTo { active_pos, th_scale, th_rhs, .. } => {
                let fl = buf.flows[active_pos];
                buf.c_i[row] = (fl.p_t * fl.p_t + fl.q_t * fl.q_t) * th_scale - th_rhs;
            }
            IneqKind::AngleUpper { branch_idx, limit } => {
                let br = &model.net.branches[branch_idx];
                buf.c_i[row] = (x[br.from_idx] - x[br.to_idx]) - limit;
            }
            IneqKind::AngleLower { branch_idx, limit } => {
                let br = &model.net.branches[branch_idx];
                buf.c_i[row] = limit - (x[br.from_idx] - x[br.to_idx]);
            }
        }
    }
    buf.obj_scaled = buf.obj_raw * inv_sf;
}
