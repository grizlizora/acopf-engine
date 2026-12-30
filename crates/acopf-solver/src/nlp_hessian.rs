use crate::nlp_model::{AcOpfModel, IneqKind};
use acopf_core::{branch_flows_and_grads, BranchGrads};
use acopf_linalg::TripletBuilder;
use rayon::prelude::*;

/// Accumulator abstraction enabling zero-alloc direct CSC scatter & parallel gather (`#06` / `#17`).
pub trait SymAcc {
    fn is_structural(&self) -> bool;
    fn add(&mut self, a: usize, b: usize, v: f64);
    fn skip_n(&mut self, _n: usize) {}
}

pub struct TripletAcc<'a> { pub tb: &'a mut TripletBuilder, pub structural: bool }
impl SymAcc for TripletAcc<'_> {
    #[inline] fn is_structural(&self) -> bool { self.structural }
    #[inline] fn add(&mut self, a: usize, b: usize, v: f64) { if self.structural { self.tb.add_structural(a, b, v); } else { self.tb.add(a, b, v); } }
}

/// Inverted CSR gather plan (`slot_ptr`, `slot_srcs`) enabling 0-ULP parallel KKT value assembly (`#17`).
#[derive(Debug, Clone, Default)]
pub struct KktScatterPlan { pub pat_hash: u64, pub nnz: usize, pub n_srcs: usize, pub split_pos: usize, pub slot_ptr: Vec<u32>, pub slot_srcs: Vec<u32>, pub raw_vals: Vec<f64> }
impl KktScatterPlan {
    pub fn build(slots: &[u32], nnz: usize, n_kkt: usize, pat_hash: u64) -> Self {
        let n_srcs = slots.len().saturating_sub(n_kkt);
        let (mut counts, mut slot_ptr) = (vec![0u32; nnz], vec![0u32; nnz + 1]);
        for &s in &slots[..n_srcs] { counts[s as usize] += 1; }
        for s in 0..nnz { slot_ptr[s + 1] = slot_ptr[s] + counts[s]; }
        let (mut slot_srcs, mut cur) = (vec![0u32; n_srcs], slot_ptr[..nnz].to_vec());
        for (src, &s) in slots[..n_srcs].iter().enumerate() { let d = cur[s as usize] as usize; slot_srcs[d] = src as u32; cur[s as usize] += 1; }
        Self { pat_hash, nnz, n_srcs, split_pos: 0, slot_ptr, slot_srcs, raw_vals: vec![0.0; n_srcs] }
    }
    pub fn gather_into(&self, csc_vals: &mut [f64]) {
        let (ptr, srcs, raw, chunk) = (&self.slot_ptr, &self.slot_srcs, &self.raw_vals, (self.nnz / (4 * rayon::current_num_threads().max(1))).max(4096));
        csc_vals[..self.nnz].par_chunks_mut(chunk).enumerate().for_each(|(blk, out)| {
            let base = blk * chunk;
            for (k, dst) in out.iter_mut().enumerate() { let (s, mut sum) = (base + k, 0.0); for p in ptr[s] as usize..ptr[s + 1] as usize { sum += raw[srcs[p] as usize]; } *dst = sum; }
        });
    }
}
#[derive(Debug, Clone, Default)]
pub struct HessianScratch { pub lam_th_f: Vec<f64>, pub lam_th_t: Vec<f64>, pub branch_hess: Vec<[f64; 6]>, pub scatter_plan: KktScatterPlan }
impl HessianScratch {
    pub fn reset(&mut self, n: usize) { if self.lam_th_f.len() != n { self.lam_th_f.resize(n, 0.0); self.lam_th_t.resize(n, 0.0); } else { self.lam_th_f.fill(0.0); self.lam_th_t.fill(0.0); } }
}
pub fn accumulate_lagrangian_hessian(model: &AcOpfModel<'_>, x: &[f64], lam_e: &[f64], lam_i: &[f64], tb: &mut TripletBuilder) {
    let nb = model.nb;
    let bgs: Vec<BranchGrads> = model.active_branches.iter().map(|&e| {
        let br = &model.net.branches[e];
        branch_flows_and_grads(br, x[nb + br.from_idx], x[nb + br.to_idx], x[br.from_idx], x[br.to_idx])
    }).collect();
    accumulate_lagrangian_hessian_cached(model, x, lam_e, lam_i, &bgs, &mut HessianScratch::default(), None, false, tb);
}
#[allow(clippy::too_many_arguments)]
pub fn accumulate_lagrangian_hessian_cached(model: &AcOpfModel<'_>, x: &[f64], lam_e: &[f64], lam_i: &[f64], branch_evals: &[BranchGrads], scratch: &mut HessianScratch, x_to_kkt: Option<&[Option<usize>]>, structural: bool, tb: &mut TripletBuilder) {
    accumulate_lagrangian_hessian_acc(model, x, lam_e, lam_i, branch_evals, scratch, x_to_kkt, &mut TripletAcc { tb, structural });
}
#[allow(clippy::too_many_arguments)]
pub fn accumulate_lagrangian_hessian_acc<A: SymAcc>(model: &AcOpfModel<'_>, x: &[f64], lam_e: &[f64], lam_i: &[f64], branch_evals: &[BranchGrads], scratch: &mut HessianScratch, x_to_kkt: Option<&[Option<usize>]>, acc: &mut A) {
    accumulate_lagrangian_hessian_mode(model, x, lam_e, lam_i, branch_evals, scratch, x_to_kkt, acc, true);
}
#[allow(clippy::too_many_arguments)]
pub fn accumulate_lagrangian_hessian_mode<A: SymAcc>(model: &AcOpfModel<'_>, x: &[f64], lam_e: &[f64], lam_i: &[f64], branch_evals: &[BranchGrads], scratch: &mut HessianScratch, x_to_kkt: Option<&[Option<usize>]>, acc: &mut A, allow_parallel: bool) {
    let (nb, inv_sf, st_mode) = (model.nb, 1.0 / model.obj_scale, acc.is_structural());
    let map = |idx: usize| -> Option<usize> { match x_to_kkt { Some(m) => m[idx], None => if model.is_fixed[idx] { None } else { Some(idx) } } };
    for (k, &gi) in model.active_gens.iter().enumerate() {
        let c2 = model.net.generators[gi].c2_pu * inv_sf;
        if let Some(ki) = map(2 * nb + k) { if st_mode || c2 != 0.0 { acc.add(ki, ki, 2.0 * c2); } else { acc.skip_n(1); } }
    }
    for (i, bus) in model.net.buses.iter().enumerate() {
        if let Some(ki) = map(nb + i) {
            let h_vv = -2.0 * lam_e[i] * bus.gs + 2.0 * lam_e[nb + i] * bus.bs;
            if st_mode || h_vv != 0.0 { acc.add(ki, ki, h_vv); } else { acc.skip_n(1); }
        }
    }
    let nbr = model.active_branches.len();
    scratch.reset(nbr);
    for (row, &kind) in model.ineqs.iter().enumerate() {
        let li = lam_i[row]; if li == 0.0 { continue; }
        match kind {
            IneqKind::ThermalFrom { active_pos, th_scale, .. } => scratch.lam_th_f[active_pos] += li * th_scale,
            IneqKind::ThermalTo { active_pos, th_scale, .. } => scratch.lam_th_t[active_pos] += li * th_scale,
            _ => {}
        }
    }
    let use_par = allow_parallel && nbr >= 4096 && rayon::current_num_threads() > 1;
    if use_par {
        if scratch.branch_hess.len() != nbr { scratch.branch_hess.resize(nbr, [0.0; 6]); }
        let (ltf, ltt) = (&scratch.lam_th_f, &scratch.lam_th_t);
        scratch.branch_hess.par_chunks_mut(1024).enumerate().for_each(|(blk, ch)| {
            let base = blk * 1024;
            for (k, out) in ch.iter_mut().enumerate() { let p = base + k; *out = branch_hess_entry(model, x, lam_e, &branch_evals[p], p, ltf[p], ltt[p]); }
        });
    }
    for (pos, &e) in model.active_branches.iter().enumerate() {
        let br = &model.net.branches[e];
        let (bg, lf, lt) = (&branch_evals[pos], scratch.lam_th_f[pos], scratch.lam_th_t[pos]);
        let bh = if use_par { scratch.branch_hess[pos] } else { branch_hess_entry(model, x, lam_e, bg, pos, lf, lt) };
        let kv = [map(br.from_idx), map(br.to_idx), map(nb + br.from_idx), map(nb + br.to_idx)];
        let pairs = { let c = kv.iter().filter(|x| x.is_some()).count(); c * (c + 1) / 2 };
        add_m(acc, kv[2], kv[2], bh[0]); add_m(acc, kv[3], kv[3], bh[1]); add_m(acc, kv[2], kv[3], bh[2]);
        add_m(acc, kv[0], kv[2], bh[3]); add_m(acc, kv[1], kv[2], -bh[3]);
        add_m(acc, kv[0], kv[3], bh[4]); add_m(acc, kv[1], kv[3], -bh[4]);
        add_m(acc, kv[0], kv[0], -bh[5]); add_m(acc, kv[1], kv[1], -bh[5]); add_m(acc, kv[0], kv[1], bh[5]);
        if lf != 0.0 || st_mode { add_outer2(acc, &kv, &[bg.dpf_dti, bg.dpf_dtj, bg.dpf_dvi, bg.dpf_dvj], &[bg.dqf_dti, bg.dqf_dtj, bg.dqf_dvi, bg.dqf_dvj], 2.0 * lf); } else { acc.skip_n(pairs); }
        if lt != 0.0 || st_mode { add_outer2(acc, &kv, &[bg.dpt_dti, bg.dpt_dtj, bg.dpt_dvi, bg.dpt_dvj], &[bg.dqt_dti, bg.dqt_dtj, bg.dqt_dvi, bg.dqt_dvj], 2.0 * lt); } else { acc.skip_n(pairs); }
    }
}

#[inline]
fn branch_hess_entry(model: &AcOpfModel<'_>, x: &[f64], lam_e: &[f64], bg: &BranchGrads, pos: usize, lf: f64, lt: f64) -> [f64; 6] {
    let br = &model.net.branches[model.active_branches[pos]];
    let (nb, i, j) = (model.nb, br.from_idx, br.to_idx);
    let (vi, vj, inv_t) = (x[nb + i], x[nb + j], 1.0 / br.tap);
    let (w_pf, w_qf) = (-lam_e[i] + 2.0 * lf * bg.flow.p_f, -lam_e[nb + i] + 2.0 * lf * bg.flow.q_f);
    let (w_pt, w_qt) = (-lam_e[j] + 2.0 * lt * bg.flow.p_t, -lam_e[nb + j] + 2.0 * lt * bg.flow.q_t);
    let (g, b, b_sh, s, c) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b, bg.sin_d, bg.cos_d);
    let c_cos = inv_t * (-(w_pf + w_pt) * g + (w_qf + w_qt) * b);
    let c_sin = inv_t * ((w_pt - w_pf) * b + (w_qt - w_qf) * g);
    let (psi, dpsi) = (c_cos * c + c_sin * s, -c_cos * s + c_sin * c);
    [2.0 * (w_pf * g - w_qf * b_sh) * inv_t * inv_t, 2.0 * (w_pt * g - w_qt * b_sh), psi, vj * dpsi, vi * dpsi, vi * vj * psi]
}
#[inline]
fn add_m<A: SymAcc>(acc: &mut A, a: Option<usize>, b: Option<usize>, v: f64) {
    if let (Some(ka), Some(kb)) = (a, b) { if acc.is_structural() || v != 0.0 { acc.add(ka, kb, v); } else { acc.skip_n(1); } }
}
fn add_outer2<A: SymAcc>(acc: &mut A, kv: &[Option<usize>; 4], g1: &[f64; 4], g2: &[f64; 4], sc: f64) {
    for a in 0..4 {
        let Some(ka) = kv[a] else { continue; };
        for b in a..4 {
            let Some(kb) = kv[b] else { continue; };
            let val = sc * (g1[a] * g1[b] + g2[a] * g2[b]);
            if acc.is_structural() || val != 0.0 { acc.add(ka, kb, val); } else { acc.skip_n(1); }
        }
    }
}
