use crate::kkt_condense::KktCondenseMap;
use crate::nlp_eval::NlpEval;
use crate::nlp_hessian::{accumulate_lagrangian_hessian_acc, HessianScratch, KktScatterPlan, SymAcc};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::SymCscMatrix;

/// Zero-allocation direct CSC slot scatter accumulator (`#06`).
pub struct DirectScatterAcc<'a> { pub values: &'a mut [f64], pub slots: &'a [u32], pub cur: usize }
impl SymAcc for DirectScatterAcc<'_> {
    #[inline] fn is_structural(&self) -> bool { false }
    #[inline] fn add(&mut self, _a: usize, _b: usize, v: f64) { let s = self.slots[self.cur] as usize; self.cur += 1; self.values[s] += v; }
    #[inline] fn skip_n(&mut self, n: usize) { self.cur += n; }
}

/// Flat-slot write accumulator feeding `KktScatterPlan::gather_into` (`#17`, 0 ULP drift).
struct FlatWriteAcc<'a> { raw: &'a mut [f64], cur: usize }
impl SymAcc for FlatWriteAcc<'_> {
    #[inline] fn is_structural(&self) -> bool { false }
    #[inline] fn add(&mut self, _a: usize, _b: usize, v: f64) { self.raw[self.cur] = v; self.cur += 1; }
    #[inline] fn skip_n(&mut self, n: usize) { self.raw[self.cur..self.cur + n].fill(0.0); self.cur += n; }
}

pub fn update_condense_map_in_place(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, map: &mut KktCondenseMap, ineq_condensed: &mut Vec<bool>, exp_ineqs: &mut Vec<usize>) -> bool {
    update_condense_map_scaled(model, st, ev, &[], map, ineq_condensed, exp_ineqs)
}
#[allow(clippy::too_many_arguments)]
pub fn update_condense_map_scaled(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, raw_diag: &[f64], map: &mut KktCondenseMap, ineq_condensed: &mut Vec<bool>, exp_ineqs: &mut Vec<usize>) -> bool {
    let (nx, me, mi) = (model.nx, model.me, model.mi);
    let mut pat_changed = map.x_to_kkt.len() != nx || ineq_condensed.len() != mi;
    if map.x_to_kkt.len() != nx {
        map.x_to_kkt.clear(); map.x_to_kkt.resize(nx, None); map.free_to_x.clear(); map.fixed_x.clear();
        for i in 0..nx { if !model.is_fixed[i] { map.x_to_kkt[i] = Some(map.free_to_x.len()); map.free_to_x.push(i); } else { map.fixed_x.push(i); } }
        map.nx_free = map.free_to_x.len();
    }
    if map.ji_ptr.len() != model.ji_ptr.len() { map.ji_ptr.clone_from(&model.ji_ptr); }
    if ineq_condensed.len() != mi { ineq_condensed.clear(); ineq_condensed.resize(mi, true); exp_ineqs.clear(); pat_changed = true; }
    if map.sigma_i.len() != mi { map.sigma_i.resize(mi, 0.0); }
    let stiff_ratio = 1.0 / f64::EPSILON.powf(0.625);
    for r in 0..mi {
        let (lo, hi) = (map.ji_ptr[r], map.ji_ptr[r + 1]);
        let (row_nnz, sig) = (hi - lo, st.lam_i[r] / st.s_i[r].max(1e-15));
        map.sigma_i[r] = sig;
        if ineq_condensed[r] {
            let (mut j_sq, mut h_max) = (0.0f64, 1.0f64);
            for &(_, c, v) in &ev.ji_triplets[lo..hi] {
                j_sq += v * v;
                h_max = h_max.max(map.x_to_kkt[c].and_then(|kc| raw_diag.get(kc)).copied().unwrap_or(0.0).abs());
            }
            if raw_diag.is_empty() { h_max = h_max.max(j_sq); }
            if row_nnz > 4 || sig > 1e8 || (sig > 1e6 && sig * j_sq > stiff_ratio * h_max) {
                ineq_condensed[r] = false; exp_ineqs.push(r); pat_changed = true;
            }
        }
    }
    map.n_kkt = map.nx_free + me + exp_ineqs.len();
    if pat_changed || map.exp_ineqs.len() != exp_ineqs.len() { map.exp_ineqs.clear(); map.exp_ineqs.extend_from_slice(exp_ineqs); pat_changed = true; }
    pat_changed
}

/// Direct zero-alloc scatter / parallel CSR gather of condensed KKT into `csc.values` (`#06` / `#17`, bit-exact).
#[allow(clippy::too_many_arguments)]
pub fn scatter_condensed_kkt_into(
    model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval,
    map: &KktCondenseMap, ineq_condensed: &[bool], scratch: &mut HessianScratch,
    csc: &mut SymCscMatrix, slots: &[u32],
) -> bool {
    if csc.n != map.n_kkt || slots.is_empty() { return false; }
    let n_srcs = slots.len().saturating_sub(csc.n);
    if csc.values.len() >= 65_536 && rayon::current_num_threads() > 1 {
        if scratch.scatter_plan.pat_hash != csc.pattern_hash || scratch.scatter_plan.nnz != csc.values.len() || scratch.scatter_plan.n_srcs != n_srcs {
            scratch.scatter_plan = KktScatterPlan::build(slots, csc.values.len(), csc.n, csc.pattern_hash);
        }
        let mut plan = std::mem::take(&mut scratch.scatter_plan);
        let ok = if plan.split_pos > 0 && plan.split_pos <= plan.raw_vals.len() {
            let (r0, r1) = plan.raw_vals.split_at_mut(plan.split_pos);
            let (mut a0, mut a1) = (FlatWriteAcc { raw: r0, cur: 0 }, FlatWriteAcc { raw: r1, cur: 0 });
            rayon::join(
                || emit_hess_and_diag(model, st, ev, map, scratch, &mut a0),
                || emit_jac_and_ineq(model, st, ev, map, ineq_condensed, &mut a1),
            );
            a0.cur == plan.split_pos && a0.cur + a1.cur + csc.n == slots.len()
        } else {
            let mut acc = FlatWriteAcc { raw: &mut plan.raw_vals, cur: 0 };
            emit_hess_and_diag(model, st, ev, map, scratch, &mut acc);
            plan.split_pos = acc.cur;
            emit_jac_and_ineq(model, st, ev, map, ineq_condensed, &mut acc);
            acc.cur + csc.n == slots.len()
        };
        if ok { plan.gather_into(&mut csc.values); }
        scratch.scatter_plan = plan;
        return ok;
    }
    csc.values.fill(0.0);
    let mut acc = DirectScatterAcc { values: &mut csc.values, slots, cur: 0 };
    emit_hess_and_diag(model, st, ev, map, scratch, &mut acc);
    emit_jac_and_ineq(model, st, ev, map, ineq_condensed, &mut acc);
    acc.cur + csc.n == slots.len()
}

#[allow(clippy::too_many_arguments)]
fn emit_hess_and_diag<A: SymAcc>(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, map: &KktCondenseMap, scratch: &mut HessianScratch, acc: &mut A) {
    accumulate_lagrangian_hessian_acc(model, &st.x, &st.lam_e, &st.lam_i, &ev.branch_evals, scratch, Some(&map.x_to_kkt), acc);
    for (kf, &i) in map.free_to_x.iter().enumerate() {
        let mut sig = 0.0;
        if model.has_lb[i] { sig += st.z_l[i] / (st.x[i] - model.lb[i]).max(1e-15); }
        if model.has_ub[i] { sig += st.z_u[i] / (model.ub[i] - st.x[i]).max(1e-15); }
        acc.add(kf, kf, sig);
    }
}
fn emit_jac_and_ineq<A: SymAcc>(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval, map: &KktCondenseMap, ineq_condensed: &[bool], acc: &mut A) {
    let (nx_free, me, mi) = (map.nx_free, model.me, model.mi);
    for &(r, c, v) in &ev.je_triplets { if let Some(kc) = map.x_to_kkt[c] { acc.add(kc, nx_free + r, v); } }
    for r in 0..mi {
        if !ineq_condensed[r] { continue; }
        let (lo, hi, sig) = (map.ji_ptr[r], map.ji_ptr[r + 1], map.sigma_i[r]);
        for a in lo..hi {
            let Some(ka) = map.x_to_kkt[ev.ji_triplets[a].1] else { continue; };
            let va = ev.ji_triplets[a].2;
            for b in a..hi {
                let Some(kb) = map.x_to_kkt[ev.ji_triplets[b].1] else { continue; };
                acc.add(ka, kb, sig * va * ev.ji_triplets[b].2);
            }
        }
    }
    for (exp_pos, &r) in map.exp_ineqs.iter().enumerate() {
        let row_kkt = nx_free + me + exp_pos;
        for p in map.ji_ptr[r]..map.ji_ptr[r + 1] { if let Some(kc) = map.x_to_kkt[ev.ji_triplets[p].1] { acc.add(kc, row_kkt, ev.ji_triplets[p].2); } }
        acc.add(row_kkt, row_kkt, -(st.s_i[r] / st.lam_i[r].max(1e-15)).max(1e-14));
    }
}
