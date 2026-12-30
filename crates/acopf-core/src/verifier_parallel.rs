use crate::branch_physics::branch_flows;
use crate::network::{BusType, GridNetwork};
use crate::physics_verifier::VerificationConfig;
use crate::solution::{AcOpfSolution, VerificationReport};
use crate::verifier_report::{check_thresholds, invalid_report};
use rayon::prelude::*;

pub const PAR_BUS_THRESHOLD: usize = 10_000;

#[inline]
pub fn should_verify_parallel(ne: usize) -> bool {
    let t = rayon::current_num_threads();
    t > 1 && ne >= 2048 * t.min(8)
}

#[derive(Clone, Copy)]
struct BrCheck {
    active: bool, invalid: bool, non_finite: bool,
    i: usize, j: usize, pf: f64, qf: f64, pt: f64, qt: f64, th_vio: f64, ang_vio: f64,
}

/// Bit-exact (`0` ULP drift vs `verify_solution_serial`) parallel GS-1 verifier (`#26`):
/// Evaluates all branch `sin_cos()` flows and bus shunts across cores via `rayon`, then scatters
/// and reduces in deterministic index order `0..ne` / `0..nb` for bit-identical `VerificationReport`.
pub fn verify_solution_parallel(net: &GridNetwork, sol: &AcOpfSolution, cfg: VerificationConfig) -> VerificationReport {
    let (nb, ng, ne) = (net.buses.len(), net.generators.len(), net.branches.len());
    let mut reasons = Vec::new();
    if nb == 0 || net.ref_bus_idx >= nb || !(net.base_mva > 0.0 && net.base_mva.is_finite()) { reasons.push("network has zero buses, invalid ref_bus_idx, or invalid base_mva".to_string()); return invalid_report(false, reasons); }
    if sol.vm.len() != nb || sol.va.len() != nb || sol.pg.len() != ng || sol.qg.len() != ng { reasons.push(format!("shape mismatch: buses={nb}, gens={ng}")); return invalid_report(true, reasons); }
    if [&sol.vm, &sol.va, &sol.pg, &sol.qg].iter().any(|v| v.par_iter().any(|x| !x.is_finite())) { reasons.push("solution contains NaN or Inf".to_string()); return invalid_report(true, reasons); }

    let (mut p_bal, mut q_bal) = (vec![0.0; nb], vec![0.0; nb]);
    let bus_bad: Vec<(usize, f64)> = p_bal.par_chunks_mut(2048).zip(q_bal.par_chunks_mut(2048)).enumerate().map(|(blk, (pc, qc))| {
        let (base, mut bad_idx, mut mv) = (blk * 2048, usize::MAX, 0.0f64);
        for k in 0..pc.len() {
            let (i, bus) = (base + k, &net.buses[base + k]);
            if ![bus.pd, bus.qd, bus.gs, bus.bs, bus.vmin, bus.vmax].iter().all(|x| x.is_finite()) { if bad_idx == usize::MAX { bad_idx = i; } continue; }
            let v = sol.vm[i];
            pc[k] = -bus.pd - bus.gs * v * v; qc[k] = -bus.qd + bus.bs * v * v;
            mv = mv.max((bus.vmin - v).max(0.0)).max((v - bus.vmax).max(0.0));
        }
        (bad_idx, mv)
    }).collect();
    let mut max_vm_vio = 0.0f64;
    for (bad, mv) in bus_bad {
        if bad != usize::MAX { reasons.push(format!("bus {} has non-finite parameter", net.buses[bad].id)); return invalid_report(true, reasons); }
        max_vm_vio = max_vm_vio.max(mv);
    }

    let (mut max_pg_vio, mut max_qg_vio, mut total_cost) = (0.0f64, 0.0f64, 0.0f64);
    for (g, gen) in net.generators.iter().enumerate() {
        if gen.bus_idx >= nb || ![gen.pmin, gen.pmax, gen.qmin, gen.qmax, gen.c2_pu, gen.c1_pu, gen.c0].iter().all(|x| x.is_finite()) {
            reasons.push(format!("generator {g} has invalid bus_idx or non-finite parameter"));
            return invalid_report(true, reasons);
        }
        if !gen.status {
            max_pg_vio = max_pg_vio.max(sol.pg[g].abs());
            max_qg_vio = max_qg_vio.max(sol.qg[g].abs());
            if sol.pg[g].abs() > cfg.tol_bounds || sol.qg[g].abs() > cfg.tol_bounds {
                reasons.push(format!("inactive generator {g} has nonzero dispatch"));
            }
            continue;
        }
        let (pg, qg) = (sol.pg[g], sol.qg[g]);
        p_bal[gen.bus_idx] += pg; q_bal[gen.bus_idx] += qg;
        max_pg_vio = max_pg_vio.max((gen.pmin - pg).max(0.0)).max((pg - gen.pmax).max(0.0));
        max_qg_vio = max_qg_vio.max((gen.qmin - qg).max(0.0)).max((qg - gen.qmax).max(0.0));
        total_cost += gen.c2_pu * pg * pg + gen.c1_pu * pg + gen.c0;
    }

    let (mut max_th_vio, mut max_ang_vio, mut worst_br) = (0.0f64, 0.0f64, None);
    let zero_bc = BrCheck { active: false, invalid: false, non_finite: false, i: 0, j: 0, pf: 0.0, qf: 0.0, pt: 0.0, qt: 0.0, th_vio: 0.0, ang_vio: 0.0 };
    const SUPER_BATCH: usize = 65_536;
    let mut br_buf = vec![zero_bc; ne.min(SUPER_BATCH)];
    for batch_start in (0..ne).step_by(SUPER_BATCH) {
        let len = (ne - batch_start).min(SUPER_BATCH);
        br_buf[..len].par_chunks_mut(4096).enumerate().for_each(|(blk, ch)| {
            let base = batch_start + blk * 4096;
            for (k, out) in ch.iter_mut().enumerate() {
                let br = &net.branches[base + k];
                if !br.status { *out = zero_bc; continue; }
                let (i, j) = (br.from_idx, br.to_idx);
                if i >= nb || j >= nb || br.tap <= 1e-12 || ![br.r, br.x, br.b, br.g_ser, br.b_ser, br.tap, br.shift_rad, br.rate_a, br.angmin_rad, br.angmax_rad].iter().all(|x| x.is_finite()) {
                    *out = BrCheck { active: true, invalid: true, i, j, ..zero_bc }; continue;
                }
                let fl = branch_flows(br, sol.vm[i], sol.vm[j], sol.va[i], sol.va[j]);
                if ![fl.p_f, fl.q_f, fl.p_t, fl.q_t].iter().all(|x| x.is_finite()) {
                    *out = BrCheck { active: true, non_finite: true, i, j, ..zero_bc }; continue;
                }
                let th_vio = if br.rate_a > 0.0 { (fl.p_f.hypot(fl.q_f) - br.rate_a).max(fl.p_t.hypot(fl.q_t) - br.rate_a).max(0.0) } else { 0.0 };
                let dtheta = sol.va[i] - sol.va[j];
                let ang_vio = (br.angmin_rad - dtheta).max(0.0).max((dtheta - br.angmax_rad).max(0.0));
                *out = BrCheck { active: true, invalid: false, non_finite: false, i, j, pf: fl.p_f, qf: fl.q_f, pt: fl.p_t, qt: fl.q_t, th_vio, ang_vio };
            }
        });
        for (loc, bc) in br_buf[..len].iter().enumerate() {
            if !bc.active { continue; }
            let e = batch_start + loc;
            if bc.invalid { reasons.push(format!("branch {e} has invalid endpoints, zero tap, or non-finite parameter")); return invalid_report(true, reasons); }
            if bc.non_finite { reasons.push(format!("branch {e} produced non-finite flow")); return invalid_report(true, reasons); }
            p_bal[bc.i] -= bc.pf; q_bal[bc.i] -= bc.qf; p_bal[bc.j] -= bc.pt; q_bal[bc.j] -= bc.qt;
            if bc.th_vio > max_th_vio { max_th_vio = bc.th_vio; worst_br = Some(e); }
            max_ang_vio = max_ang_vio.max(bc.ang_vio);
        }
    }
    if !total_cost.is_finite() || p_bal.iter().chain(&q_bal).any(|x| !x.is_finite()) {
        reasons.push("power balance or total cost became non-finite".to_string());
        return invalid_report(true, reasons);
    }
    let (mut max_p, mut sum_p, mut max_q, mut sum_q) = (0.0f64, 0.0, 0.0f64, 0.0);
    let (mut worst_pq, mut worst_bus) = (-1.0f64, net.buses[0].id);
    for (i, bus) in net.buses.iter().enumerate() {
        let (ap, aq) = (p_bal[i].abs(), q_bal[i].abs());
        sum_p += ap; sum_q += aq; max_p = max_p.max(ap); max_q = max_q.max(aq);
        let pq = ap.max(aq);
        if pq > worst_pq { worst_pq = pq; worst_bus = bus.id; }
    }
    let ref_vio = net.buses.iter().enumerate()
        .filter(|&(i, b)| i == net.ref_bus_idx || b.bus_type == BusType::Ref)
        .map(|(i, _)| sol.va[i].abs()).fold(0.0f64, f64::max);
    check_thresholds(&mut reasons, cfg, max_p, max_q, max_vm_vio, max_pg_vio, max_qg_vio, max_th_vio, max_ang_vio, ref_vio);
    VerificationReport {
        feasible: reasons.is_empty(), has_nan_or_inf: false,
        max_p_mismatch: max_p, mean_p_mismatch: sum_p / (nb as f64),
        max_q_mismatch: max_q, mean_q_mismatch: sum_q / (nb as f64),
        max_vm_violation: max_vm_vio, max_pg_violation: max_pg_vio, max_qg_violation: max_qg_vio,
        max_thermal_violation: max_th_vio, max_angle_violation: max_ang_vio,
        ref_angle_violation: ref_vio, total_cost, worst_bus_id: worst_bus,
        worst_branch_idx: worst_br, failure_reasons: reasons,
    }
}
