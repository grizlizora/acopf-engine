use crate::branch_physics::branch_flows;
use crate::network::{BusType, GridNetwork};
use crate::solution::{AcOpfSolution, VerificationReport};
use crate::verifier_report::{check_thresholds, invalid_report};

#[derive(Debug, Clone, Copy)]
pub struct VerificationConfig {
    pub tol_power: f64,
    pub tol_bounds: f64,
    pub tol_thermal: f64,
    pub tol_angle: f64,
}

impl Default for VerificationConfig {
    fn default() -> Self {
        Self { tol_power: 1e-8, tol_bounds: 1e-7, tol_thermal: 1e-7, tol_angle: 1e-7 }
    }
}

/// Standalone solver-agnostic GS-1 exact Kirchhoff AC-OPF physical verifier.
/// Dispatches bit-exact (`0` ULP drift) parallel verification for `nb >= PAR_BUS_THRESHOLD`.
pub fn verify_solution(net: &GridNetwork, sol: &AcOpfSolution, cfg: VerificationConfig) -> VerificationReport {
    verify_solution_mode(net, sol, cfg, crate::verifier_parallel::should_verify_parallel(net.branches.len()))
}
pub fn verify_solution_mode(net: &GridNetwork, sol: &AcOpfSolution, cfg: VerificationConfig, parallel: bool) -> VerificationReport {
    if parallel { crate::verifier_parallel::verify_solution_parallel(net, sol, cfg) } else { verify_solution_serial(net, sol, cfg) }
}
pub fn verify_solution_serial(net: &GridNetwork, sol: &AcOpfSolution, cfg: VerificationConfig) -> VerificationReport {
    let (nb, ng) = (net.buses.len(), net.generators.len());
    let mut reasons = Vec::new();
    if nb == 0 || net.ref_bus_idx >= nb || !(net.base_mva > 0.0 && net.base_mva.is_finite()) {
        reasons.push("network has zero buses, invalid ref_bus_idx, or invalid base_mva".to_string());
        return invalid_report(false, reasons);
    }
    if sol.vm.len() != nb || sol.va.len() != nb || sol.pg.len() != ng || sol.qg.len() != ng {
        reasons.push(format!("shape mismatch: buses={nb}, gens={ng}"));
        return invalid_report(true, reasons);
    }
    let non_finite = [&sol.vm, &sol.va, &sol.pg, &sol.qg]
        .iter()
        .any(|v| v.iter().any(|x| !x.is_finite()));
    if non_finite {
        reasons.push("solution contains NaN or Inf".to_string());
        return invalid_report(true, reasons);
    }

    let (mut p_bal, mut q_bal, mut max_vm_vio) = (vec![0.0; nb], vec![0.0; nb], 0.0f64);
    for (i, bus) in net.buses.iter().enumerate() {
        if ![bus.pd, bus.qd, bus.gs, bus.bs, bus.vmin, bus.vmax].iter().all(|x| x.is_finite()) {
            reasons.push(format!("bus {} has non-finite parameter", bus.id));
            return invalid_report(true, reasons);
        }
        let v = sol.vm[i];
        p_bal[i] = -bus.pd - bus.gs * v * v;
        q_bal[i] = -bus.qd + bus.bs * v * v;
        max_vm_vio = max_vm_vio.max((bus.vmin - v).max(0.0)).max((v - bus.vmax).max(0.0));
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
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (i, j) = (br.from_idx, br.to_idx);
        if i >= nb || j >= nb || br.tap <= 1e-12 || ![br.r, br.x, br.b, br.g_ser, br.b_ser, br.tap, br.shift_rad, br.rate_a, br.angmin_rad, br.angmax_rad].iter().all(|x| x.is_finite()) {
            reasons.push(format!("branch {e} has invalid endpoints, zero tap, or non-finite parameter"));
            return invalid_report(true, reasons);
        }
        let fl = branch_flows(br, sol.vm[i], sol.vm[j], sol.va[i], sol.va[j]);
        if ![fl.p_f, fl.q_f, fl.p_t, fl.q_t].iter().all(|x| x.is_finite()) {
            reasons.push(format!("branch {e} produced non-finite flow"));
            return invalid_report(true, reasons);
        }
        p_bal[i] -= fl.p_f; q_bal[i] -= fl.q_f;
        p_bal[j] -= fl.p_t; q_bal[j] -= fl.q_t;
        if br.rate_a > 0.0 {
            let vio = (fl.p_f.hypot(fl.q_f) - br.rate_a).max(fl.p_t.hypot(fl.q_t) - br.rate_a).max(0.0);
            if vio > max_th_vio { max_th_vio = vio; worst_br = Some(e); }
        }
        let dtheta = sol.va[i] - sol.va[j];
        max_ang_vio = max_ang_vio.max((br.angmin_rad - dtheta).max(0.0)).max((dtheta - br.angmax_rad).max(0.0));
    }
    if !total_cost.is_finite() || p_bal.iter().chain(&q_bal).any(|x| !x.is_finite()) {
        reasons.push("power balance or total cost became non-finite".to_string());
        return invalid_report(true, reasons);
    }

    let (mut max_p, mut sum_p, mut max_q, mut sum_q) = (0.0f64, 0.0, 0.0f64, 0.0);
    let (mut worst_pq, mut worst_bus) = (-1.0f64, net.buses[0].id);
    for (i, bus) in net.buses.iter().enumerate() {
        let (ap, aq) = (p_bal[i].abs(), q_bal[i].abs());
        sum_p += ap; sum_q += aq;
        max_p = max_p.max(ap); max_q = max_q.max(aq);
        let pq = ap.max(aq);
        if pq > worst_pq { worst_pq = pq; worst_bus = bus.id; }
    }
    let ref_vio = net.buses.iter().enumerate()
        .filter(|&(i, b)| i == net.ref_bus_idx || b.bus_type == BusType::Ref)
        .map(|(i, _)| sol.va[i].abs()).fold(0.0f64, f64::max);
    check_thresholds(
        &mut reasons, cfg, max_p, max_q, max_vm_vio, max_pg_vio, max_qg_vio, max_th_vio, max_ang_vio, ref_vio,
    );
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
