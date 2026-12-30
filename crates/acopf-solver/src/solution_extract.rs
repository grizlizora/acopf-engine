use crate::island_solver::IslandedSolution;
use crate::nlp_model::{AcOpfModel, IneqKind, PrimalDualState};
use acopf_core::{AcOpfSolution, KktTriple, SolveMetrics, SolveStatus};

pub fn nudge_strictly_interior(model: &AcOpfModel<'_>, st: &mut PrimalDualState) {
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        let eps = 1e-7 * (model.ub[i] - model.lb[i]).clamp(1e-3, 1.0);
        if model.has_lb[i] { st.x[i] = st.x[i].max(model.lb[i] + eps); st.z_l[i] = st.z_l[i].max(1e-6); }
        if model.has_ub[i] { st.x[i] = st.x[i].min(model.ub[i] - eps); st.z_u[i] = st.z_u[i].max(1e-6); }
    }
    for k in 0..model.mi { st.s_i[k] = st.s_i[k].max(1e-6); st.lam_i[k] = st.lam_i[k].max(1e-6); }
}

pub fn extract_solution(
    model: &AcOpfModel<'_>, st: &PrimalDualState, metrics: SolveMetrics, active_mask: Vec<bool>,
) -> AcOpfSolution {
    let (nb, ng_tot, ng_act, sf) = (model.nb, model.net.generators.len(), model.active_gens.len(), model.obj_scale);
    let (mut pg, mut qg) = (vec![0.0; ng_tot], vec![0.0; ng_tot]);
    for (k, &gi) in model.active_gens.iter().enumerate() {
        pg[gi] = st.x[2 * nb + k]; qg[gi] = st.x[2 * nb + ng_act + k];
    }
    let sc = |s: &[f64]| -> Vec<f64> { s.iter().map(|v| v * sf).collect() };
    let ne = model.net.branches.len();
    let (mut ltf, mut ltt, mut lah, mut lal) = (vec![0.0; ne], vec![0.0; ne], vec![0.0; ne], vec![0.0; ne]);
    for (row, &kind) in model.ineqs.iter().enumerate() {
        match kind {
            IneqKind::ThermalFrom { branch_idx, th_scale, .. } => ltf[branch_idx] = st.lam_i[row] * sf * th_scale,
            IneqKind::ThermalTo { branch_idx, th_scale, .. } => ltt[branch_idx] = st.lam_i[row] * sf * th_scale,
            IneqKind::AngleUpper { branch_idx, .. } => lah[branch_idx] = st.lam_i[row] * sf,
            IneqKind::AngleLower { branch_idx, .. } => lal[branch_idx] = st.lam_i[row] * sf,
        }
    }
    let kkt = KktTriple {
        lambda_p: sc(&st.lam_e[..nb]), lambda_q: sc(&st.lam_e[nb..2 * nb]),
        z_v_low: sc(&st.z_l[nb..2 * nb]), z_v_high: sc(&st.z_u[nb..2 * nb]),
        z_pg_low: sc(&st.z_l[2 * nb..2 * nb + ng_act]), z_pg_high: sc(&st.z_u[2 * nb..2 * nb + ng_act]),
        z_qg_low: sc(&st.z_l[2 * nb + ng_act..]), z_qg_high: sc(&st.z_u[2 * nb + ng_act..]), active_mask,
        lambda_th_f: ltf, lambda_th_t: ltt, lambda_ang_hi: lah, lambda_ang_lo: lal,
    };
    AcOpfSolution {
        vm: st.x[nb..2 * nb].to_vec(), va: st.x[..nb].to_vec(), pg, qg,
        lmp_p_per_mwh: Vec::new(), lmp_q_per_mvar: Vec::new(), branch_flows: Vec::new(),
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0,
        kkt: Some(kkt), metrics, dual_certificate: None,
    }
}

pub fn warm_state_from_solution(model: &AcOpfModel<'_>, prev: &AcOpfSolution, allow_pdas: bool) -> (PrimalDualState, bool) {
    let (mut st, nb, ng, inv_sf) = (model.initial_state(), model.nb, model.active_gens.len(), 1.0 / model.obj_scale);
    for i in 0..nb { st.x[i] = prev.va[i]; st.x[nb + i] = prev.vm[i]; }
    for (k, &gi) in model.active_gens.iter().enumerate() { st.x[2 * nb + k] = prev.pg[gi]; st.x[2 * nb + ng + k] = prev.qg[gi]; }
    let ev_w = crate::nlp_eval::evaluate_nlp(model, &st.x);
    for k in 0..model.mi { st.s_i[k] = (-ev_w.c_i[k]).max(0.0); st.lam_i[k] = 0.0; }
    if let Some(kkt) = &prev.kkt {
        for i in 0..nb {
            st.lam_e[i] = kkt.lambda_p[i] * inv_sf; st.lam_e[nb + i] = kkt.lambda_q[i] * inv_sf;
            st.z_l[nb + i] = (kkt.z_v_low[i] * inv_sf).max(0.0); st.z_u[nb + i] = (kkt.z_v_high[i] * inv_sf).max(0.0);
        }
        for k in 0..ng {
            st.z_l[2 * nb + k] = (kkt.z_pg_low[k] * inv_sf).max(0.0); st.z_u[2 * nb + k] = (kkt.z_pg_high[k] * inv_sf).max(0.0);
            st.z_l[2 * nb + ng + k] = (kkt.z_qg_low[k] * inv_sf).max(0.0); st.z_u[2 * nb + ng + k] = (kkt.z_qg_high[k] * inv_sf).max(0.0);
        }
        for (row, &kind) in model.ineqs.iter().enumerate() {
            match kind {
                IneqKind::ThermalFrom { branch_idx, th_scale, .. } if branch_idx < kkt.lambda_th_f.len() => st.lam_i[row] = (kkt.lambda_th_f[branch_idx] * inv_sf / th_scale).max(0.0),
                IneqKind::ThermalTo { branch_idx, th_scale, .. } if branch_idx < kkt.lambda_th_t.len() => st.lam_i[row] = (kkt.lambda_th_t[branch_idx] * inv_sf / th_scale).max(0.0),
                IneqKind::AngleUpper { branch_idx, .. } if branch_idx < kkt.lambda_ang_hi.len() => st.lam_i[row] = (kkt.lambda_ang_hi[branch_idx] * inv_sf).max(0.0),
                IneqKind::AngleLower { branch_idx, .. } if branch_idx < kkt.lambda_ang_lo.len() => st.lam_i[row] = (kkt.lambda_ang_lo[branch_idx] * inv_sf).max(0.0),
                _ => {}
            }
        }
    }
    let ineq_viol = ev_w.c_i.iter().map(|v| v.max(0.0)).fold(0.0f64, f64::max);
    let direct = prev.kkt.is_some() && acopf_linalg::norm_inf(&ev_w.c_e).max(ineq_viol) < 5e-3 && allow_pdas;
    if !direct { nudge_strictly_interior(model, &mut st); }
    (st, direct)
}

pub fn package_islanded_solution(isl: IslandedSolution, wall_ms: f64) -> AcOpfSolution {
    let status = if isl.all_live_feasible && !isl.has_dead_or_shed && isl.total_voll_cost == 0.0 && isl.total_curtailed_mw == 0.0 {
        SolveStatus::Optimal
    } else if isl.all_live_feasible { SolveStatus::FeasibleSuboptimal } else { SolveStatus::InfeasibleStall };
    AcOpfSolution {
        vm: isl.vm, va: isl.va, pg: isl.pg, qg: isl.qg,
        lmp_p_per_mwh: isl.lmp_p_per_mwh, lmp_q_per_mvar: isl.lmp_q_per_mvar, branch_flows: Vec::new(),
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, dual_certificate: None,
        metrics: SolveMetrics {
            status, objective_cost: isl.total_cost, iterations_coarse_ipm: 0, iterations_ipm: isl.iterations_ipm,
            iterations_pdas: isl.iterations_pdas, wall_time_ms: wall_ms, max_p_mismatch: isl.max_pq_mismatch, max_q_mismatch: isl.max_pq_mismatch,
            max_kkt_residual: isl.max_kkt_residual, td_compressed_buses: 0, warmstart_gate: "p4_islanded".into(),
            woodbury_updates: 0, anti_cycle_rollbacks: 0, nnz_l: 0, p6_reflux_drift_i128: 0,
            p7_snb_activations: 0, p7_min_ipr: 0.0, p7_load_shed_fraction: 0.0,
        },
    }
}
