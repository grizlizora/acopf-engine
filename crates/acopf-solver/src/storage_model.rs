use crate::registry::solve_core_warm;
use crate::series_solver::{solve_acopf_series, solve_acopf_series_with_sym};
use crate::storage_proj::{optimize_storage_cyclic_exact, project_cyclic_u};
use acopf_core::{AcOpfSolution, GridNetwork, SolveStatus, SolverConfig, StorageUnit};
use acopf_linalg::SqdSymbolic;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct StoragePeriodTrajectory {
    pub p_dispatch: Vec<Vec<f64>>, pub soc: Vec<Vec<f64>>, pub max_soc_violation: f64,
    pub outer_iters: usize, pub converged: bool, pub solutions: Vec<AcOpfSolution>,
}

pub fn optimize_storage_schedule(unit: &StorageUnit, pi_lmp: &[f64]) -> (Vec<f64>, Vec<f64>, f64) { optimize_storage_cyclic_exact(unit, pi_lmp) }

pub fn project_soc_trajectory(unit: &StorageUnit, p: &mut [f64]) -> (Vec<f64>, f64) {
    let (t_len, e0) = (p.len(), unit.e_init.clamp(unit.e_min, unit.e_max));
    if t_len == 0 { return (vec![e0], 0.0); }
    let dt = unit.dt_hours.max(1e-9);
    let u_hat: Vec<f64> = p.iter().map(|&pt| dt * unit.eval_huber(pt.clamp(unit.p_min, unit.p_max)).value).collect();
    let u_proj = project_cyclic_u(unit, &u_hat);
    let (mut e_traj, mut max_viol) = (vec![e0; t_len + 1], 0.0f64);
    for t in 0..t_len {
        p[t] = unit.invert_huber(u_proj[t] / dt);
        e_traj[t + 1] = unit.next_soc(e_traj[t], p[t]);
        max_viol = max_viol.max((unit.e_min - e_traj[t + 1]).max(0.0).max(e_traj[t + 1] - unit.e_max));
    }
    max_viol = max_viol.max((e_traj[t_len] - e0).abs());
    (e_traj, max_viol)
}

fn apply_dispatch_in_place(base_grids: &[GridNetwork], work_grids: &mut [GridNetwork], storage: &[StorageUnit], p_disp: &[Vec<f64>]) {
    for t in 0..base_grids.len() {
        for u in storage { if u.bus_idx < work_grids[t].buses.len() { work_grids[t].buses[u.bus_idx].pd = base_grids[t].buses[u.bus_idx].pd; } }
        for (c, u) in storage.iter().enumerate() { if u.bus_idx < work_grids[t].buses.len() { work_grids[t].buses[u.bus_idx].pd -= p_disp[c][t]; } }
    }
}

fn fallback_bus_price(grid: &GridNetwork) -> f64 {
    let (mut sum, mut cnt) = (0.0, 0usize);
    for g in &grid.generators { if g.status { sum += g.c1_pu.abs(); cnt += 1; } }
    if cnt > 0 { sum / (cnt as f64) } else { 1.0 }
}

fn u_to_p_and_soc(storage: &[StorageUnit], u_vec: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
    let (mut p_out, mut soc_out, mut max_viol) = (Vec::with_capacity(storage.len()), Vec::with_capacity(storage.len()), 0.0f64);
    for (c, u) in storage.iter().enumerate() {
        let (dt, e0) = (u.dt_hours.max(1e-9), u.e_init.clamp(u.e_min, u.e_max));
        let (mut pc, mut sc) = (vec![0.0; u_vec[c].len()], vec![e0; u_vec[c].len() + 1]);
        for t in 0..u_vec[c].len() {
            pc[t] = u.invert_huber(u_vec[c][t] / dt);
            sc[t + 1] = u.next_soc(sc[t], pc[t]);
            max_viol = max_viol.max((u.e_min - sc[t + 1]).max(0.0).max(sc[t + 1] - u.e_max));
        }
        max_viol = max_viol.max((sc[u_vec[c].len()] - e0).abs());
        p_out.push(pc); soc_out.push(sc);
    }
    (p_out, soc_out, max_viol)
}

fn energy_grad(work_grids: &[GridNetwork], sols: &[AcOpfSolution], storage: &[StorageUnit], p_disp: &[Vec<f64>]) -> Vec<Vec<f64>> {
    storage.iter().enumerate().map(|(c, u)| {
        let dt = u.dt_hours.max(1e-9);
        (0..work_grids.len()).map(|t| {
            let pi = sols[t].kkt.as_ref().and_then(|k| k.lambda_p.get(u.bus_idx).copied()).map_or_else(|| fallback_bus_price(&work_grids[t]), |v| -v);
            -pi / (dt * u.eval_huber(p_disp[c][t]).grad.max(1e-6))
        }).collect()
    }).collect()
}

fn solve_periods_warm(work_grids: &[GridNetwork], prev: &[AcOpfSolution], cfg: &SolverConfig, damped: bool, sym: &mut Option<SqdSymbolic>, topo: &mut Option<u64>) -> Result<Vec<AcOpfSolution>, String> {
    if work_grids.len() >= 4 && rayon::current_num_threads() > 1 && work_grids[0].buses.len() < 10_000 {
        let mut c_cfg = cfg.clone(); c_cfg.enable_td_envelope = false; c_cfg.enable_fas_warmstart = false;
        if let Ok(sols) = work_grids.par_iter().zip(prev.par_iter()).map(|(g, p)| solve_core_warm(g, &c_cfg, 0, Some(p), None)).collect::<Result<Vec<_>, String>>() { return Ok(sols); }
    }
    solve_acopf_series_with_sym(work_grids, cfg, damped, sym, topo, false)
}

pub fn solve_acopf_series_with_storage(base_grids: &[GridNetwork], storage: &[StorageUnit], cfg: &SolverConfig, damped_kolafa: bool) -> Result<StoragePeriodTrajectory, String> {
    let (t_len, n_st) = (base_grids.len(), storage.len());
    if n_st == 0 { return Ok(StoragePeriodTrajectory { p_dispatch: Vec::new(), soc: Vec::new(), max_soc_violation: 0.0, outer_iters: 1, converged: true, solutions: solve_acopf_series(base_grids, cfg, damped_kolafa)? }); }
    let mut work_grids = base_grids.to_vec();
    let mut u_curr = vec![vec![0.0; t_len]; n_st];
    let (mut p_disp, mut soc, mut max_viol) = u_to_p_and_soc(storage, &u_curr);
    let (mut shared_sym, mut last_topo): (Option<SqdSymbolic>, Option<u64>) = (None, None);
    apply_dispatch_in_place(base_grids, &mut work_grids, storage, &p_disp);
    let mut sols = solve_acopf_series_with_sym(&work_grids, cfg, damped_kolafa, &mut shared_sym, &mut last_topo, false)?;
    let mut cost_curr: f64 = sols.iter().map(|s| s.metrics.objective_cost).sum();
    let u_scale = storage.iter().map(|u| u.dt_hours * u.p_max.abs().max(u.p_min.abs())).fold(1.0f64, f64::max);
    let du_tol = cfg.tol_optimality.max(1e-5) * u_scale;
    let (mut g_curr, mut prev_ug): (Vec<Vec<f64>>, Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>) = (energy_grad(&work_grids, &sols, storage, &p_disp), None);
    let (mut outer_iters, mut converged, mut stall_cnt) = (1usize, false, 0usize);

    for outer in 0..24 {
        outer_iters = outer + 1;
        let alpha_bb = if let Some((ref u_p, ref g_p)) = prev_ug {
            let (mut ss, mut sy) = (0.0, 0.0);
            for c in 0..n_st { for t in 0..t_len { let (ds, dy) = (u_curr[c][t] - u_p[c][t], g_curr[c][t] - g_p[c][t]); ss += ds * ds; sy += ds * dy; } }
            if sy > 1e-18 { (ss / sy).clamp(1e-6, 1e3) } else { (u_scale / g_curr.iter().flatten().map(|v| v * v).sum::<f64>().sqrt().max(1e-6)).clamp(1e-5, 1.0) }
        } else { (u_scale / g_curr.iter().flatten().map(|v| v * v).sum::<f64>().sqrt().max(1e-6)).clamp(1e-5, 1.0) };
        let u_proj: Vec<Vec<f64>> = (0..n_st).map(|c| project_cyclic_u(&storage[c], &(0..t_len).map(|t| u_curr[c][t] - alpha_bb * g_curr[c][t]).collect::<Vec<_>>())).collect();
        let max_du = u_proj.iter().zip(&u_curr).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0f64, f64::max);
        if max_du < du_tol { converged = true; break; }
        let mut accepted = false;
        for &omega in &[1.0, 0.5, 0.25, 0.1, 0.03] {
            let u_trial: Vec<Vec<f64>> = (0..n_st).map(|c| (0..t_len).map(|t| (1.0 - omega) * u_curr[c][t] + omega * u_proj[c][t]).collect()).collect();
            let (p_tr, soc_tr, viol_tr) = u_to_p_and_soc(storage, &u_trial);
            apply_dispatch_in_place(base_grids, &mut work_grids, storage, &p_tr);
            let sols_tr = solve_periods_warm(&work_grids, &sols, cfg, damped_kolafa, &mut shared_sym, &mut last_topo)?;
            let cost_tr: f64 = sols_tr.iter().map(|s| s.metrics.objective_cost).sum();
            let all_ok = sols_tr.iter().all(|s| matches!(s.metrics.status, SolveStatus::Optimal | SolveStatus::FeasibleSuboptimal));
            if all_ok && cost_tr.is_finite() && cost_tr <= cost_curr + 1e-8 * cost_curr.abs().max(1.0) {
                let rel_imp = (cost_curr - cost_tr) / cost_curr.abs().max(1.0);
                let step_du = u_trial.iter().zip(&u_curr).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0f64, f64::max);
                prev_ug = Some((u_curr, g_curr));
                u_curr = u_trial; p_disp = p_tr; soc = soc_tr; max_viol = viol_tr; sols = sols_tr; cost_curr = cost_tr;
                g_curr = energy_grad(&work_grids, &sols, storage, &p_disp);
                accepted = true;
                if step_du < du_tol { converged = true; }
                else if rel_imp < 1e-6 { stall_cnt += 1; if stall_cnt >= 2 { converged = true; } } else { stall_cnt = 0; }
                break;
            }
        }
        if converged || !accepted { break; }
    }
    apply_dispatch_in_place(base_grids, &mut work_grids, storage, &p_disp);
    for t in 0..t_len { acopf_core::populate_user_outputs(&work_grids[t], &mut sols[t], cfg.include_branch_flows); }
    Ok(StoragePeriodTrajectory { p_dispatch: p_disp, soc, max_soc_violation: max_viol, outer_iters, converged, solutions: sols })
}
