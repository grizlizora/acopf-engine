use crate::elastic_homotopy::run_elastic_ipm;
use crate::fas_mera_warmstart::{compute_fas_mera_warmstart, WarmStartGate};
use crate::ipm_handoff::IpmSession;
use crate::ipm_utils::average_mu;
use crate::lyapunov_bus::LyapunovBus;
use crate::nlp_eval::evaluate_nlp;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::p6_sheaf_solver::run_p6_sheaf_relaxation;
use crate::p7_snb_keller::solve_min_load_shedding_acopf;
use crate::pdas_sqp::run_pdas_polish;
use crate::solution_extract::{extract_solution, nudge_strictly_interior, package_islanded_solution, warm_state_from_solution};
use crate::td_compress::{solve_with_td_envelope, CoreSolveCache};
use acopf_core::{is_grid_connected_fast, verify_solution, AcOpfSolution, GridNetwork, SolveMetrics, SolveStatus, SolverConfig, VerificationConfig};
use acopf_linalg::{SqdSymbolic, SqdWorkspace};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct PuzzleRegistry { pub config: SolverConfig }
impl PuzzleRegistry { pub fn new(config: SolverConfig) -> Self { Self { config } } pub fn solve(&self, net: &GridNetwork) -> Result<AcOpfSolution, String> { solve_acopf(net, &self.config) } }
pub fn solve_acopf(net: &GridNetwork, cfg: &SolverConfig) -> Result<AcOpfSolution, String> {
    let t_total = Instant::now();
    // Defer `is_grid_connected_fast` to compressed core inside `solve_with_td_envelope` on T&D grids (`M6`).
    let td_sol = if cfg.enable_td_envelope && net.buses.len() >= 32 {
        solve_with_td_envelope(net, cfg, |c, cc, comp, p, cache| solve_core_warm(c, cc, comp, p, Some(cache)))?
    } else { None };
    let mut sol = if let Some(s) = td_sol { s }
    else if cfg.enable_p4_island_guard && net.buses.len() > 1 && !is_grid_connected_fast(net) {
        package_islanded_solution(crate::island_solver::solve_islanded_acopf(net, cfg, 10_000.0)?, t_total.elapsed().as_secs_f64() * 1e3)
    } else {
        let mut s = solve_core_warm(net, cfg, 0, None, None)?;
        let vcfg = VerificationConfig { tol_power: cfg.tol_feasibility.max(VerificationConfig::default().tol_power), ..VerificationConfig::default() };
        if matches!(s.metrics.status, SolveStatus::MaxIterations | SolveStatus::InfeasibleStall) && s.metrics.warmstart_gate == "cold_start" && net.buses.len() >= 40 && !verify_solution(net, &s, vcfg).feasible {
            let (mut h4_cfg, mut h4_cache) = (cfg.clone(), CoreSolveCache::default());
            h4_cfg.enable_fas_warmstart = true; h4_cfg.fas_min_buses = 40; h4_cfg.enable_p7_load_shed_escalation = false;
            if let Ok(alt) = solve_core_warm_opts(net, &h4_cfg, 0, None, Some(&mut h4_cache), true) {
                let (s_pq, a_pq) = (s.metrics.max_p_mismatch.max(s.metrics.max_q_mismatch), alt.metrics.max_p_mismatch.max(alt.metrics.max_q_mismatch));
                if alt.metrics.status == SolveStatus::Optimal || alt.metrics.max_kkt_residual < s.metrics.max_kkt_residual || a_pq < s_pq * 0.5 { s = alt; }
            }
        }
        let gs1_ok = s.metrics.max_p_mismatch <= vcfg.tol_power && s.metrics.max_q_mismatch <= vcfg.tol_power;
        if !gs1_ok && s.metrics.status == SolveStatus::InfeasibleStall && cfg.enable_p7_load_shed_escalation {
            if let Ok(sh) = solve_min_load_shedding_acopf(net, cfg, 6) {
                let (p7_act, p7_ipr) = (s.metrics.p7_snb_activations, s.metrics.p7_min_ipr);
                let v_orig = verify_solution(net, &sh.solution, vcfg);
                s = sh.solution; s.metrics.status = SolveStatus::InfeasibleStall;
                s.metrics.max_p_mismatch = v_orig.max_p_mismatch; s.metrics.max_q_mismatch = v_orig.max_q_mismatch;
                s.metrics.p7_snb_activations = p7_act; s.metrics.p7_min_ipr = p7_ipr; s.metrics.p7_load_shed_fraction = sh.shed_fraction;
            }
        }
        s
    };
    if cfg.enable_p1_certificate && sol.dual_certificate.is_none() { sol.dual_certificate = Some(crate::p1_cert_driver::certify_acopf_solution_with_profile(net, &sol, &cfg.calibration.p1, &cfg.calibration.p1_alm)); }
    populate_outputs_gpu(net, &mut sol, cfg); sol.metrics.wall_time_ms = t_total.elapsed().as_secs_f64() * 1e3; Ok(sol)
}
pub fn solve_acopf_warm(net: &GridNetwork, prev: &AcOpfSolution, cfg: &SolverConfig) -> Result<AcOpfSolution, String> {
    let t0 = Instant::now(); let mut sol = solve_core_warm(net, cfg, 0, Some(prev), None)?;
    populate_outputs_gpu(net, &mut sol, cfg); sol.metrics.wall_time_ms = t0.elapsed().as_secs_f64() * 1e3; Ok(sol)
}
fn populate_outputs_gpu(net: &GridNetwork, sol: &mut AcOpfSolution, cfg: &SolverConfig) {
    #[cfg(feature = "wgpu-gpu")]
    if cfg.include_branch_flows.unwrap_or(net.buses.len() <= 10_000) && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::BranchBatch, net.branches.len(), cfg.gpu_mode) {
        let fl = acopf_gpu::gpu_batch_branch_flows(net, &sol.vm, &sol.va, cfg.gpu_mode);
        acopf_core::populate_user_outputs_with_flows(net, sol, cfg.include_branch_flows, Some(&fl)); return;
    }
    acopf_core::populate_user_outputs(net, sol, cfg.include_branch_flows);
}
pub(crate) fn solve_core_warm(net: &GridNetwork, cfg: &SolverConfig, td_comp: usize, prev_sol: Option<&AcOpfSolution>, cache: Option<&mut CoreSolveCache>) -> Result<AcOpfSolution, String> { solve_core_warm_opts(net, cfg, td_comp, prev_sol, cache, false) }
fn solve_core_warm_opts(net: &GridNetwork, cfg: &SolverConfig, td_comp: usize, prev_sol: Option<&AcOpfSolution>, mut cache: Option<&mut CoreSolveCache>, abort_if_no_h4: bool) -> Result<AcOpfSolution, String> {
    let (t0, ph) = (Instant::now(), cache.as_deref().filter(|c| c.phys_hash != 0).map_or_else(|| net.physics_hash(), |c| c.phys_hash));
    let model = match cache.as_deref_mut().and_then(|c| (c.phys_hash == ph).then(|| c.model.take()).flatten()) { Some(data) if data.nb == net.buses.len() => data.bind(net), _ => AcOpfModel::new(net) };
    let mut h4_sym: Option<SqdSymbolic> = None;
    let (mut state, coarse_iters, gate_label, skip_ipm) = if let Some(prev) = prev_sol {
        let (st, direct) = warm_state_from_solution(&model, prev, cfg.enable_pdas_polish && td_comp == 0); (st, 0, "td_warm_core", direct && td_comp == 0)
    } else if cfg.enable_fas_warmstart {
        if let Some(ws) = compute_fas_mera_warmstart(net, &model, cfg, |c, cc| solve_core_warm(c, cc, 0, None, None))? {
            h4_sym = ws.kkt_sym; (ws.state, ws.coarse_ipm_iters, ws.gate.as_str(), ws.gate == WarmStartGate::DirectPdas && cfg.enable_pdas_polish)
        } else if abort_if_no_h4 { return Err("h4_warmstart_skipped".into()); }
        else { (model.initial_state(), 0, "cold_start", false) }
    } else { (model.initial_state(), 0, "cold_start", false) };
    let nb = model.nb;
    let p6_drift = if cfg.p6_sheaf_mode == acopf_core::P6SheafMode::DistributedMultiArea && nb > 3000 && !skip_ipm {
        let rep = run_p6_sheaf_relaxation(net, &state.x[nb..2 * nb], &state.x[..nb], 3, cfg.seed, false);
        if rep.activated {
            let mut tx = state.x.clone(); tx[..nb].copy_from_slice(&rep.va); tx[nb..2 * nb].copy_from_slice(&rep.vm);
            if acopf_linalg::norm_inf(&evaluate_nlp(&model, &tx).c_e) <= acopf_linalg::norm_inf(&evaluate_nlp(&model, &state.x).c_e) { state.x = tx; }
        }
        rep.reflux_drift_i128
    } else { 0 };
    if let (Some(c), Some(sym)) = (cache.as_deref_mut(), h4_sym.take()) { if c.sym.is_none() { c.sym = Some(sym); } }
    let sym_slot = match cache.as_deref_mut() { Some(c) => Some(&mut c.sym), None => Some(&mut h4_sym) };
    let sol = solve_from_state_with_sym(&model, &mut state, cfg, t0, td_comp, coarse_iters, gate_label, skip_ipm, p6_drift, sym_slot)?;
    if let Some(c) = cache { c.model = Some(model.into_data()); c.phys_hash = ph; }
    Ok(sol)
}
#[allow(clippy::too_many_arguments)]
pub fn solve_from_state(model: &AcOpfModel<'_>, state: &mut PrimalDualState, cfg: &SolverConfig, t0: Instant, td_comp: usize, coarse_iters: usize, warmstart_gate: &str, skip_ipm: bool, p6_drift: i128) -> Result<AcOpfSolution, String> { solve_from_state_with_sym(model, state, cfg, t0, td_comp, coarse_iters, warmstart_gate, skip_ipm, p6_drift, None) }
#[allow(clippy::too_many_arguments)]
pub fn solve_from_state_with_sym(model: &AcOpfModel<'_>, state: &mut PrimalDualState, cfg: &SolverConfig, t0: Instant, td_comp: usize, coarse_iters: usize, warmstart_gate: &str, skip_ipm: bool, p6_drift: i128, mut shared_sym: Option<&mut Option<SqdSymbolic>>) -> Result<AcOpfSolution, String> {
    let (mut bus, mut sess) = (LyapunovBus::default(), IpmSession::new(model, cfg.tol_feasibility, cfg.tol_optimality));
    sess.kkt.gmres_ws.gpu_mode = cfg.gpu_mode; sess.kkt.cal = cfg.calibration.ipm; sess.reg.cal = cfg.calibration.ipm;
    if let Some(sym) = shared_sym.as_deref_mut().and_then(Option::take) { sess.kkt.sqd_ws = Some(SqdWorkspace::new(&sym)); sess.kkt.sym = Some(sym); }
    let (mu0, mut stalled) = (average_mu(model, state).clamp(cfg.tol_optimality, 0.1), false);
    let allow_pdas_cold = cfg.enable_pdas_polish && model.nb <= 2000 && !(td_comp > 0 && warmstart_gate == "td_warm_core");
    let allow_pdas = cfg.enable_pdas_polish && (skip_ipm || allow_pdas_cold);
    let max_ipm = if model.nb >= 50_000 { cfg.max_ipm_iters.max(160) } else { cfg.max_ipm_iters };
    let (mut ipm_iters, ipm_conv, pdas_ready, ipm_mu, mut max_kkt) = if skip_ipm && allow_pdas { (0, false, true, mu0, 1.0) } else {
        let ipm = run_elastic_ipm(model, state, &mut bus, &mut sess, max_ipm, mu0, allow_pdas_cold, cfg.tol_feasibility, cfg.tol_optimality, cfg.enable_lyapunov_bus)?;
        stalled = ipm.infeasible_stall; (ipm.iterations, ipm.converged, ipm.pdas_ready, ipm.mu, ipm.max_kkt)
    };
    let (pdas_iters, wb_updates, rollbacks, active_mask) = if allow_pdas && !ipm_conv && pdas_ready {
        let p = run_pdas_polish(model, state, &mut bus, cfg.max_pdas_iters, cfg.tol_feasibility, cfg.tol_optimality, cfg.seed, cfg.gpu_mode)?;
        max_kkt = p.max_kkt;
        let rem = cfg.max_ipm_iters.saturating_sub(sess.total_iters);
        if (p.max_feas > cfg.tol_feasibility || p.max_kkt > cfg.tol_optimality) && rem > 0 {
            let resume_mu = if p.iterations > 0 { nudge_strictly_interior(model, state); ipm_mu.max(1e-6) } else { ipm_mu };
            let fb = run_elastic_ipm(model, state, &mut bus, &mut sess, rem, resume_mu, false, cfg.tol_feasibility, cfg.tol_optimality, cfg.enable_lyapunov_bus)?;
            ipm_iters += fb.iterations; max_kkt = fb.max_kkt; stalled = fb.infeasible_stall;
        }
        (p.iterations, p.woodbury_updates, p.anti_cycle_rollbacks, p.active_mask)
    } else { (0, 0, 0, Vec::new()) };

    crate::nlp_values::evaluate_values_only(model, &state.x, &mut sess.eval_buf);
    let (ev, nb, vdef) = (&sess.eval_buf, model.nb, VerificationConfig::default());
    let (max_p, max_q, max_ci) = (ev.c_e[..nb].iter().map(|v| v.abs()).fold(0.0, f64::max), ev.c_e[nb..2 * nb].iter().map(|v| v.abs()).fold(0.0, f64::max), ev.c_i.iter().map(|v| v.max(0.0)).fold(0.0f64, f64::max));
    let (feasible, gs1_feas) = (max_p <= cfg.tol_feasibility && max_q <= cfg.tol_feasibility && max_ci <= vdef.tol_thermal, max_p <= vdef.tol_power && max_q <= vdef.tol_power && max_ci <= vdef.tol_thermal);
    let status = if feasible && max_kkt <= cfg.tol_optimality { SolveStatus::Optimal } else if feasible || gs1_feas { SolveStatus::FeasibleSuboptimal } else if stalled || sess.p7_systemic_collapse { SolveStatus::InfeasibleStall } else { SolveStatus::MaxIterations };
    let (nnz_l, p7_ipr) = (sess.kkt.sym.as_ref().map_or(0, |s| s.nnz_l()), if sess.p7_snb_activations > 0 { sess.p7_min_ipr } else { 0.0 });
    if let Some(slot) = shared_sym { *slot = sess.kkt.sym.take(); }
    Ok(extract_solution(model, state, SolveMetrics {
        status, objective_cost: ev.obj_raw, iterations_coarse_ipm: coarse_iters, iterations_ipm: ipm_iters, iterations_pdas: pdas_iters,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1e3, max_p_mismatch: max_p, max_q_mismatch: max_q, max_kkt_residual: max_kkt,
        td_compressed_buses: td_comp, warmstart_gate: warmstart_gate.to_string(), woodbury_updates: wb_updates, anti_cycle_rollbacks: rollbacks,
        nnz_l, p6_reflux_drift_i128: p6_drift, p7_snb_activations: sess.p7_snb_activations, p7_min_ipr: p7_ipr, p7_load_shed_fraction: 0.0,
    }, active_mask))
}
