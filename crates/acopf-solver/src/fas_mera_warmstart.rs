use crate::fas_coarsen::CoarseHierarchy;
use crate::fas_dual_prolong::prolongate_duals_free_ls_ctx;
use crate::fas_kkt_ctx::FasKktCtx;
use crate::fas_pf_smooth::smooth_pf_dishonest_newton_ctx;
use crate::fas_prolong::prolongate_hierarchy;
use crate::ipm_utils::kkt_residuals;
use crate::nlp_eval::{evaluate_nlp, evaluate_nlp_into};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::{evaluate_trial_values, EvalBuf};
use acopf_core::{AcOpfSolution, GridNetwork, SolverConfig};
use acopf_linalg::SqdSymbolic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmStartGate { DirectPdas, FasVCycle, ShortElasticIpm }

impl WarmStartGate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DirectPdas => "h4_direct_pdas",
            Self::FasVCycle => "h4_fas_vcycle",
            Self::ShortElasticIpm => "h4_short_ipm",
        }
    }
}

pub struct WarmStartResult {
    pub state: PrimalDualState,
    pub gate: WarmStartGate,
    pub coarse_buses: usize,
    pub coarse_ipm_iters: usize,
    pub initial_kkt_norm: f64,
    pub kkt_sym: Option<SqdSymbolic>,
}

/// H4 Physics-Consistent Multilevel FAS-MERA Warm-Start (`#22`):
/// Unifies `FasKktCtx` across PF smoother, Schur-condensed Dual-LS, and fine IPM (`3-4 ND -> 1 ND`),
/// and uses zero-Jacobian `evaluate_trial_values` for `feas_cold`.
pub fn compute_fas_mera_warmstart<F>(
    net: &GridNetwork, fine_model: &AcOpfModel<'_>, cfg: &SolverConfig, coarse_solver: F,
) -> Result<Option<WarmStartResult>, String>
where
    F: Fn(&GridNetwork, &SolverConfig) -> Result<AcOpfSolution, String>,
{
    if net.buses.len() < cfg.fas_min_buses.max(40) { return Ok(None); }
    let hier = CoarseHierarchy::build(net, 4);
    let Some(coarsest) = hier.levels.last() else { return Ok(None); };

    let mut c_cfg = cfg.clone();
    c_cfg.enable_fas_warmstart = false; c_cfg.enable_td_envelope = false; c_cfg.enable_pdas_polish = false;
    c_cfg.max_ipm_iters = 45; c_cfg.tol_feasibility = 1e-5; c_cfg.tol_optimality = 1e-3;
    let Ok(c_sol) = coarse_solver(&coarsest.net, &c_cfg) else { return Ok(None); };

    let mut st = prolongate_hierarchy(net, fine_model, &hier, &c_sol);
    let mut ev = evaluate_nlp(fine_model, &st.x);
    let mut ctx = FasKktCtx::build(fine_model, &st, &ev);
    smooth_pf_dishonest_newton_ctx(fine_model, &mut st, &mut ev, &mut ctx);
    evaluate_nlp_into(fine_model, &st.x, &mut ev);
    let feas0 = acopf_linalg::norm_inf(&ev.c_e).max(ev.c_i.iter().copied().fold(0.0, f64::max));

    let mut cold_buf = EvalBuf::new(fine_model);
    cold_buf.x_trial.copy_from_slice(&fine_model.initial_state().x);
    evaluate_trial_values(fine_model, &mut cold_buf);
    let feas_cold = acopf_linalg::norm_inf(&cold_buf.c_e).max(cold_buf.c_i.iter().copied().fold(0.0, f64::max));
    if !feas0.is_finite() || feas0 > feas_cold * 0.85 { return Ok(None); }

    let mu_ws = c_sol.metrics.max_kkt_residual.max(feas0 * 0.1).clamp(1e-5, 1e-2);
    prolongate_duals_free_ls_ctx(fine_model, &mut st, &ev, mu_ws, &mut ctx);

    let (feas, dual, comp) = kkt_residuals(fine_model, &st, &ev);
    if !dual.is_finite() || dual > 1e3 { return Ok(None); }
    let kkt_norm = feas.max(dual).max(comp);
    let gate = if feas < 5e-3 && dual < 5e-2 && comp < 1e-2 {
        WarmStartGate::DirectPdas
    } else if kkt_norm < 2.0 {
        WarmStartGate::FasVCycle
    } else {
        WarmStartGate::ShortElasticIpm
    };

    Ok(Some(WarmStartResult {
        state: st, gate, coarse_buses: coarsest.net.buses.len(),
        coarse_ipm_iters: c_sol.metrics.iterations_ipm, initial_kkt_norm: kkt_norm,
        kkt_sym: Some(ctx.sym),
    }))
}
