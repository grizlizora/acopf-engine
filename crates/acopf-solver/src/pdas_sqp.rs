use crate::anti_cycle::{AntiCycleShield, CycleDecision};
use crate::ipm_utils::kkt_residuals;
use crate::lyapunov_bus::LyapunovBus;
use crate::nlp_eval::{evaluate_nlp_into, NlpEval};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::EvalBuf;
use crate::pdas_kkt::{solve_pdas_kkt_step, PdasKktWorkspace};
use crate::pdas_line_search::PdasLineSearch;
use crate::pdas_woodbury::PdasFactorCache;
use acopf_linalg::norm_inf;

pub use crate::fb_complementarity::{fischer_burmeister_box, FbBoxEval};

#[derive(Debug, Clone)]
pub struct PdasOutcome {
    pub iterations: usize,
    pub woodbury_updates: usize,
    pub anti_cycle_rollbacks: usize,
    pub max_kkt: f64,
    pub max_feas: f64,
    pub active_mask: Vec<bool>,
}

/// P3 Real Semismooth Newton / PDAS polish with active-set KKT, exact FB PV/PQ,
/// live Sparse-Reach Rank-k Woodbury, 2-stage full-KKT line search, and persistent tabu shield.
pub fn run_pdas_polish(
    model: &AcOpfModel<'_>, st: &mut PrimalDualState, bus: &mut LyapunovBus,
    max_iters: usize, tol_feas: f64, tol_opt: f64, seed: u64, gpu_mode: acopf_core::GpuMode,
) -> Result<PdasOutcome, String> {
    let n_act = model.nx * 2 + model.mi;
    let mut shield = AntiCycleShield::new(n_act, seed);
    let mut active_mask: Vec<bool> = complementarity_scores(model, st).into_iter().map(|s| s > 0.0).collect();
    let (mut pws, mut factor_cache) = (PdasKktWorkspace::default(), None::<PdasFactorCache>);
    pws.gmres_ws.gpu_mode = gpu_mode;
    let (mut woodbury_count, mut iters, mut step_cap) = (0usize, 0usize, 1.0f64);
    let (mut best_kkt, mut stale_iters) = (f64::INFINITY, 0usize);
    let (mut ev, mut ev_next) = (NlpEval::empty(model), NlpEval::empty(model));
    let mut eval_buf = EvalBuf::new(model);
    let mut ls = PdasLineSearch::default();
    evaluate_nlp_into(model, &st.x, &mut ev);

    for it in 0..max_iters {
        let (feas, dual, comp) = kkt_residuals(model, st, &ev);
        let max_kkt = feas.max(dual).max(comp);
        let r_i: Vec<f64> = ev.c_i.iter().zip(&st.s_i).map(|(c, s)| c + s).collect();
        let merit = bus.evaluate_merit(ev.obj_scaled, &ev.c_e, &r_i);
        shield.snapshot_point_a(st, &active_mask, merit);

        if feas <= tol_feas && max_kkt <= tol_opt {
            return Ok(PdasOutcome {
                iterations: it, woodbury_updates: woodbury_count,
                anti_cycle_rollbacks: shield.rollbacks, max_kkt, max_feas: feas, active_mask,
            });
        }

        let scores = complementarity_scores(model, st);
        let raw_flips: Vec<usize> = (0..n_act)
            .filter(|&i| shield.should_flip_with_hysteresis(scores[i], active_mask[i]) != active_mask[i])
            .collect();
        let flips = shield.gate_flips_by_tropical_margin(&scores, &raw_flips);
        let mut next_mask = active_mask.clone();
        for &idx in &flips { next_mask[idx] = !next_mask[idx]; }

        match shield.register_active_flips(&flips, max_kkt, merit) {
            CycleDecision::Proceed => { active_mask = next_mask; } // Never blindly reset step_cap = 1.0!
            CycleDecision::DampHysteresis => { active_mask = next_mask; step_cap = step_cap.min(0.7); }
            CycleDecision::RollbackToPointA => {
                if let Some((pa_st, pa_mask)) = shield.restore_point_a() {
                    *st = pa_st; active_mask = pa_mask; factor_cache = None;
                    evaluate_nlp_into(model, &st.x, &mut ev);
                    step_cap *= 0.5;
                    if step_cap < 0.05 { break; }
                    continue;
                }
            }
        }

        let (step, used_wb) = solve_pdas_kkt_step(
            model, st, &ev, &active_mask, &flips, max_kkt, &mut pws, &mut factor_cache,
        )?;
        if used_wb { woodbury_count += 1; }

        let pen = 1.2 * norm_inf(&st.lam_e).max(norm_inf(&st.lam_i)).max(1.0);
        let cur_l1 = ev.obj_scaled + pen * (ev.c_e.iter().map(|v| v.abs()).sum::<f64>()
            + ev.c_i.iter().map(|v| v.max(0.0)).sum::<f64>());
        match ls.search(model, st, &step, feas, max_kkt, cur_l1, step_cap, tol_feas, &mut eval_buf, &mut ev_next) {
            Some((_alpha, new_kkt)) => {
                std::mem::swap(&mut ev, &mut ev_next);
                shield.note_accepted_progress();
                if new_kkt < max_kkt { step_cap = (step_cap * 1.5).min(1.0); }
                if new_kkt < best_kkt * 0.85 { best_kkt = new_kkt; stale_iters = 0; }
                else { stale_iters += 1; if stale_iters >= 4 { iters = it + 1; break; } }
            }
            None => {
                if let Some((pa_st, pa_mask)) = shield.restore_point_a() {
                    *st = pa_st; active_mask = pa_mask;
                }
                break;
            }
        }
        iters = it + 1;
    }
    evaluate_nlp_into(model, &st.x, &mut ev);
    let (feas, dual, comp) = kkt_residuals(model, st, &ev);
    Ok(PdasOutcome {
        iterations: iters, woodbury_updates: woodbury_count,
        anti_cycle_rollbacks: shield.rollbacks, max_kkt: feas.max(dual).max(comp),
        max_feas: feas, active_mask,
    })
}

fn complementarity_scores(model: &AcOpfModel<'_>, st: &PrimalDualState) -> Vec<f64> {
    let mut scores = Vec::with_capacity(model.nx * 2 + model.mi);
    for i in 0..model.nx {
        scores.push(if model.has_lb[i] && !model.is_fixed[i] { st.z_l[i] - (st.x[i] - model.lb[i]) } else { -1.0 });
        scores.push(if model.has_ub[i] && !model.is_fixed[i] { st.z_u[i] - (model.ub[i] - st.x[i]) } else { -1.0 });
    }
    for k in 0..model.mi { scores.push(st.lam_i[k] - st.s_i[k]); }
    scores
}
