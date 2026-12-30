use crate::ipm_utils::kkt_residuals;
use crate::kolafa_aspc::KolafaAspcPredictor;
use crate::nlp_eval::evaluate_nlp;
use crate::nlp_model::{push_interior, AcOpfModel};
use crate::registry::{solve_acopf, solve_core_warm, solve_from_state_with_sym};
pub use crate::storage_model::{solve_acopf_series_with_storage, StoragePeriodTrajectory};
use crate::td_compress::{solve_with_td_envelope_cached, CoreSolveCache};
use acopf_core::{AcOpfSolution, GridNetwork, KktTriple, SolverConfig};
use acopf_linalg::SqdSymbolic;
use std::time::Instant;

/// Live H4 time-series AC-OPF solver wired to `KolafaAspcPredictor` (`O(dt^5)` + shared `SqdSymbolic`).
pub fn solve_acopf_series(grids: &[GridNetwork], cfg: &SolverConfig, damped: bool) -> Result<Vec<AcOpfSolution>, String> {
    let (mut shared_sym, mut last_topo) = (None, None);
    solve_acopf_series_with_sym(grids, cfg, damped, &mut shared_sym, &mut last_topo, true)
}

/// Shared-symbolic time-series AC-OPF solver (`#27`, `M6`): reuses `SqdSymbolic` across both
/// regular and T&D compressed periods, caches `td_mode` per topology hash, and respects `populate_outputs`.
pub fn solve_acopf_series_with_sym(
    grids: &[GridNetwork], cfg: &SolverConfig, damped: bool,
    shared_sym: &mut Option<SqdSymbolic>, last_topo: &mut Option<u64>, populate_outputs: bool,
) -> Result<Vec<AcOpfSolution>, String> {
    let (mut predictor, mut prev_kkt, mut out) = (KolafaAspcPredictor::new(6), None::<KktTriple>, Vec::with_capacity(grids.len()));
    let (mut td_mode_cache, mut td_cache): (Option<(u64, bool)>, CoreSolveCache) = (None, CoreSolveCache::default());
    #[cfg(feature = "wgpu-gpu")]
    let batch_gpu_flows = populate_outputs && grids.len() > 1 && {
        let p0_h = grids[0].physics_hash();
        grids.iter().all(|g| g.physics_hash() == p0_h)
            && cfg.include_branch_flows.unwrap_or(grids[0].buses.len() <= 10_000)
            && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::BranchBatch, grids.len() * grids[0].branches.len(), cfg.gpu_mode)
    };
    #[cfg(not(feature = "wgpu-gpu"))]
    let batch_gpu_flows = false;

    for net in grids {
        let topo = net.topology_hash();
        if *last_topo != Some(topo) { *shared_sym = None; prev_kkt = None; td_cache = CoreSolveCache::default(); *last_topo = Some(topo); }
        let use_td = if cfg.enable_td_envelope && net.buses.len() >= 32 {
            match td_mode_cache {
                Some((h, flag)) if h == topo => flag,
                _ => { let flag = is_td_compressible(net); td_mode_cache = Some((topo, flag)); flag }
            }
        } else { false };
        if use_td {
            if td_cache.sym.is_none() && shared_sym.is_some() { td_cache.sym = shared_sym.take(); }
            let sol_opt = solve_with_td_envelope_cached(net, cfg, Some(&mut td_cache), |c, cc, comp, p, cache| solve_core_warm(c, cc, comp, p, Some(cache)))?;
            let mut sol = match sol_opt { Some(s) => s, None => { let mut fb = cfg.clone(); fb.enable_td_envelope = false; solve_acopf(net, &fb)? } };
            if td_cache.sym.is_some() { *shared_sym = td_cache.sym.take(); }
            if populate_outputs && !batch_gpu_flows {
                acopf_core::populate_user_outputs(net, &mut sol, cfg.include_branch_flows);
            }
            out.push(sol);
            continue;
        }
        let (t0, model) = (Instant::now(), AcOpfModel::new(net));
        let (mut st, mut gate_label, mut skip_ipm) = (model.initial_state(), "kolafa_cold", false);
        if let Some(pred_x) = predictor.predict(topo, damped) {
            if pred_x.len() == model.nx {
                for i in 0..model.nx {
                    st.x[i] = if model.has_lb[i] || model.has_ub[i] { push_interior(pred_x[i], model.lb[i], model.ub[i], model.is_fixed[i]) } else { pred_x[i] };
                }
                st.x[net.ref_bus_idx] = 0.0;
                if let Some(k) = &prev_kkt { warm_duals_from_kkt(&model, &mut st, k); }
                let ev = evaluate_nlp(&model, &st.x);
                for k in 0..model.mi {
                    st.s_i[k] = (-ev.c_i[k]).max(1e-5);
                    st.lam_i[k] = (1e-4 / st.s_i[k].max(1e-2)).clamp(1e-8, 10.0);
                }
                if let Some(k) = &prev_kkt { warm_ineq_duals(&model, &mut st, k); }
                let (feas, dual, comp) = kkt_residuals(&model, &st, &ev);
                if feas < 1e-3 && dual < 1e-2 && comp < 1e-2 && cfg.enable_pdas_polish && model.nb <= 2000 {
                    skip_ipm = true; gate_label = if damped { "kolafa_aspc_direct" } else { "kolafa_lag5_direct" };
                } else { gate_label = if damped { "kolafa_aspc_warm" } else { "kolafa_lag5_warm" }; }
            }
        }
        let mut sol = solve_from_state_with_sym(&model, &mut st, cfg, t0, 0, 0, gate_label, skip_ipm, 0, Some(shared_sym))?;
        if populate_outputs && !batch_gpu_flows { acopf_core::populate_user_outputs(net, &mut sol, cfg.include_branch_flows); }
        if matches!(sol.metrics.status, acopf_core::SolveStatus::Optimal | acopf_core::SolveStatus::FeasibleSuboptimal) && st.x.iter().all(|v| v.is_finite()) {
            prev_kkt = sol.kkt.clone(); predictor.push(st.x, topo);
        }
        out.push(sol);
    }
    #[cfg(feature = "wgpu-gpu")]
    if batch_gpu_flows && !out.is_empty() {
        let vm_refs: Vec<&[f64]> = out.iter().map(|s| s.vm.as_slice()).collect();
        let va_refs: Vec<&[f64]> = out.iter().map(|s| s.va.as_slice()).collect();
        let all_fl = acopf_gpu::gpu_batch_branch_flows_series(&grids[0], &vm_refs, &va_refs, cfg.gpu_mode);
        let ne = grids[0].branches.len();
        for (t, sol) in out.iter_mut().enumerate() {
            acopf_core::populate_user_outputs_with_flows(&grids[t], sol, cfg.include_branch_flows, Some(&all_fl[t * ne..(t + 1) * ne]));
        }
    }
    Ok(out)
}

fn warm_duals_from_kkt(model: &AcOpfModel<'_>, st: &mut crate::nlp_model::PrimalDualState, k: &KktTriple) {
    let (nb, ng, inv_sf) = (model.nb, model.active_gens.len(), 1.0 / model.obj_scale);
    if k.lambda_p.len() != nb || k.z_pg_low.len() != ng { return; }
    for i in 0..nb {
        st.lam_e[i] = k.lambda_p[i] * inv_sf; st.lam_e[nb + i] = k.lambda_q[i] * inv_sf;
        st.z_l[nb + i] = (k.z_v_low[i] * inv_sf).max(1e-6); st.z_u[nb + i] = (k.z_v_high[i] * inv_sf).max(1e-6);
    }
    for j in 0..ng {
        st.z_l[2 * nb + j] = (k.z_pg_low[j] * inv_sf).max(1e-6); st.z_u[2 * nb + j] = (k.z_pg_high[j] * inv_sf).max(1e-6);
        st.z_l[2 * nb + ng + j] = (k.z_qg_low[j] * inv_sf).max(1e-6); st.z_u[2 * nb + ng + j] = (k.z_qg_high[j] * inv_sf).max(1e-6);
    }
}

fn warm_ineq_duals(model: &AcOpfModel<'_>, st: &mut crate::nlp_model::PrimalDualState, k: &KktTriple) {
    let inv_sf = 1.0 / model.obj_scale;
    for (row, &kind) in model.ineqs.iter().enumerate() {
        match kind {
            crate::nlp_model::IneqKind::ThermalFrom { branch_idx, th_scale, .. } if branch_idx < k.lambda_th_f.len() && k.lambda_th_f[branch_idx] > 0.0 => st.lam_i[row] = (k.lambda_th_f[branch_idx] * inv_sf / th_scale).max(1e-8),
            crate::nlp_model::IneqKind::ThermalTo { branch_idx, th_scale, .. } if branch_idx < k.lambda_th_t.len() && k.lambda_th_t[branch_idx] > 0.0 => st.lam_i[row] = (k.lambda_th_t[branch_idx] * inv_sf / th_scale).max(1e-8),
            _ => {}
        }
    }
}

fn is_td_compressible(net: &GridNetwork) -> bool {
    let rad = acopf_core::count_radial_buses_fast(net);
    rad >= 32 && rad * 2 >= net.buses.len()
}
