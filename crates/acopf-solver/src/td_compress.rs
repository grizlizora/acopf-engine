use crate::nlp_model::CoreModelData;
use crate::td_arena::detect_radial_arena_fast;
use crate::td_envelope::SweepWorkspace;
use crate::td_reconstruct::{build_compressed_core_arena, reconstruct_full_flat_arena, unpack_bad_feeders_arena};
use crate::td_sweep_soa::{pack_and_envelope_soa, sweep_tau_warm_soa, verify_and_to_polar_soa_inplace};
use acopf_core::{is_grid_connected_fast, AcOpfSolution, CsrGraph, GridNetwork, SolverConfig};
use acopf_linalg::SqdSymbolic;
use rayon::prelude::*;
use std::time::Instant;

/// Reusable core cache across P5 T&D FAS iterations & series periods (`10E.1`, `M6`).
#[derive(Default)]
pub struct CoreSolveCache { pub sym: Option<SqdSymbolic>, pub model: Option<CoreModelData>, pub phys_hash: u64, pub topo_hash: u64 }

fn split_coarse<'a>(mut buf: &'a mut [f64], offsets: &[usize], ranges: &[(usize, usize)]) -> Vec<&'a mut [f64]> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges { let (head, rest) = buf.split_at_mut(offsets[hi] - offsets[lo]); out.push(head); buf = rest; }
    out
}

pub fn solve_with_td_envelope_csr<F>(net: &GridNetwork, _csr: &CsrGraph, cfg: &SolverConfig, core_solver: F) -> Result<Option<AcOpfSolution>, String>
where F: Fn(&GridNetwork, &SolverConfig, usize, Option<&AcOpfSolution>, &mut CoreSolveCache) -> Result<AcOpfSolution, String> { solve_with_td_envelope(net, cfg, core_solver) }

pub fn solve_with_td_envelope<F>(net: &GridNetwork, cfg: &SolverConfig, core_solver: F) -> Result<Option<AcOpfSolution>, String>
where F: Fn(&GridNetwork, &SolverConfig, usize, Option<&AcOpfSolution>, &mut CoreSolveCache) -> Result<AcOpfSolution, String> { solve_with_td_envelope_cached(net, cfg, None, core_solver) }

/// P5 Kaluza-Klein T&D Compression (`#26`, `#28`, `M6`, `WP-F`): wave-parallel zero-scan pipeline + in-place polar.
pub fn solve_with_td_envelope_cached<F>(net: &GridNetwork, cfg: &SolverConfig, mut ext_cache: Option<&mut CoreSolveCache>, core_solver: F) -> Result<Option<AcOpfSolution>, String>
where F: Fn(&GridNetwork, &SolverConfig, usize, Option<&AcOpfSolution>, &mut CoreSolveCache) -> Result<AcOpfSolution, String> {
    let Some(mut arena) = detect_radial_arena_fast(net) else { return Ok(None); };
    let (t0, n_f, total_radial) = (Instant::now(), arena.n_feeders(), arena.nodes.len());
    let soa = pack_and_envelope_soa(net, &mut arena);
    let (mut is_active, mut active_idx) = (vec![true; n_f], (0..n_f).collect::<Vec<_>>());
    let (mut core_net, mut orig_to_core, mut core_to_orig, mut core_br_to_orig) = build_compressed_core_arena(net, &arena, &active_idx);
    if cfg.enable_p4_island_guard && core_net.buses.len() > 1 && !is_grid_connected_fast(&core_net) { return Ok(None); }

    let ch_sz = n_f.div_ceil((rayon::current_num_threads() * 4).clamp(1, n_f.max(1)));
    let ranges: Vec<(usize, usize)> = (0..n_f).step_by(ch_sz).map(|lo| (lo, (lo + ch_sz).min(n_f))).collect();
    let (mut vr_all, mut vi_all) = (vec![0.0; total_radial], vec![0.0; total_radial]);
    let (mut root_vm_prev, mut tau_p, mut tau_q, tol) = (vec![0.0f64; n_f], vec![0.0; n_f], vec![0.0; n_f], (cfg.tol_feasibility * 0.05).clamp(1e-12, 1e-8));
    let (mut taus, mut checks, mut last_sol) = (vec![(0.0f64, 0.0f64); n_f], vec![(0.0f64, 0.0f64); n_f], None::<AcOpfSolution>);

    for outer in 0..4 {
        let comp_count: usize = active_idx.iter().map(|&fi| arena.feeder_len(fi)).sum();
        if comp_count < 32 || comp_count * 2 < net.buses.len() { return Ok(None); }
        let (ph, th) = (core_net.physics_hash(), core_net.topology_hash());
        let mut cache = if outer == 0 {
            ext_cache.as_deref_mut().map_or_else(|| CoreSolveCache { sym: None, model: None, phys_hash: ph, topo_hash: th }, |ext| {
                CoreSolveCache { sym: (ext.topo_hash == th || ext.topo_hash == 0).then(|| ext.sym.take()).flatten(), model: (ext.phys_hash == ph).then(|| ext.model.take()).flatten(), phys_hash: ph, topo_hash: th }
            })
        } else { CoreSolveCache { sym: None, model: None, phys_hash: ph, topo_hash: th } };
        let (mut prev_tp, mut prev_tq, mut prev_rp, mut prev_rq) = (vec![0.0; n_f], vec![0.0; n_f], vec![0.0; n_f], vec![0.0; n_f]);
        let (mut dtau_vec, mut last_gpu_done): (Vec<f64>, Option<Vec<bool>>) = (vec![f64::INFINITY; n_f], None);
        if outer > 0 { root_vm_prev.fill(0.0); }
        #[cfg(feature = "wgpu-gpu")]
        let use_gpu_td = cfg.gpu_mode != acopf_core::GpuMode::Cpu && acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::TdFbs, active_idx.len().saturating_mul(192), cfg.gpu_mode);
        #[cfg(not(feature = "wgpu-gpu"))]
        let use_gpu_td = false;

        for fas_it in 0..10 {
            for &fi in &active_idx {
                let (rb, rc) = (arena.root_bus[fi], (orig_to_core[arena.root_bus[fi]] - 1) as usize);
                core_net.buses[rc].pd = net.buses[rb].pd + arena.p_eq_lin[fi] + tau_p[fi];
                core_net.buses[rc].qd = net.buses[rb].qd + arena.q_eq_lin[fi] + tau_q[fi];
            }
            let mut core_cfg = cfg.clone(); core_cfg.enable_td_envelope = false; core_cfg.enable_fas_warmstart = cfg.enable_fas_warmstart && fas_it == 0;
            let Ok(c_sol) = core_solver(&core_net, &core_cfg, comp_count, last_sol.as_ref(), &mut cache) else { return Ok(None); };
            let gpu_res = if use_gpu_td { crate::td_gpu_batch::try_gpu_td_taus_arena(net, &arena, &active_idx, &orig_to_core, &c_sol.vm, &c_sol.va, cfg.gpu_mode) } else { None };
            let done_ref = if let Some((gt, done)) = gpu_res { for (fi, (&t, &d)) in gt.iter().zip(&done).enumerate() { if d { taus[fi] = t; } } last_gpu_done = Some(done); last_gpu_done.as_deref() } else { last_gpu_done = None; None };
            if done_ref.map_or(true, |d| active_idx.iter().any(|&fi| !d[fi])) {
                let (mut vr_c, mut vi_c) = (split_coarse(&mut vr_all, &arena.offsets, &ranges), split_coarse(&mut vi_all, &arena.offsets, &ranges));
                vr_c.par_iter_mut().zip(vi_c.par_iter_mut()).zip(root_vm_prev.par_chunks_mut(ch_sz)).zip(taus.par_chunks_mut(ch_sz)).zip(ranges.par_iter())
                    .for_each_init(SweepWorkspace::default, |ws, ((((vr_b, vi_b), rv_b), tau_b), &(lo, hi))| {
                        let base0 = arena.offsets[lo];
                        for fi in lo..hi {
                            if !is_active[fi] || done_ref.is_some_and(|d| d[fi]) { continue; }
                            let (a0, a1, rc) = (arena.offsets[fi], arena.offsets[fi + 1], (orig_to_core[arena.root_bus[fi]] - 1) as usize);
                            let _ = sweep_tau_warm_soa(&soa, a0, a1 - a0, arena.n_root_children[fi] as usize, arena.p_eq_lin[fi], arena.q_eq_lin[fi], c_sol.vm[rc], &mut vr_b[a0 - base0..a1 - base0], &mut vi_b[a0 - base0..a1 - base0], &mut rv_b[fi - lo], &mut tau_b[fi - lo], ws);
                        }
                    });
            }
            let mut max_dtau = 0.0f64;
            for &fi in &active_idx {
                let ((stp, stq), (rp, rq)) = (taus[fi], (taus[fi].0 - tau_p[fi], taus[fi].1 - tau_q[fi]));
                dtau_vec[fi] = acopf_linalg::nan_max(rp.abs(), rq.abs()); max_dtau = acopf_linalg::nan_max(max_dtau, dtau_vec[fi]);
                let gamma = if fas_it > 0 && dtau_vec[fi] > 1e-9 { let (drp, drq) = (rp - prev_rp[fi], rq - prev_rq[fi]); let den = drp * drp + drq * drq; if den > 1e-28 { ((rp * drp + rq * drq) / den).clamp(-0.5, 1.2) } else { 0.0 } } else { 0.0 };
                let (ntp, ntq) = if gamma != 0.0 { ((1.0 - gamma) * stp + gamma * (prev_tp[fi] + prev_rp[fi]), (1.0 - gamma) * stq + gamma * (prev_tq[fi] + prev_rq[fi])) }
                    else if fas_it > 0 && dtau_vec[fi] <= 1e-10 { (0.5 * (tau_p[fi] + stp), 0.5 * (tau_q[fi] + stq)) } else { (stp, stq) };
                prev_tp[fi] = tau_p[fi]; prev_tq[fi] = tau_q[fi]; prev_rp[fi] = rp; prev_rq[fi] = rq; tau_p[fi] = ntp; tau_q[fi] = ntq;
            }
            last_sol = Some(c_sol);
            if !max_dtau.is_finite() || max_dtau <= tol { break; }
        }
        let c_final = last_sol.as_ref().unwrap();
        if c_final.metrics.status != acopf_core::SolveStatus::Optimal { return Ok(None); }
        if let Some(ref done) = last_gpu_done { if done.iter().any(|&d| d) {
            let (mut vr_c, mut vi_c) = (split_coarse(&mut vr_all, &arena.offsets, &ranges), split_coarse(&mut vi_all, &arena.offsets, &ranges));
            vr_c.par_iter_mut().zip(vi_c.par_iter_mut()).zip(root_vm_prev.par_chunks_mut(ch_sz)).zip(taus.par_chunks_mut(ch_sz)).zip(dtau_vec.par_chunks_mut(ch_sz)).zip(ranges.par_iter())
                .for_each_init(SweepWorkspace::default, |ws, (((((vr_b, vi_b), rv_b), tau_b), dt_b), &(lo, hi))| {
                    let base0 = arena.offsets[lo];
                    for fi in lo..hi {
                        if !is_active[fi] || !done[fi] { continue; }
                        let (a0, a1, rc) = (arena.offsets[fi], arena.offsets[fi + 1], (orig_to_core[arena.root_bus[fi]] - 1) as usize);
                        rv_b[fi - lo] = 0.0;
                        let _ = sweep_tau_warm_soa(&soa, a0, a1 - a0, arena.n_root_children[fi] as usize, arena.p_eq_lin[fi], arena.q_eq_lin[fi], c_final.vm[rc], &mut vr_b[a0 - base0..a1 - base0], &mut vi_b[a0 - base0..a1 - base0], &mut rv_b[fi - lo], &mut tau_b[fi - lo], ws);
                        dt_b[fi - lo] = acopf_linalg::nan_max((tau_b[fi - lo].0 - prev_tp[fi]).abs(), (tau_b[fi - lo].1 - prev_tq[fi]).abs());
                    }
                });
        } }
        // In-place convert `(vr_all, vi_all)` -> `(vm, va)` (`WP-F`, drops 16 MB `vm_all`/`va_all`)
        let (mut vm_c, mut va_c) = (split_coarse(&mut vr_all, &arena.offsets, &ranges), split_coarse(&mut vi_all, &arena.offsets, &ranges));
        vm_c.par_iter_mut().zip(va_c.par_iter_mut()).zip(checks.par_chunks_mut(ch_sz)).zip(ranges.par_iter())
            .for_each_init(SweepWorkspace::default, |ws, (((vm_b, va_b), chk_b), &(lo, hi))| {
                let base0 = arena.offsets[lo];
                for fi in lo..hi {
                    if !is_active[fi] { chk_b[fi - lo] = (0.0, 0.0); continue; }
                    let (a0, a1, rc) = (arena.offsets[fi], arena.offsets[fi + 1], (orig_to_core[arena.root_bus[fi]] - 1) as usize);
                    chk_b[fi - lo] = verify_and_to_polar_soa_inplace(&soa, a0, a1 - a0, c_final.vm[rc], c_final.va[rc], &mut vm_b[a0 - base0..a1 - base0], &mut va_b[a0 - base0..a1 - base0], ws);
                }
            });
        let bad_fids: Vec<usize> = active_idx.iter().copied().filter(|&fi| { let (v, m) = checks[fi]; !v.is_finite() || !m.is_finite() || !dtau_vec[fi].is_finite() || v > 1e-7 || m > 1e-9 || dtau_vec[fi] > cfg.tol_feasibility.max(1e-9) }).collect();
        if bad_fids.is_empty() {
            if let Some(ext) = ext_cache { ext.sym = cache.sym; ext.model = cache.model; ext.phys_hash = cache.phys_hash; ext.topo_hash = cache.topo_hash; }
            let mut full = reconstruct_full_flat_arena(net, c_final, &orig_to_core, &core_to_orig, &core_br_to_orig, &arena, &vr_all, &vi_all);
            full.metrics.td_compressed_buses = comp_count; full.metrics.wall_time_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(Some(full));
        }
        for &fi in &bad_fids { is_active[fi] = false; }
        active_idx.retain(|&fi| is_active[fi]);
        unpack_bad_feeders_arena(net, &mut core_net, &mut orig_to_core, &mut core_to_orig, &mut core_br_to_orig, &arena, &bad_fids, last_sol.as_mut(), &vr_all, &vi_all);
    }
    Ok(None)
}
