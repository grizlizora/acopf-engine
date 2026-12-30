use crate::td_arena::RadialFeederArena;
use crate::td_envelope::{RadialFeeder, RadialNode};
use crate::td_sweep::FeederSweepResult;
use acopf_core::{AcOpfSolution, GridNetwork, KktTriple};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

/// Zero-alloc in-place exact Kirchhoff check + polar conversion on a flat `RadialNode` slice (`#28`).
#[allow(clippy::too_many_arguments)]
pub fn verify_and_to_polar_slice(
    net: &GridNetwork, nodes: &[RadialNode], v_root: f64, theta_root: f64,
    vr: &[f64], vi: &[f64], vm_out: &mut [f64], va_out: &mut [f64], p_bal: &mut [f64], q_bal: &mut [f64],
) -> (f64, f64, f64, f64) {
    let ((s, c), (mut p_root, mut q_root, mut max_vio)) = (theta_root.sin_cos(), (0.0, 0.0, 0.0f64));
    let (v_root_r, v_root_i) = (v_root * c, v_root * s);
    for (k, nd) in nodes.iter().enumerate() {
        let (b, v2) = (&net.buses[nd.bus_idx], vr[k] * vr[k] + vi[k] * vi[k]);
        vm_out[k] = v2.sqrt(); va_out[k] = vi[k].atan2(vr[k]);
        p_bal[k] = -b.pd - b.gs * v2; q_bal[k] = -b.qd + b.bs * v2;
    }
    for (k, nd) in nodes.iter().enumerate() {
        let (b, br) = (&net.buses[nd.bus_idx], &net.branches[nd.branch_idx]);
        max_vio = acopf_linalg::nan_max(max_vio, acopf_linalg::nan_max(b.vmin - vm_out[k], vm_out[k] - b.vmax));
        let (pr, pi, tp) = nd.parent_local_idx.map_or((v_root_r, v_root_i, theta_root), |pk| (vr[pk], vi[pk], va_out[pk]));
        let (dvr, dvi, hb) = (pr - vr[k], pi - vi[k], 0.5 * br.b);
        let (ir_p, ii_p) = (dvr * br.g_ser - dvi * br.b_ser - hb * pi, dvr * br.b_ser + dvi * br.g_ser + hb * pr);
        let (ir_c, ii_c) = (-dvr * br.g_ser + dvi * br.b_ser - hb * vi[k], -dvr * br.b_ser - dvi * br.g_ser + hb * vr[k]);
        let ((pf_par, qf_par), (pf_ch, qf_ch)) = ((pr * ir_p + pi * ii_p, pi * ir_p - pr * ii_p), (vr[k] * ir_c + vi[k] * ii_c, vi[k] * ir_c - vr[k] * ii_c));
        p_bal[k] -= pf_ch; q_bal[k] -= qf_ch;
        if let Some(pk) = nd.parent_local_idx { p_bal[pk] -= pf_par; q_bal[pk] -= qf_par; } else { p_root += pf_par; q_root += qf_par; }
        if br.rate_a > 0.0 { let s2 = acopf_linalg::nan_max(pf_par * pf_par + qf_par * qf_par, pf_ch * pf_ch + qf_ch * qf_ch); if !s2.is_finite() || s2 > br.rate_a * br.rate_a { max_vio = acopf_linalg::nan_max(max_vio, s2.sqrt() - br.rate_a); } }
        let dtheta = if br.from_idx == nd.parent_bus { tp - va_out[k] } else { va_out[k] - tp };
        max_vio = acopf_linalg::nan_max(max_vio, acopf_linalg::nan_max(br.angmin_rad - dtheta, dtheta - br.angmax_rad));
    }
    let max_mis = p_bal.iter().chain(q_bal.iter()).fold(0.0f64, |m, &v| acopf_linalg::nan_max(m, v.abs()));
    (p_root, q_root, max_vio, max_mis)
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_feeder_exact(net: &GridNetwork, feeder: &RadialFeeder, v_root_r: f64, v_root_i: f64, theta_root: f64, vr: &[f64], vi: &[f64], p_bal: &mut [f64], q_bal: &mut [f64]) -> FeederSweepResult {
    let (mut vm, mut va) = (vec![0.0; feeder.nodes.len()], vec![0.0; feeder.nodes.len()]);
    let (p_root, q_root, max_vio, max_mis) = verify_and_to_polar_slice(net, &feeder.nodes, v_root_r.hypot(v_root_i), theta_root, vr, vi, &mut vm, &mut va, p_bal, q_bal);
    FeederSweepResult { vm, va, p_root_exact: p_root, q_root_exact: q_root, tau_p: p_root - feeder.p_eq_lin, tau_q: q_root - feeder.q_eq_lin, max_limit_violation: max_vio, max_sweep_mismatch: max_mis }
}

/// Zero-scan core builder using `arena.core_buses` + `0u32` zero-page sentinel `orig_to_core` (`WP-4`).
pub fn build_compressed_core_arena(net: &GridNetwork, arena: &RadialFeederArena, active_idx: &[usize]) -> (GridNetwork, Vec<u32>, Vec<usize>, Vec<usize>) {
    let (nb, core_cap) = (net.buses.len(), arena.core_buses.len());
    let mut orig_to_core = vec![0u32; nb];
    let (mut buses, mut core_to_orig, mut id_map) = (Vec::with_capacity(core_cap), Vec::with_capacity(core_cap), HashMap::with_capacity(core_cap));
    for &i in &arena.core_buses {
        let ci = buses.len(); orig_to_core[i] = (ci + 1) as u32; core_to_orig.push(i);
        id_map.insert(net.buses[i].id, ci); buses.push(net.buses[i].clone());
    }
    for &fi in active_idx {
        let rc = (orig_to_core[arena.root_bus[fi]] - 1) as usize;
        let (lo_c, hi_c) = if arena.v_out_min[fi] < arena.v_out_max[fi] - 1e-4 { (arena.v_out_min[fi], arena.v_out_max[fi]) } else { continue };
        let (nv_min, nv_max) = (buses[rc].vmin.max(lo_c), buses[rc].vmax.min(hi_c));
        if nv_min <= nv_max - 1e-4 { buses[rc].vmin = nv_min; buses[rc].vmax = nv_max; }
    }
    let generators = net.generators.iter().map(|g| { let mut ng = g.clone(); ng.bus_idx = (orig_to_core[g.bus_idx] - 1) as usize; ng }).collect();
    let core_br: Vec<(usize, acopf_core::Branch)> = arena.is_rad_br.par_iter().enumerate().filter_map(|(oe, r)| {
        if r.load(Relaxed) != 0 { return None; }
        let br = &net.branches[oe];
        let (fi, ti) = (orig_to_core[br.from_idx], orig_to_core[br.to_idx]);
        (fi != 0 && ti != 0).then(|| { let mut nb_br = br.clone(); nb_br.from_idx = (fi - 1) as usize; nb_br.to_idx = (ti - 1) as usize; (oe, nb_br) })
    }).collect();
    let (mut branches, mut core_br_to_orig) = (Vec::with_capacity(core_br.len()), Vec::with_capacity(core_br.len()));
    for (oe, br) in core_br { core_br_to_orig.push(oe); branches.push(br); }
    (GridNetwork { name: format!("{}_td_core", net.name), base_mva: net.base_mva, ref_bus_idx: (orig_to_core[net.ref_bus_idx] - 1) as usize, buses, generators, branches, bus_id_to_idx: id_map }, orig_to_core, core_to_orig, core_br_to_orig)
}

#[allow(clippy::too_many_arguments)]
pub fn unpack_bad_feeders_arena(net: &GridNetwork, core_net: &mut GridNetwork, orig_to_core: &mut [u32], core_to_orig: &mut Vec<usize>, core_br_to_orig: &mut Vec<usize>, arena: &RadialFeederArena, bad_fids: &[usize], mut last_sol: Option<&mut AcOpfSolution>, vm_all: &[f64], va_all: &[f64]) {
    for &fi in bad_fids {
        let (nds, base, rbus) = (arena.feeder_nodes(fi), arena.offsets[fi], arena.root_bus[fi]);
        let rc = (orig_to_core[rbus] - 1) as usize;
        core_net.buses[rc].pd = net.buses[rbus].pd; core_net.buses[rc].qd = net.buses[rbus].qd;
        core_net.buses[rc].vmin = net.buses[rbus].vmin; core_net.buses[rc].vmax = net.buses[rbus].vmax;
        for (k, nd) in nds.iter().enumerate() {
            let (bi, ci) = (nd.bus_idx as usize, core_net.buses.len());
            orig_to_core[bi] = (ci + 1) as u32; core_to_orig.push(bi);
            let b = net.buses[bi].clone(); core_net.bus_id_to_idx.insert(b.id, ci);
            if let Some(ref mut sol) = last_sol {
                sol.vm.push(vm_all[base + k].clamp(b.vmin, b.vmax)); sol.va.push(va_all[base + k]);
                if let Some(ref mut ck) = sol.kkt { ck.lambda_p.push(ck.lambda_p[rc]); ck.lambda_q.push(ck.lambda_q[rc]); ck.z_v_low.push(1e-6); ck.z_v_high.push(1e-6); }
            }
            core_net.buses.push(b);
        }
        for nd in nds {
            let br_i = nd.branch_idx as usize;
            let mut br = net.branches[br_i].clone();
            br.from_idx = (orig_to_core[br.from_idx] - 1) as usize; br.to_idx = (orig_to_core[br.to_idx] - 1) as usize;
            core_net.branches.push(br); core_br_to_orig.push(br_i);
            if let Some(ref mut sol) = last_sol { if let Some(ref mut ck) = sol.kkt { ck.lambda_th_f.push(0.0); ck.lambda_th_t.push(0.0); } }
        }
    }
}

/// Zero-scatter parallel reconstruction with zero-page `vm` + core-only `zvl`/`zvh` scatter (`WP-4`).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_full_flat_arena(net: &GridNetwork, core_sol: &AcOpfSolution, orig_to_core: &[u32], core_to_orig: &[usize], core_br_to_orig: &[usize], arena: &RadialFeederArena, vm_all: &[f64], va_all: &[f64]) -> AcOpfSolution {
    let (nb, inv_mva) = (net.buses.len(), -1.0 / net.base_mva.max(1e-9));
    let fid_to_rc: Vec<usize> = arena.root_bus.iter().map(|&rb| (orig_to_core[rb] - 1) as usize).collect();
    let (mut vm, mut va, mut lmp_p, mut lmp_q) = (vec![0.0; nb], vec![0.0; nb], Vec::new(), Vec::new());
    let kkt = core_sol.kkt.as_ref().map(|ck| {
        let (mut lp, mut lq, mut zvl, mut zvh) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]);
        lmp_p.resize(nb, 0.0); lmp_q.resize(nb, 0.0);
        vm.par_iter_mut().zip(va.par_iter_mut()).zip(lp.par_iter_mut()).zip(lq.par_iter_mut()).zip(lmp_p.par_iter_mut()).zip(lmp_q.par_iter_mut()).enumerate().for_each(|(i, (((((vmo, vao), lpo), lqo), lpm), lqm))| {
            let c1 = orig_to_core[i];
            if c1 != 0 { let ci = (c1 - 1) as usize; *vmo = core_sol.vm[ci]; *vao = core_sol.va[ci]; *lpo = ck.lambda_p[ci]; *lqo = ck.lambda_q[ci]; *lpm = ck.lambda_p[ci] * inv_mva; *lqm = ck.lambda_q[ci] * inv_mva; } else {
                let fl1 = arena.bus_to_flat[i].load(Relaxed); if fl1 != 0 { let fl = (fl1 - 1) as usize; if fl < vm_all.len() { *vmo = vm_all[fl]; *vao = va_all[fl]; } }
                let fid1 = arena.bus_to_fid[i].load(Relaxed); if fid1 != 0 { let rc = fid_to_rc[(fid1 - 1) as usize]; if rc < ck.lambda_p.len() { *lpo = ck.lambda_p[rc]; *lqo = ck.lambda_q[rc]; *lpm = ck.lambda_p[rc] * inv_mva; *lqm = ck.lambda_q[rc] * inv_mva; } }
            }
        });
        for (ci, &oi) in core_to_orig.iter().enumerate() { zvl[oi] = ck.z_v_low[ci]; zvh[oi] = ck.z_v_high[ci]; }
        let (mut ltf, mut ltt, mut lah, mut lal) = (vec![0.0; net.branches.len()], vec![0.0; net.branches.len()], vec![0.0; net.branches.len()], vec![0.0; net.branches.len()]);
        for (ce, &oe) in core_br_to_orig.iter().enumerate() {
            if ce < ck.lambda_th_f.len() { ltf[oe] = ck.lambda_th_f[ce]; ltt[oe] = ck.lambda_th_t[ce]; }
            if ce < ck.lambda_ang_hi.len() { lah[oe] = ck.lambda_ang_hi[ce]; lal[oe] = ck.lambda_ang_lo[ce]; }
        }
        KktTriple { lambda_p: lp, lambda_q: lq, z_v_low: zvl, z_v_high: zvh, z_pg_low: ck.z_pg_low.clone(), z_pg_high: ck.z_pg_high.clone(), z_qg_low: ck.z_qg_low.clone(), z_qg_high: ck.z_qg_high.clone(), active_mask: Vec::new(), lambda_th_f: ltf, lambda_th_t: ltt, lambda_ang_hi: lah, lambda_ang_lo: lal }
    });
    if kkt.is_none() {
        vm.par_iter_mut().zip(va.par_iter_mut()).enumerate().for_each(|(i, (vmo, vao))| {
            let c1 = orig_to_core[i];
            if c1 != 0 { let ci = (c1 - 1) as usize; *vmo = core_sol.vm[ci]; *vao = core_sol.va[ci]; }
            else { let fl1 = arena.bus_to_flat[i].load(Relaxed); if fl1 != 0 { let fl = (fl1 - 1) as usize; if fl < vm_all.len() { *vmo = vm_all[fl]; *vao = va_all[fl]; } } }
        });
    }
    AcOpfSolution { vm, va, pg: core_sol.pg.clone(), qg: core_sol.qg.clone(), lmp_p_per_mwh: lmp_p, lmp_q_per_mvar: lmp_q, branch_flows: Vec::new(), total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt, metrics: core_sol.metrics.clone(), dual_certificate: core_sol.dual_certificate.clone() }
}
