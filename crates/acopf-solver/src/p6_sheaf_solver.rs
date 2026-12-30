use crate::p6_reflux_i128::{exact_midpoint_voltage, AntisymSeamLedger};
use crate::p6_sheaf_part::{build_sheaf_partition, SheafPartition};
use acopf_core::GridNetwork;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct P6SheafReport {
    pub vm: Vec<f64>, pub va: Vec<f64>, pub n_domains: usize, pub n_seams: usize,
    pub perimeter_ratio: f64, pub reflux_drift_i128: i128, pub initial_seam_mismatch: f64,
    pub max_seam_mismatch: f64, pub lts_macro_steps: usize, pub final_rho: f64, pub activated: bool,
}

/// P6 Distributed Multi-Area ADMM + Multirate Dyadic LTS Sheaf Relaxation (`#24` zero-alloc per tick).
pub fn run_p6_sheaf_relaxation(
    net: &GridNetwork, vm_init: &[f64], va_init: &[f64],
    macro_steps: usize, seed: u64, force_activate: bool,
) -> P6SheafReport {
    let part = build_sheaf_partition(net, seed, force_activate);
    if !part.activated {
        return P6SheafReport {
            vm: vm_init.to_vec(), va: va_init.to_vec(), n_domains: 1, n_seams: 0,
            perimeter_ratio: part.perimeter_ratio, reflux_drift_i128: 0,
            initial_seam_mismatch: 0.0, max_seam_mismatch: 0.0,
            lts_macro_steps: 0, final_rho: 10.0, activated: false,
        };
    }
    run_p6_on_partition(net, &part, vm_init, va_init, macro_steps)
}

pub fn run_p6_on_partition(
    net: &GridNetwork, part: &SheafPartition, vm_init: &[f64], va_init: &[f64], macro_steps: usize,
) -> P6SheafReport {
    let (nb, ns, nd) = (net.buses.len(), part.seams.len(), part.n_domains);
    let (mut vm, mut va) = (vm_init.to_vec(), va_init.to_vec());
    let mut vm_m: Vec<f64> = part.seams.iter().map(|se| 0.5 * (vm[se.u] + vm[se.v])).collect();
    let mut va_m: Vec<f64> = part.seams.iter().map(|se| 0.5 * (va[se.u] + va[se.v])).collect();
    let (mut dual_th, mut dual_v) = (vec![0.0f64; ns], vec![0.0f64; ns]);

    // Pre-group per-domain boundary buses deterministically ONCE (`#24`: 0 HashMap/Vec allocs per tick!)
    let mut raw_dom: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); nd];
    for (k, se) in part.seams.iter().enumerate() {
        if se.u != net.ref_bus_idx { raw_dom[se.dom_u].push((se.u, k, true)); }
        if se.v != net.ref_bus_idx { raw_dom[se.dom_v].push((se.v, k, false)); }
    }
    let (mut dom_bus_seams, mut dom_seam_flat, mut dom_updates) = (Vec::with_capacity(nd), Vec::with_capacity(nd), Vec::with_capacity(nd));
    for mut rows in raw_dom {
        rows.sort_unstable();
        let (mut groups, mut flat, mut i) = (Vec::new(), Vec::with_capacity(rows.len()), 0usize);
        while i < rows.len() {
            let (bus, start) = (rows[i].0, flat.len());
            while i < rows.len() && rows[i].0 == bus { flat.push((rows[i].1, rows[i].2)); i += 1; }
            groups.push((bus, start, flat.len()));
        }
        dom_updates.push(vec![(0, 0.0, 0.0); groups.len()]); dom_bus_seams.push(groups); dom_seam_flat.push(flat);
    }

    let mut ledger = AntisymSeamLedger::new(nd, ns);
    let max_lvl = part.lts_levels.iter().copied().max().unwrap_or(0);
    let dyadic_ticks = 1usize << max_lvl.min(4);
    ledger.accumulate_midpoint_fluxes_at(net, part, &vm, &va, &vm_m, &va_m);
    let initial_seam_mismatch = ledger.max_seam_mismatch;
    let (mut done_steps, mut rho_admm) = (0usize, 10.0f64);
    let wrap_pi = |a: f64| (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;

    for _step in 0..macro_steps.max(1) {
        done_steps += 1;
        let mut step_norm = 0.0f64;

        for tick in 0..dyadic_ticks {
            for (k, se) in part.seams.iter().enumerate() {
                let s_u = 1usize << (max_lvl - part.lts_levels[se.dom_u]);
                let s_v = 1usize << (max_lvl - part.lts_levels[se.dom_v]);
                if tick % s_u != 0 && tick % s_v != 0 { continue; }
                let br = &net.branches[se.branch_idx];
                let (vm_star, va_star) = exact_midpoint_voltage(br, vm[se.u], va[se.u], vm[se.v], va[se.v]);
                let g = se.gamma_e;
                let ((sm, cm), (ss, cs)) = (va_m[k].sin_cos(), va_star.sin_cos());
                let (mr, mi) = ((1.0 - g) * vm_m[k] * cm + g * vm_star * cs, (1.0 - g) * vm_m[k] * sm + g * vm_star * ss);
                vm_m[k] = mr.hypot(mi).max(1e-6);
                va_m[k] = mi.atan2(mr);
                dual_th[k] = (dual_th[k] + 0.1 * wrap_pi(va_star - va_m[k])).clamp(-0.05, 0.05);
                dual_v[k] = (dual_v[k] + 0.1 * (vm_star - vm_m[k])).clamp(-0.02, 0.02);
            }

            let mism_p = &ledger.seam_mism_p;
            let mism_q = &ledger.seam_mism_q;
            dom_updates.par_iter_mut().enumerate().for_each(|(d, out_d)| {
                let stride = 1usize << (max_lvl - part.lts_levels[d]);
                if tick % stride != 0 || dom_bus_seams[d].is_empty() { return; }
                let flat = &dom_seam_flat[d];
                for (gi, &(bus, s0, s1)) in dom_bus_seams[d].iter().enumerate() {
                    let (mut dt_s, mut dv_s) = (0.0f64, 0.0f64);
                    for &(k, is_u) in &flat[s0..s1] {
                        let se = &part.seams[k];
                        let br = &net.branches[se.branch_idx];
                        let (w, sgn) = (se.gamma_e / (rho_admm * ((br.r * br.r + br.x * br.x).max(1e-6) + 1.0)), if is_u { 1.0 } else { -1.0 });
                        dt_s += (sgn * ((br.x * mism_p[k] - br.r * mism_q[k]) * w - 0.05 * dual_th[k])).clamp(-2e-2, 2e-2);
                        dv_s += ((br.r * mism_p[k] + br.x * mism_q[k]) * w - 0.05 * dual_v[k]).clamp(-1e-2, 1e-2);
                    }
                    let inv_c = 1.0 / ((s1 - s0) as f64);
                    out_d[gi] = (bus, dt_s * inv_c, dv_s * inv_c);
                }
            });

            for (d, dom_u) in dom_updates.iter().enumerate() {
                let stride = 1usize << (max_lvl - part.lts_levels[d]);
                if tick % stride != 0 || dom_u.is_empty() { continue; }
                for &(b, dt, dv) in dom_u {
                    let (lo, hi) = (net.buses[b].vmin + 1e-4, net.buses[b].vmax - 1e-4);
                    va[b] += dt;
                    vm[b] = if lo < hi { (vm[b] + dv).clamp(lo, hi) } else { 0.5 * (net.buses[b].vmin + net.buses[b].vmax) };
                    step_norm = acopf_linalg::nan_max(step_norm, acopf_linalg::nan_max(dt.abs(), dv.abs()));
                }
            }
            if net.ref_bus_idx < nb { va[net.ref_bus_idx] = 0.0; }
            ledger.accumulate_midpoint_fluxes_at(net, part, &vm, &va, &vm_m, &va_m);
        }

        let (cur_mism, dual_res) = (ledger.max_seam_mismatch, rho_admm * step_norm);
        if !cur_mism.is_finite() || !dual_res.is_finite() { break; }
        if cur_mism > 10.0 * dual_res { rho_admm = (rho_admm * 2.0).min(100.0); }
        else if dual_res > 10.0 * cur_mism { rho_admm = (rho_admm * 0.5).max(1.0); }
        if cur_mism < 1e-12 { break; }
    }

    P6SheafReport {
        vm, va, n_domains: nd, n_seams: ns, perimeter_ratio: part.perimeter_ratio,
        reflux_drift_i128: ledger.reflux_drift_i128(), initial_seam_mismatch,
        max_seam_mismatch: ledger.max_seam_mismatch, lts_macro_steps: done_steps, final_rho: rho_admm, activated: true,
    }
}
