use crate::kkt_assembly::{FactoredKkt, KktSession};
use crate::kkt_condense::KktCondenseMap;
use crate::lanczos_snb::{shift_invert_lanczos_snb_scaled, SnbEigenAnalysis};
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::registry::solve_from_state_with_sym;
use acopf_core::{verify_solution, AcOpfSolution, GridNetwork, SolverConfig, VerificationConfig};
use acopf_linalg::{SqdFactorView, SqdSymbolic};

#[derive(Debug, Clone, Copy)]
pub struct CitardauqPvBranch { pub feasible: bool, pub v_upper: f64, pub v_lower: f64, pub discriminant: f64 }

#[derive(Debug, Clone)]
pub struct LoadShedResult { pub alpha_feasible: f64, pub shed_fraction: f64, pub solution: AcOpfSolution }

/// Exact KKT-index -> bus-index map (eliminating the `idx % nb` shift bug on condensed KKT).
pub fn build_kkt_to_bus(model: &AcOpfModel<'_>, map: &KktCondenseMap) -> Vec<Option<usize>> {
    let (nb, ng) = (model.nb, model.active_gens.len());
    let mut out = vec![None; map.n_kkt];
    for (kf, &xi) in map.free_to_x.iter().enumerate() {
        out[kf] = if xi < nb { Some(xi) }
            else if xi < 2 * nb { Some(xi - nb) }
            else if xi < 2 * nb + ng { Some(model.net.generators[model.active_gens[xi - 2 * nb]].bus_idx) }
            else { Some(model.net.generators[model.active_gens[xi - 2 * nb - ng]].bus_idx) };
    }
    for r in 0..nb {
        if map.nx_free + r < map.n_kkt { out[map.nx_free + r] = Some(r); }
        if map.nx_free + nb + r < map.n_kkt { out[map.nx_free + nb + r] = Some(r); }
    }
    out
}

/// Live P7 SNB intervention reusing factored SQD KKT (unscaling `v1` by `D_ruiz` before IPR!).
/// Returns `(ipr, is_local_snb, tunneled_buses)` and rejects tunnels that worsen `feas` by > 1.5x.
pub fn try_p7_snb_intervention(
    model: &AcOpfModel<'_>, st: &mut PrimalDualState, _fk: &FactoredKkt, kkt: &KktSession,
    c_e_cur: &[f64], eval_buf: &mut crate::nlp_values::EvalBuf, seed: u64,
) -> (f64, bool, usize) {
    let kkt_bus = build_kkt_to_bus(model, &kkt.cond_map);
    let sc = kkt.scaling.as_ref();
    let eig = if let (Some(sym), Some(ws)) = (&kkt.sym, &kkt.sqd_ws) {
        shift_invert_lanczos_snb_scaled(&SqdFactorView { sym, ws }, model.nb, Some(&kkt_bus), sc, 8, seed)
    } else { return (1.0, false, 0); };
    if !eig.is_local_snb { return (eig.ipr, false, 0); }
    let nb = model.nb;
    let feas_before = acopf_linalg::norm_inf(c_e_cur);
    let x_saved = st.x.clone();
    let (va_slice, rest) = st.x.split_at_mut(nb);
    let tun = keller_snb_tunnel_state(model.net, &mut rest[..nb], va_slice, &eig, 0.05);
    for i in 0..nb { if model.is_fixed[nb + i] { rest[i] = 0.5 * (model.lb[nb + i] + model.ub[nb + i]); } else { let (lo, hi) = (model.net.buses[i].vmin + 1e-5, model.net.buses[i].vmax - 1e-5); if lo < hi { rest[i] = rest[i].clamp(lo, hi); } } }
    va_slice[model.net.ref_bus_idx] = 0.0;
    crate::nlp_values::evaluate_values_only(model, &st.x, eval_buf);
    let feas_after = acopf_linalg::norm_inf(&eval_buf.c_e);
    if !feas_after.is_finite() || feas_after > feas_before * 1.5 + 1e-3 { st.x = x_saved; return (eig.ipr, true, 0); }
    (eig.ipr, true, tun)
}
pub fn citardauq_quadratic_roots(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    if a.abs() <= 1e-30 { return (b.abs() > 1e-30).then(|| { let r = -c / b; (r, r) }); }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 || !disc.is_finite() { return None; }
    let q = -0.5 * (b + disc.sqrt().copysign(b));
    let (r1, r2) = if q.abs() > 1e-30 { (q / a, c / q) } else { (0.0, 0.0) };
    Some(if r1 >= r2 { (r1, r2) } else { (r2, r1) })
}
pub fn citardauq_upper_pv_branch(p_load: f64, q_load: f64, r: f64, x: f64, v_src: f64) -> CitardauqPvBranch {
    let (b, c) = (2.0 * (r * p_load + x * q_load) - v_src * v_src, (r * r + x * x) * (p_load * p_load + q_load * q_load));
    let disc = b * b - 4.0 * c;
    match citardauq_quadratic_roots(1.0, b, c) {
        Some((u_hi, u_lo)) if u_hi >= 0.0 => CitardauqPvBranch { feasible: true, v_upper: u_hi.sqrt(), v_lower: u_lo.max(0.0).sqrt(), discriminant: disc },
        _ => CitardauqPvBranch { feasible: false, v_upper: 0.0, v_lower: 0.0, discriminant: disc },
    }
}

/// Local SNB (`N_eff < 0.25*N`) Keller pseudo-arclength step + Citardauq upper-branch recovery.
pub fn keller_snb_tunnel_state(
    net: &GridNetwork, vm: &mut [f64], va: &mut [f64], eig: &SnbEigenAnalysis, ds: f64,
) -> usize {
    let nb = net.buses.len();
    if nb == 0 || eig.eigenvector.is_empty() { return 0; }
    let v_bus: Vec<f64> = if eig.bus_energy.len() == nb { eig.bus_energy.clone() } else {
        let mut vb = vec![0.0f64; nb]; for (idx, &val) in eig.eigenvector.iter().enumerate() { vb[idx % nb] += val * val; } vb
    };
    let v_max = v_bus.iter().copied().fold(0.0, f64::max).max(1e-30);
    let scale = ds.clamp(1e-3, 0.15) / (v_bus.iter().sum::<f64>() + 1.0).sqrt();
    let mut tunneled = 0usize;
    for i in 0..nb {
        if i == net.ref_bus_idx { continue; }
        let weight = (v_bus[i] / v_max).sqrt();
        if weight < 0.25 { continue; }
        let mut best_nbr: Option<(f64, f64, f64, f64)> = None;
        for br in &net.branches {
            if !br.status { continue; }
            let nbr = if br.from_idx == i { br.to_idx } else if br.to_idx == i { br.from_idx } else { continue };
            let z = br.impedance_norm().max(1e-6);
            if best_nbr.is_none_or(|b| z < b.0) { best_nbr = Some((z, br.r, br.x, vm[nbr])); }
        }
        if let Some((_, r, x, v_src)) = best_nbr {
            let b = &net.buses[i];
            let pv = citardauq_upper_pv_branch(b.pd.max(0.0), b.qd.max(0.0), r, x, v_src.max(b.vmin));
            vm[i] = if pv.feasible && pv.v_upper > vm[i] { (0.5 * vm[i] + 0.5 * pv.v_upper + scale * weight).clamp(b.vmin, b.vmax) }
                else { va[i] *= 0.95; (vm[i] + scale * weight).clamp(b.vmin, b.vmax) };
            tunneled += 1;
        }
    }
    tunneled
}

/// Systemic voltage collapse (`N_eff >= 0.25*N`) honest escalation to Minimum-Load-Shedding AC-OPF.
pub fn solve_min_load_shedding_acopf(
    net: &GridNetwork, cfg: &SolverConfig, max_bisect: usize,
) -> Result<LoadShedResult, String> {
    let vcfg = VerificationConfig::default();
    let mut sub_cfg = cfg.clone();
    sub_cfg.enable_p7_load_shed_escalation = false; sub_cfg.enable_td_envelope = false; sub_cfg.enable_fas_warmstart = false;
    let mut shared_sym: Option<SqdSymbolic> = None;
    let mut try_alpha = |alpha: f64| -> Option<AcOpfSolution> {
        let mut g = net.clone();
        for b in &mut g.buses { if b.pd > 0.0 { b.pd *= alpha; } b.qd *= alpha; }
        for gen in &mut g.generators { if gen.pmin > 0.0 { gen.pmin = (gen.pmin * alpha).min(gen.pmax); } }
        let model = AcOpfModel::new(&g);
        let mut st = model.initial_state();
        let sol = solve_from_state_with_sym(&model, &mut st, &sub_cfg, std::time::Instant::now(), 0, 0, "p7_shed", false, 0, Some(&mut shared_sym)).ok()?;
        verify_solution(&g, &sol, vcfg).feasible.then_some(sol)
    };
    let (mut lo, mut hi, mut best_alpha, mut best_sol) = (0.0f64, 1.0f64, 0.0f64, None);
    for &probe in &[0.5, 0.25, 0.1, 0.01] {
        if let Some(sol) = try_alpha(probe) { lo = probe; best_alpha = probe; best_sol = Some(sol); break; }
        hi = probe;
    }
    if best_sol.is_none() { return Err("Minimum-load-shedding AC-OPF failed even at 1% load".into()); }
    for _ in 0..max_bisect.clamp(4, 12) {
        let mid = 0.5 * (lo + hi);
        if let Some(sol) = try_alpha(mid) { lo = mid; best_alpha = mid; best_sol = Some(sol); } else { hi = mid; }
    }
    Ok(LoadShedResult { alpha_feasible: best_alpha, shed_fraction: (1.0 - best_alpha).max(0.0), solution: best_sol.unwrap() })
}
