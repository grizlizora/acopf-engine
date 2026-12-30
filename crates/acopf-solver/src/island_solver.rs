use crate::p7_snb_keller::solve_min_load_shedding_acopf;
use crate::registry::{solve_acopf, solve_acopf_warm};
use crate::tarjan_islands::{diagnose_islands, IslandClass, IslandInfo};
use acopf_core::{verify_solution, AcOpfSolution, Branch, BusType, GridNetwork, SolverConfig, VerificationConfig};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct IslandSolveEntry {
    pub info: IslandInfo, pub feasible: bool, pub shed_fraction: f64, pub curtailed_mw: f64, pub cost: f64, pub voll_cost: f64,
}
#[derive(Debug, Clone)]
pub struct IslandedSolution {
    pub islands: Vec<IslandSolveEntry>, pub vm: Vec<f64>, pub va: Vec<f64>, pub pg: Vec<f64>, pub qg: Vec<f64>,
    pub lmp_p_per_mwh: Vec<f64>, pub lmp_q_per_mvar: Vec<f64>, pub iterations_ipm: usize, pub iterations_pdas: usize, pub max_kkt_residual: f64,
    pub total_cost: f64, pub total_voll_cost: f64, pub total_curtailed_mw: f64, pub max_pq_mismatch: f64,
    pub all_live_feasible: bool, pub has_dead_or_shed: bool,
}

/// Decomposes a disconnected grid into electrical islands and solves each independently (cold start).
pub fn solve_islanded_acopf(net: &GridNetwork, cfg: &SolverConfig, voll_per_pu: f64) -> Result<IslandedSolution, String> { solve_islanded_acopf_warm(net, None, cfg, voll_per_pu) }

/// Islanded AC-OPF with optional `warm_base` projection for large `Balanced` islands ().
pub fn solve_islanded_acopf_warm(net: &GridNetwork, warm_base: Option<&AcOpfSolution>, cfg: &SolverConfig, voll_per_pu: f64) -> Result<IslandedSolution, String> {
    let topo = diagnose_islands(net);
    let (nb, ng) = (net.buses.len(), net.generators.len());
    let (mut vm, mut va, mut pg, mut qg) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; ng], vec![0.0; ng]);
    let (mut lmp_p, mut lmp_q, mut it_ipm, mut it_pdas, mut max_kkt) = (vec![0.0; nb], vec![0.0; nb], 0usize, 0usize, 0.0f64);
    let (mut total_cost, mut total_voll, mut total_curt, mut max_pq, mut all_live_ok, mut has_dead_or_shed) = (0.0, 0.0, 0.0, 0.0f64, true, false);
    let (mut entries, vcfg) = (Vec::with_capacity(topo.islands.len()), VerificationConfig::default());

    for isl in topo.islands {
        if isl.class == IslandClass::Dead {
            has_dead_or_shed = true;
            for &ob in &isl.buses { if net.buses[ob].pd.abs() <= 1e-9 && net.buses[ob].qd.abs() <= 1e-9 { vm[ob] = net.buses[ob].vmin; } }
            let voll = voll_per_pu * isl.total_pd.max(0.0);
            total_voll += voll; total_cost += voll;
            entries.push(IslandSolveEntry { info: isl, feasible: true, shed_fraction: 1.0, curtailed_mw: 0.0, cost: 0.0, voll_cost: voll });
            continue;
        }
        let (mut sub_net, gen_orig_idx) = extract_island_subgrid(net, &isl);
        let mut sub_cfg = cfg.clone();
        sub_cfg.enable_td_envelope = cfg.enable_td_envelope && isl.buses.len() >= 64;
        sub_cfg.enable_fas_warmstart = false;
        sub_cfg.enable_p4_island_guard = false;

        let (sol, shed_frac, curt_mw, ok, pq_m) = match isl.class {
            IslandClass::Balanced => {
                let res = if isl.buses.len() >= 10 {
                    if let Some(base) = warm_base.filter(|b| b.vm.len() == nb && b.va.len() == nb && b.pg.len() == ng && b.qg.len() == ng) {
                        let proj = project_warm_island(base, &isl, &gen_orig_idx);
                        solve_acopf_warm(&sub_net, &proj, &sub_cfg)
                    } else { solve_acopf(&sub_net, &sub_cfg) }
                } else { solve_acopf(&sub_net, &sub_cfg) };
                match res {
                    Ok(s) => { let r = verify_solution(&sub_net, &s, vcfg); if r.feasible { (s, 0.0, 0.0, true, r.max_p_mismatch.max(r.max_q_mismatch)) } else { let sh = solve_min_load_shedding_acopf(&sub_net, &sub_cfg, 6)?; let m = sh.solution.metrics.max_p_mismatch.max(sh.solution.metrics.max_q_mismatch); (sh.solution, sh.shed_fraction, 0.0, true, m) } }
                    _ => { let sh = solve_min_load_shedding_acopf(&sub_net, &sub_cfg, 6)?; let m = sh.solution.metrics.max_p_mismatch.max(sh.solution.metrics.max_q_mismatch); (sh.solution, sh.shed_fraction, 0.0, true, m) }
                }
            }
            IslandClass::Surplus => {
                let orig_pmin: f64 = sub_net.generators.iter().filter(|g| g.status && g.pmin > 0.0).map(|g| g.pmin).sum();
                let ratio = (isl.total_pd.max(0.0) / orig_pmin.max(1e-9)).clamp(0.0, 1.0) * 0.90;
                for g in &mut sub_net.generators { if g.status && g.pmin > 0.0 { g.pmin = (g.pmin * ratio).min(g.pmax); } }
                let s = match solve_acopf(&sub_net, &sub_cfg) {
                    Ok(s) if verify_solution(&sub_net, &s, vcfg).feasible => s,
                    _ => { for g in &mut sub_net.generators { if g.status && g.pmin > 0.0 { g.pmin = 0.0_f64.min(g.pmax); } } solve_acopf(&sub_net, &sub_cfg)? }
                };
                let pg_sum: f64 = s.pg.iter().copied().sum();
                let r = verify_solution(&sub_net, &s, vcfg);
                (s, 0.0, (orig_pmin - pg_sum).max(0.0) * sub_net.base_mva, r.feasible, r.max_p_mismatch.max(r.max_q_mismatch))
            }
            IslandClass::Deficit | IslandClass::QDeficit => {
                let sh = solve_min_load_shedding_acopf(&sub_net, &sub_cfg, 6)?;
                let (mut shed_net, a) = (sub_net.clone(), sh.alpha_feasible);
                for b in &mut shed_net.buses { if b.pd > 0.0 { b.pd *= a; } b.qd *= a; }
                for g in &mut shed_net.generators { if g.pmin > 0.0 { g.pmin = (g.pmin * a).min(g.pmax); } }
                let r = verify_solution(&shed_net, &sh.solution, vcfg);
                (sh.solution, sh.shed_fraction, 0.0, r.feasible, r.max_p_mismatch.max(r.max_q_mismatch))
            }
            IslandClass::Dead => unreachable!(),
        };
        if !ok { all_live_ok = false; }
        if shed_frac > 0.0 { has_dead_or_shed = true; }
        max_pq = max_pq.max(pq_m);
        it_ipm += sol.metrics.iterations_ipm; it_pdas += sol.metrics.iterations_pdas;
        max_kkt = max_kkt.max(sol.metrics.max_kkt_residual);
        for (loc, &orig_b) in isl.buses.iter().enumerate() {
            vm[orig_b] = sol.vm[loc]; va[orig_b] = sol.va[loc];
            if loc < sol.lmp_p_per_mwh.len() { lmp_p[orig_b] = sol.lmp_p_per_mwh[loc]; }
            if loc < sol.lmp_q_per_mvar.len() { lmp_q[orig_b] = sol.lmp_q_per_mvar[loc]; }
        }
        for (loc_g, &orig_g) in gen_orig_idx.iter().enumerate() { pg[orig_g] = sol.pg[loc_g]; qg[orig_g] = sol.qg[loc_g]; }
        let (voll, c) = (voll_per_pu * isl.total_pd.max(0.0) * shed_frac, sol.metrics.objective_cost);
        total_voll += voll; total_cost += c + voll; total_curt += curt_mw;
        entries.push(IslandSolveEntry { info: isl, feasible: ok, shed_fraction: shed_frac, curtailed_mw: curt_mw, cost: c, voll_cost: voll });
    }
    Ok(IslandedSolution {
        islands: entries, vm, va, pg, qg, lmp_p_per_mwh: lmp_p, lmp_q_per_mvar: lmp_q,
        iterations_ipm: it_ipm, iterations_pdas: it_pdas, max_kkt_residual: max_kkt,
        total_cost, total_voll_cost: total_voll, total_curtailed_mw: total_curt,
        max_pq_mismatch: max_pq, all_live_feasible: all_live_ok, has_dead_or_shed,
    })
}

fn project_warm_island(base: &AcOpfSolution, isl: &IslandInfo, gen_orig: &[usize]) -> AcOpfSolution {
    let va_ref = base.va[isl.ref_bus];
    AcOpfSolution {
        vm: isl.buses.iter().map(|&b| base.vm[b]).collect(),
        va: isl.buses.iter().map(|&b| base.va[b] - va_ref).collect(),
        pg: gen_orig.iter().map(|&g| base.pg[g]).collect(), qg: gen_orig.iter().map(|&g| base.qg[g]).collect(),
        lmp_p_per_mwh: Vec::new(), lmp_q_per_mvar: Vec::new(), branch_flows: Vec::new(),
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, dual_certificate: None, metrics: base.metrics.clone(),
    }
}

fn extract_island_subgrid(net: &GridNetwork, isl: &IslandInfo) -> (GridNetwork, Vec<usize>) {
    let (mut g2l, mut buses, mut id_map, mut has_gen) = (vec![usize::MAX; net.buses.len()], Vec::with_capacity(isl.buses.len()), HashMap::with_capacity(isl.buses.len()), vec![false; isl.buses.len()]);
    for (loc, &ob) in isl.buses.iter().enumerate() { g2l[ob] = loc; id_map.insert(net.buses[ob].id, loc); buses.push(net.buses[ob].clone()); }
    let (mut gens, mut gen_orig) = (Vec::new(), Vec::new());
    for (gi, g) in net.generators.iter().enumerate() {
        let lb = g2l[g.bus_idx];
        if lb != usize::MAX { if g.status { has_gen[lb] = true; } let mut ng = g.clone(); ng.bus_idx = lb; gens.push(ng); gen_orig.push(gi); }
    }
    let ref_loc = g2l[isl.ref_bus];
    for (loc, b) in buses.iter_mut().enumerate() { if loc == ref_loc { b.bus_type = BusType::Ref; } else if b.bus_type == BusType::Ref { b.bus_type = if has_gen[loc] { BusType::Pv } else { BusType::Pq }; } }
    let mut branches: Vec<Branch> = Vec::new();
    for br in &net.branches {
        if !br.status { continue; }
        let (lu, lv) = (g2l[br.from_idx], g2l[br.to_idx]);
        if lu != usize::MAX && lv != usize::MAX { let mut nb = br.clone(); nb.from_idx = lu; nb.to_idx = lv; branches.push(nb); }
    }
    (GridNetwork { name: format!("{}_isl{}", net.name, isl.id), base_mva: net.base_mva, ref_bus_idx: ref_loc, buses, generators: gens, branches, bus_id_to_idx: id_map }, gen_orig)
}
