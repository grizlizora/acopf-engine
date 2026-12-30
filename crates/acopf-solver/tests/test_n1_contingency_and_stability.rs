use acopf_core::{
    parse_matpower_file, verify_solution, Branch, Bus, BusType, GridNetwork, SolverConfig,
    StorageUnit, VerificationConfig,
};
use acopf_solver::island_solver::solve_islanded_acopf;
use acopf_solver::leverage_spectral::{compute_spectral_leverage, quintic_smooth_cutoff};
use acopf_solver::n1_fast_screen::screen_n1_three_tier;
use acopf_solver::series_solver::solve_acopf_series_with_storage;
use acopf_solver::solve_acopf;
use acopf_solver::storage_model::optimize_storage_schedule;
use acopf_solver::tarjan_islands::{diagnose_islands, IslandClass};
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

fn build_barbell_grid(half: &GridNetwork) -> (GridNetwork, usize, usize) {
    let mut net = half.clone();
    let off = half.buses.len();
    let id_off = half.buses.iter().map(|b| b.id).max().unwrap_or(0) + 100;
    for b in &half.buses {
        let mut nb = b.clone(); nb.id += id_off;
        net.bus_id_to_idx.insert(nb.id, net.buses.len()); net.buses.push(nb);
    }
    for g in &half.generators {
        let mut ng = g.clone(); ng.bus_idx += off; ng.bus_id += id_off; net.generators.push(ng);
    }
    for br in &half.branches {
        let mut nbr = br.clone(); nbr.from_idx += off; nbr.to_idx += off;
        nbr.from_id += id_off; nbr.to_id += id_off; net.branches.push(nbr);
    }
    let bridge_idx = net.branches.len();
    let (g_ser, b_ser) = Branch::series_admittance(0.02, 0.08);
    net.branches.push(Branch {
        from_idx: 3, to_idx: off + 3, from_id: net.buses[3].id, to_id: net.buses[off + 3].id,
        r: 0.02, x: 0.08, b: 0.01, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 2.0, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
    });
    let dead_bus_idx = net.buses.len();
    let dead_id = id_off * 2 + 1;
    net.bus_id_to_idx.insert(dead_id, dead_bus_idx);
    net.buses.push(Bus { id: dead_id, bus_type: BusType::Pq, pd: 0.25, qd: 0.05, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 });
    let dead_bridge_idx = net.branches.len();
    net.branches.push(Branch {
        from_idx: 1, to_idx: dead_bus_idx, from_id: net.buses[1].id, to_id: dead_id,
        r: 0.01, x: 0.05, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 1.0, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
    });
    (net, bridge_idx, dead_bridge_idx)
}

#[test]
fn p4_barbell_bridge_leverage_islanding_surplus_deficit_and_parallel() {
    let c14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let (barbell, bridge_e, dead_e) = build_barbell_grid(&c14);

    // 1. Tarjan iterative bridges + parallel branch is NOT a bridge + leverage l_e == 1.0 on bridges
    let topo = diagnose_islands(&barbell);
    assert!(topo.bridges[bridge_e] && topo.bridges[dead_e]);
    let mut par_barbell = barbell.clone();
    let dup = par_barbell.branches[bridge_e].clone();
    par_barbell.branches.push(dup);
    assert!(!diagnose_islands(&par_barbell).bridges[bridge_e], "parallel tie-line must NOT be a bridge");

    let spec = compute_spectral_leverage(&barbell, 0.15, 42);
    assert!((spec.leverage_scores[bridge_e] - 1.0).abs() < 1e-6 && (spec.leverage_scores[dead_e] - 1.0).abs() < 1e-6);
    assert!(spec.leverage_scores[0] < 0.99 && (quintic_smooth_cutoff(0.0, 0.15) - 1.0).abs() < 1e-12);

    // 2. C7: Live solve_acopf automatically detects & solves disconnected 2-island grid (GS-1 feasible!)
    let mut split = barbell.clone();
    split.branches[bridge_e].status = false;
    let live_isl = solve_acopf(&split, &SolverConfig::default()).unwrap();
    assert_eq!(live_isl.metrics.warmstart_gate, "p4_islanded");
    assert!(verify_solution(&split, &live_isl, VerificationConfig::default()).feasible);

    // 3. Dead + Deficit + Surplus (soft generation curtailment, NO crash!) + QDeficit island classes
    let mut dead_split = barbell.clone();
    dead_split.branches[dead_e].status = false;
    let dead_sol = solve_islanded_acopf(&dead_split, &SolverConfig::default(), 10_000.0).unwrap();
    assert!(dead_sol.islands.iter().any(|e| e.info.class == IslandClass::Dead) && (dead_sol.total_voll_cost - 2500.0).abs() < 1e-6);

    let mut surp = split.clone();
    for g in &mut surp.generators { if g.bus_idx >= c14.buses.len() && g.status { g.pmin = g.pmax * 0.95; } }
    let surp_sol = solve_islanded_acopf(&surp, &SolverConfig::default(), 10_000.0).unwrap();
    assert!(surp_sol.islands.iter().any(|e| e.info.class == IslandClass::Surplus && e.curtailed_mw > 0.0 && e.feasible),
        "Surplus island must use soft curtailment, not crash");

    let mut def_q = split.clone();
    for b in &mut def_q.buses[c14.buses.len()..] { b.pd *= 4.0; }
    let def_sol = solve_islanded_acopf(&def_q, &SolverConfig::default(), 10_000.0).unwrap();
    assert!(def_sol.islands.iter().any(|e| e.info.class == IslandClass::Deficit && e.shed_fraction > 0.0));

    let mut qdef = split.clone();
    for b in &mut qdef.buses[c14.buses.len()..] { b.qd = 5.0; }
    assert!(diagnose_islands(&qdef).islands.iter().any(|i| i.class == IslandClass::QDeficit));

    // 4. C8: O(N+E) 3-tier N-1 screening reusing single Laplacian
    let screened = screen_n1_three_tier(&barbell, 4, &SolverConfig::default(), 10_000.0).unwrap();
    assert_eq!(screened.len(), 4);
    assert!(screened[0].is_bridge && screened[0].n_islands_post == 2 && screened[0].feasible);
    assert!(screened.iter().any(|s| !s.is_bridge));
}

#[test]
fn h2_storage_pseudo_huber_derivatives_and_negative_price_series() {
    let unit = StorageUnit {
        bus_idx: 3, p_min: -0.5, p_max: 0.5, e_min: 0.1, e_max: 1.5, e_init: 0.8,
        eta_charge: 0.90, eta_discharge: 0.90, delta_huber: 1e-2, dt_hours: 1.0,
    };
    let eps = 1e-6;
    for &p in &[-0.4, -0.02, 0.0, 0.02, 0.4] {
        let ev = unit.eval_huber(p);
        let fd1 = (unit.eval_huber(p + eps).value - unit.eval_huber(p - eps).value) / (2.0 * eps);
        let fd2 = (unit.eval_huber(p + eps).grad - unit.eval_huber(p - eps).grad) / (2.0 * eps);
        assert!((ev.grad - fd1).abs() < 1e-7 && (ev.hess - fd2).abs() < 1e-5 && ev.hess > 0.0);
    }

    let (p_disp, soc, max_viol) = optimize_storage_schedule(&unit, &[-50.0, -10.0, 40.0, 80.0]);
    assert!(p_disp[0] < 0.0 && p_disp[3] > 0.0 && max_viol < 1e-9);
    for t in 0..4 { assert!((soc[t + 1] - unit.next_soc(soc[t], p_disp[t])).abs() < 1e-12); }

    // C6: Live multi-period AC-OPF with negative-LMP hour 0 -> MUST charge (p < 0) at t=0, discharge (p > 0) at t=3!
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let mut grids = Vec::new();
    for (t, &scale) in [0.85, 0.95, 1.05, 1.20].iter().enumerate() {
        let mut g = base14.clone();
        for b in &mut g.buses { b.pd *= scale; b.qd *= scale; }
        if t == 0 {
            for gen in &mut g.generators { gen.c2_pu = 0.0; gen.c1_pu = -100.0; }
        } else if t == 3 {
            for gen in &mut g.generators { gen.c1_pu *= 3.0; }
        }
        grids.push(g);
    }
    let traj = solve_acopf_series_with_storage(&grids, &[unit.clone()], &SolverConfig::default(), true).unwrap();
    assert_eq!(traj.solutions.len(), 4);
    assert!(traj.p_dispatch[0][0] < -1e-3, "storage MUST charge (p < 0) at negative LMP: {:?}", traj.p_dispatch[0]);
    assert!(traj.p_dispatch[0][3] > 1e-3, "storage MUST discharge (p > 0) at peak LMP: {:?}", traj.p_dispatch[0]);
    assert!(traj.max_soc_violation <= 1e-8, "final damped SoC violation {}", traj.max_soc_violation);
    let vcfg = VerificationConfig::default();
    for t in 0..4 {
        let mut g_net = grids[t].clone();
        g_net.buses[unit.bus_idx].pd -= traj.p_dispatch[0][t];
        let rep = verify_solution(&g_net, &traj.solutions[t], vcfg);
        assert!(rep.feasible, "period {t} GS-1 failed: {:?} metrics={:?}", rep.failure_reasons, traj.solutions[t].metrics);
    }
}
