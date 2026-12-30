use acopf_core::{parse_matpower_file, verify_solution, Branch, Bus, BusType, GridNetwork, SolverConfig, StorageUnit, VerificationConfig};
use acopf_solver::series_solver::{solve_acopf_series, solve_acopf_series_with_storage};
use acopf_solver::storage_model::optimize_storage_schedule;
use acopf_solver::td_arena::detect_radial_arena_fast;
use acopf_solver::td_compress::{solve_with_td_envelope, CoreSolveCache};
use acopf_solver::td_envelope::{detect_radial_feeders, SweepWorkspace};
use acopf_solver::td_reconstruct::{build_compressed_core_arena, unpack_bad_feeders_arena};
use acopf_solver::td_sweep::sweep_tau_warm_iters;
use acopf_solver::solve_acopf;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

fn attach_radial(base: &GridNetwork, n_feeders: usize, depth: usize, pd_base: f64) -> GridNetwork {
    let (mut net, mut next_id) = (base.clone(), base.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1);
    let attach: Vec<usize> = (0..base.buses.len()).filter(|&i| i != base.ref_bus_idx).collect();
    let (g_ser, b_ser) = Branch::series_admittance(0.004, 0.008);
    for f in 0..n_feeders {
        let mut parent = attach[f % attach.len()];
        for d in 0..depth {
            let (idx, id) = (net.buses.len(), next_id); next_id += 1; net.bus_id_to_idx.insert(id, idx);
            net.buses.push(Bus { id, bus_type: BusType::Pq, pd: pd_base / ((d + 1) as f64), qd: 0.25 * pd_base / ((d + 1) as f64), gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66 });
            net.branches.push(Branch { from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id, r: 0.004, x: 0.008, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true });
            parent = idx;
        }
    }
    net
}

#[test]
fn phase9e_invert_huber_waterfilling_eta_c_and_shared_bus_storage() {
    let unit = StorageUnit { bus_idx: 3, p_min: -0.6, p_max: 0.6, e_min: 0.4, e_max: 0.7, e_init: 0.55, eta_charge: 0.88, eta_discharge: 0.92, delta_huber: 1e-2, dt_hours: 1.0 };
    for &p in &[-0.55, -0.1, -1e-5, 0.0, 1e-5, 0.1, 0.55] {
        assert!((unit.invert_huber(unit.eval_huber(p).value) - p).abs() < 1e-12);
    }
    let prices = [-40.0, -35.0, -30.0, 90.0, 95.0, 100.0, -25.0, 80.0];
    let (p, soc, max_viol) = optimize_storage_schedule(&unit, &prices);
    assert!(max_viol <= 1e-11 && (soc[0] - soc[prices.len()]).abs() < 1e-6 && p[0] < -0.05 && p[5] > 0.05);

    // 10E.2: Low eta_charge = 0.15 bisection upper bound + cyclic SoC exactness
    let low_eta = StorageUnit { eta_charge: 0.15, eta_discharge: 0.90, e_min: 0.1, e_max: 0.9, e_init: 0.5, ..unit.clone() };
    let (p_lo, soc_lo, v_lo) = optimize_storage_schedule(&low_eta, &[-20.0, -10.0, 80.0, 120.0]);
    assert!(v_lo <= 1e-11 && (soc_lo[0] - soc_lo[4]).abs() < 1e-6 && p_lo[0] < -0.05 && p_lo[3] > 0.05);

    // 10E.2: Excess-charge trimming for e_end == e_start preserves profitable positive-price discharges!
    let (p_ex, soc_ex, v_ex) = optimize_storage_schedule(&unit, &[-50.0, -40.0, -30.0, -20.0, 60.0]);
    assert!(v_ex <= 1e-11 && (soc_ex[0] - soc_ex[5]).abs() < 1e-6);
    assert!(p_ex[4] > 0.05, "profitable discharge at pi=+60 must be preserved: {p_ex:?}");
    assert!(p_ex[0] < p_ex[3] + 1e-6, "charging should prefer most negative price: {p_ex:?}");

    // Two storage units sharing the SAME bus + n_st == 0 fast path + non-empty outputs
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let grids: Vec<_> = [0.90, 1.00, 1.15].iter().map(|&sc| { let mut g = base14.clone(); for b in &mut g.buses { b.pd *= sc; b.qd *= sc; } g }).collect();
    let cfg = SolverConfig::default();
    let empty = solve_acopf_series_with_storage(&grids, &[], &cfg, true).unwrap();
    assert!(empty.converged && empty.outer_iters == 1 && empty.solutions.len() == 3);
    assert!(!empty.solutions[0].branch_flows.is_empty() && !empty.solutions[0].lmp_p_per_mwh.is_empty());

    let u2 = StorageUnit { p_min: -0.25, p_max: 0.25, e_min: 0.2, e_max: 0.8, e_init: 0.5, ..unit.clone() };
    let traj = solve_acopf_series_with_storage(&grids, &[unit.clone(), u2], &cfg, true).unwrap();
    assert_eq!(traj.solutions.len(), 3);
    assert!(traj.max_soc_violation <= 1e-8);
    for t in 0..3 {
        assert!(!traj.solutions[t].branch_flows.is_empty() && !traj.solutions[t].lmp_p_per_mwh.is_empty());
        let mut g_chk = grids[t].clone();
        g_chk.buses[unit.bus_idx].pd -= traj.p_dispatch[0][t] + traj.p_dispatch[1][t];
        assert!(verify_solution(&g_chk, &traj.solutions[t], VerificationConfig::default()).feasible);
    }
}

#[test]
fn phase10e_td_warm_fbs_cache_and_unpack_parity() {
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let net = attach_radial(&base14, 13, 4, 0.002);
    let feeders = detect_radial_feeders(&net);
    let f0 = &feeders[0];
    let m = f0.nodes.len();
    let (mut vr, mut vi, mut rp, mut ws) = (vec![0.0; m], vec![0.0; m], (0.0, 0.0), SweepWorkspace::default());

    // Cold sweep -> pure phase rotation Δθ = 0.35 MUST converge in exactly 1 FBS iter!
    let _ = sweep_tau_warm_iters(&net, f0, 1.02, 0.10, &mut vr, &mut vi, &mut rp, &mut ws);
    let (_, _, it_rot) = sweep_tau_warm_iters(&net, f0, 1.02, 0.45, &mut vr, &mut vi, &mut rp, &mut ws);
    assert_eq!(it_rot, 1, "pure phase rotation Δθ=0.35 must take 1 warm FBS iter");
    // Realistic FAS root shift (ΔV=1e-6, Δθ=1e-4) MUST converge in <= 2 FBS iters (< cold start)!
    let (_, _, it_fas) = sweep_tau_warm_iters(&net, f0, 1.020001, 0.4501, &mut vr, &mut vi, &mut rp, &mut ws);
    assert!(it_fas <= 2, "FAS root perturbation must take <= 2 warm FBS iters, got {it_fas}");

    // Verify CoreSolveCache.model.is_some() & last_sol.is_some() on fas_it >= 1
    let (hits_model, hits_last) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let cfg = SolverConfig::default();
    let sol = solve_with_td_envelope(&net, &cfg, |c, cc, _comp, prev, cache: &mut CoreSolveCache| {
        if cache.model.is_some() { hits_model.fetch_add(1, Ordering::Relaxed); }
        if prev.is_some() { hits_last.fetch_add(1, Ordering::Relaxed); }
        let s = solve_acopf(c, cc)?;
        if cache.model.is_none() { cache.model = Some(acopf_solver::nlp_model::AcOpfModel::new(c).into_data()); }
        Ok(s)
    }).unwrap().unwrap();
    assert!(hits_model.load(Ordering::Relaxed) >= 1 && hits_last.load(Ordering::Relaxed) >= 1);
    assert!(verify_solution(&net, &sol, VerificationConfig::default()).feasible);

    // unpack_bad_feeders_arena warm-extends last_sol in-place with matching bus/branch/kkt lengths
    let arena = detect_radial_arena_fast(&net).unwrap();
    let active: Vec<usize> = (0..arena.n_feeders()).collect();
    let (mut core_net, mut o2c, mut c2o, mut cb2o) = build_compressed_core_arena(&net, &arena, &active);
    let mut c_sol = solve_acopf(&core_net, &cfg).unwrap();
    let (vm_all, va_all) = (vec![1.01; arena.nodes.len()], vec![0.0; arena.nodes.len()]);
    unpack_bad_feeders_arena(&net, &mut core_net, &mut o2c, &mut c2o, &mut cb2o, &arena, &[0], Some(&mut c_sol), &vm_all, &va_all);
    assert_eq!(c_sol.vm.len(), core_net.buses.len());
    assert_eq!(c_sol.kkt.as_ref().unwrap().lambda_p.len(), core_net.buses.len());
    assert_eq!(c_sol.kkt.as_ref().unwrap().lambda_th_f.len(), core_net.branches.len());
}

#[test]
fn phase10e_series_dual_warmstart_and_p5_delegation() {
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let grids: Vec<_> = [0.94, 0.98, 1.02, 1.06].iter().map(|&sc| {
        let mut g = base14.clone(); for b in &mut g.buses { b.pd *= sc; b.qd *= sc; } g
    }).collect();
    let mut cfg = SolverConfig::default(); cfg.enable_fas_warmstart = false; cfg.enable_td_envelope = false;
    let cold_iters: usize = grids.iter().map(|g| solve_acopf(g, &cfg).unwrap().metrics.iterations_ipm).sum();
    let warm_sols = solve_acopf_series(&grids, &cfg, true).unwrap();
    let warm_iters: usize = warm_sols.iter().map(|s| s.metrics.iterations_ipm).sum();
    assert!(warm_iters < cold_iters, "dual warm-start series iters ({warm_iters}) must beat cold ({cold_iters})");
    for s in &warm_sols { assert!(!s.lmp_p_per_mwh.is_empty() && !s.branch_flows.is_empty()); }

    // nb > 500 P5 delegation inside solve_acopf_series
    let td_600 = attach_radial(&base14, 150, 4, 0.0005);
    assert!(td_600.buses.len() > 500);
    let mut td_600_b = td_600.clone(); for b in &mut td_600_b.buses { b.pd *= 1.02; b.qd *= 1.02; }
    let s_td = solve_acopf_series(&[td_600.clone(), td_600_b.clone()], &SolverConfig::default(), true).unwrap();
    assert_eq!(s_td[0].metrics.td_compressed_buses, 600);
    assert!(!s_td[0].lmp_p_per_mwh.is_empty() && !s_td[0].branch_flows.is_empty());
    assert!(verify_solution(&td_600, &s_td[0], VerificationConfig::default()).feasible);
    assert!(verify_solution(&td_600_b, &s_td[1], VerificationConfig::default()).feasible);
}
