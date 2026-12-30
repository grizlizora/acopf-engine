use acopf_core::{
    parse_matpower_file, pglib_case_path, verify_solution, Branch, Bus, BusType, GridNetwork,
    SolveStatus, SolverConfig, StorageUnit, VerificationConfig,
};
use acopf_solver::series_solver::{solve_acopf_series, solve_acopf_series_with_storage, solve_acopf_series_with_sym};
use acopf_solver::storage_model::optimize_storage_schedule;
use acopf_solver::storage_proj::project_cyclic_u;
use acopf_solver::td_arena::detect_radial_arena_fast;
use acopf_solver::td_envelope::{RadialNode, SweepWorkspace};
use acopf_solver::td_reconstruct::verify_and_to_polar_slice;
use acopf_solver::td_soa_pack::pack_and_envelope_soa;
use acopf_solver::td_sweep::sweep_tau_warm_slice;
use acopf_solver::td_sweep_soa::{sweep_tau_warm_soa, verify_and_to_polar_soa_inplace};
use acopf_solver::solve_acopf;

fn attach_radial(base: &GridNetwork, n_feeders: usize, depth: usize, with_shunts: bool) -> GridNetwork {
    let (mut net, mut next_id) = (base.clone(), base.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1);
    let attach: Vec<usize> = (0..base.buses.len()).filter(|&i| i != base.ref_bus_idx).collect();
    let (g_ser, b_ser) = Branch::series_admittance(0.004, 0.008);
    for f in 0..n_feeders {
        let mut parent = attach[f % attach.len()];
        for d in 0..depth {
            let (idx, id) = (net.buses.len(), next_id); next_id += 1; net.bus_id_to_idx.insert(id, idx);
            let (gs, bs, bch) = if with_shunts { (1e-4, 2e-4, 3e-4) } else { (0.0, 0.0, 0.0) };
            net.buses.push(Bus { id, bus_type: BusType::Pq, pd: 0.001 / ((d + 1) as f64), qd: 0.0003 / ((d + 1) as f64), gs, bs, vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66 });
            net.branches.push(Branch { from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id, r: 0.004, x: 0.008, b: bch, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true });
            parent = idx;
        }
    }
    net
}

#[test]
fn m6_soa_u1_gauge_skip_and_exact_parity_with_and_without_shunts() {
    let base14 = parse_matpower_file(pglib_case_path("pglib_opf_case14_ieee.m")).unwrap();
    for with_shunts in [false, true] {
        let net = attach_radial(&base14, 10, 4, with_shunts);
        let mut arena = detect_radial_arena_fast(&net).unwrap();
        let soa = pack_and_envelope_soa(&net, &mut arena);
        assert_eq!(soa.has_shunts, with_shunts);
        let (a0, a1) = (arena.offsets[0], arena.offsets[1]);
        let (m, n_rc) = (a1 - a0, arena.n_root_children[0] as usize);
        let rnodes: Vec<RadialNode> = arena.feeder_nodes(0).iter().map(|nd| {
            let parent_local_idx = (nd.parent_local != u32::MAX).then_some(nd.parent_local as usize);
            let parent_bus = parent_local_idx.map_or(arena.root_bus[0], |pk| arena.feeder_nodes(0)[pk].bus_idx as usize);
            RadialNode { bus_idx: nd.bus_idx as usize, parent_bus, branch_idx: nd.branch_idx as usize, parent_local_idx }
        }).collect();
        let (mut vr_s, mut vi_s, mut rp_s, mut ws_s) = (vec![0.0; m], vec![0.0; m], (0.0, 0.0), SweepWorkspace::default());
        let (mut vr_a, mut vi_a, mut rv_a, mut tau_a, mut ws_a) = (vec![0.0; m], vec![0.0; m], 0.0, (0.0, 0.0), SweepWorkspace::default());
        let (v_root, th_root) = (1.03, -0.42);
        let (tp_s, tq_s, _) = sweep_tau_warm_slice(&net, arena.root_bus[0], &rnodes, arena.p_eq_lin[0], arena.q_eq_lin[0], v_root, th_root, &mut vr_s, &mut vi_s, &mut rp_s, &mut ws_s);
        let (tp_a, tq_a, it1) = sweep_tau_warm_soa(&soa, a0, m, n_rc, arena.p_eq_lin[0], arena.q_eq_lin[0], v_root, &mut vr_a, &mut vi_a, &mut rv_a, &mut tau_a, &mut ws_a);
        assert!(it1 >= 1 && (tp_s - tp_a).abs() < 1e-13 && (tq_s - tq_a).abs() < 1e-13);
        // U(1) gauge-invariance skip: same v_root (any theta_root!) MUST execute 0 FBS iterations
        let (tp_skip, tq_skip, it_skip) = sweep_tau_warm_soa(&soa, a0, m, n_rc, arena.p_eq_lin[0], arena.q_eq_lin[0], v_root, &mut vr_a, &mut vi_a, &mut rv_a, &mut tau_a, &mut ws_a);
        assert_eq!(it_skip, 0);
        assert_eq!((tp_skip.to_bits(), tq_skip.to_bits()), (tp_a.to_bits(), tq_a.to_bits()));

        let (mut vm_s, mut va_s) = (vec![0.0; m], vec![0.0; m]);
        ws_s.ensure(m); ws_a.ensure(m);
        let (_, _, vio_s, mis_s) = verify_and_to_polar_slice(&net, &rnodes, v_root, th_root, &vr_s, &vi_s, &mut vm_s, &mut va_s, &mut ws_s.p_bal[..m], &mut ws_s.q_bal[..m]);
        let (vio_a, mis_a) = verify_and_to_polar_soa_inplace(&soa, a0, m, v_root, th_root, &mut vr_a, &mut vi_a, &mut ws_a);
        assert!((vio_s - vio_a).abs() < 1e-13 && (mis_s - mis_a).abs() < 1e-13);
        for k in 0..m { assert!((vm_s[k] - vr_a[k]).abs() < 1e-13 && (va_s[k] - vi_a[k]).abs() < 1e-13); }
    }
}

#[test]
fn m6_disconnected_radial_island_falls_back_cleanly() {
    let base14 = parse_matpower_file(pglib_case_path("pglib_opf_case14_ieee.m")).unwrap();
    let mut net = attach_radial(&base14, 15, 4, false);
    // Attach an isolated 4-bus unpowered radial tree component (no generator/ref bus!)
    let mut next_id = net.buses.iter().map(|b| b.id).max().unwrap() + 1;
    let (g_ser, b_ser) = Branch::series_admittance(0.005, 0.01);
    let mut prev = usize::MAX;
    for _ in 0..4 {
        let (idx, id) = (net.buses.len(), next_id); next_id += 1; net.bus_id_to_idx.insert(id, idx);
        net.buses.push(Bus { id, bus_type: BusType::Pq, pd: 0.01, qd: 0.002, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 12.66 });
        if prev != usize::MAX {
            net.branches.push(Branch { from_idx: prev, to_idx: idx, from_id: net.buses[prev].id, to_id: id, r: 0.005, x: 0.01, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.5, angmax_rad: 0.5, status: true });
        }
        prev = idx;
    }
    // Deferred core connectivity check MUST catch the isolated tree and route to islanded solver (not silent T&D bypass)
    let sol = solve_acopf(&net, &SolverConfig::default()).unwrap();
    assert_eq!(sol.metrics.td_compressed_buses, 0);
    assert_eq!(sol.metrics.warmstart_gate, "p4_islanded");
}

#[test]
fn m6_t96_cyclic_storage_kkt_monotone_and_td_series_sym_reuse() {
    let unit = StorageUnit { bus_idx: 3, p_min: -0.5, p_max: 0.5, e_min: 0.2, e_max: 0.8, e_init: 0.5, eta_charge: 0.90, eta_discharge: 0.92, delta_huber: 1e-2, dt_hours: 0.25 };
    // T = 96 (exceeds old depth=12 recursion cap!) with oscillating prices triggering many SoC hits
    let prices: Vec<f64> = (0..96).map(|t| 40.0 + 60.0 * ((t as f64) * 0.35).sin() + 15.0 * ((t as f64) * 0.11).cos()).collect();
    let (p, soc, max_viol) = optimize_storage_schedule(&unit, &prices);
    assert_eq!((p.len(), soc.len()), (96, 97));
    assert!(max_viol <= 1e-11, "T=96 cyclic SoC violation={max_viol:.3e}");
    assert!((soc[0] - soc[96]).abs() <= 1e-11, "T=96 cyclic closure failed: {} vs {}", soc[0], soc[96]);
    let u_rand: Vec<f64> = (0..96).map(|t| 0.3 * ((t as f64) * 0.41).cos()).collect();
    let u_proj = project_cyclic_u(&unit, &u_rand);
    assert!(u_proj.iter().sum::<f64>().abs() <= 1e-12);

    // Coupled AC-OPF series with storage achieves strictly lower or equal total cost than zero-storage baseline
    let base14 = parse_matpower_file(pglib_case_path("pglib_opf_case14_ieee.m")).unwrap();
    let grids: Vec<_> = [0.80, 0.95, 1.25, 1.10].iter().map(|&sc| {
        let mut g = base14.clone(); for b in &mut g.buses { b.pd *= sc; b.qd *= sc; } g
    }).collect();
    let cfg = SolverConfig::default();
    let base_cost: f64 = solve_acopf_series(&grids, &cfg, true).unwrap().iter().map(|s| s.metrics.objective_cost).sum();
    let u14 = StorageUnit { bus_idx: 3, p_min: -0.25, p_max: 0.25, e_min: 0.2, e_max: 0.8, e_init: 0.5, eta_charge: 0.92, eta_discharge: 0.92, delta_huber: 1e-2, dt_hours: 1.0 };
    let traj = solve_acopf_series_with_storage(&grids, &[u14.clone()], &cfg, true).unwrap();
    let st_cost: f64 = traj.solutions.iter().map(|s| s.metrics.objective_cost).sum();
    assert!(traj.max_soc_violation <= 1e-10 && (traj.soc[0][0] - traj.soc[0][4]).abs() <= 1e-10);
    assert!(st_cost <= base_cost + 1e-6, "storage must not increase cost: {st_cost} > {base_cost}");

    // T&D series_solver reuses shared_sym across load-varying periods and respects populate_outputs
    let td0 = attach_radial(&base14, 20, 4, false);
    let mut td1 = td0.clone(); for b in &mut td1.buses { b.pd *= 1.03; b.qd *= 1.03; }
    let (mut sym, mut topo) = (None, None);
    let sols = solve_acopf_series_with_sym(&[td0.clone(), td1.clone()], &cfg, true, &mut sym, &mut topo, false).unwrap();
    assert!(sym.is_some(), "T&D series_solver must populate and reuse shared_sym");
    assert_eq!(sols[0].metrics.status, SolveStatus::Optimal);
    assert!(sols[0].branch_flows.is_empty(), "populate_outputs=false must skip branch_flows");
    assert!(verify_solution(&td0, &sols[0], VerificationConfig::default()).feasible);
    assert!(verify_solution(&td1, &sols[1], VerificationConfig::default()).feasible);
}
