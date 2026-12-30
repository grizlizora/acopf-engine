use acopf_core::{
    parse_matpower_file, verify_solution, Branch, Bus, BusType, GridNetwork, SolverConfig,
    VerificationConfig,
};
use acopf_solver::{
    compute_hv_loss_shift_matrix, detect_radial_feeders, solve_acopf, solve_acopf_series,
    KolafaAspcPredictor,
};
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

fn attach_radial_feeders(base: &GridNetwork, n_feeders: usize, depth: usize, pd_base: f64) -> GridNetwork {
    let mut net = base.clone();
    let mut next_id = net.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let attach: Vec<usize> = (0..base.buses.len()).filter(|&i| i != base.ref_bus_idx).collect();
    for f in 0..n_feeders {
        let mut parent = attach[f % attach.len()];
        for d in 0..depth {
            let (idx, id) = (net.buses.len(), next_id);
            next_id += 1;
            net.bus_id_to_idx.insert(id, idx);
            net.buses.push(Bus {
                id, bus_type: BusType::Pq, pd: pd_base / ((d + 1) as f64), qd: 0.25 * pd_base / ((d + 1) as f64),
                gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66,
            });
            let (g_ser, b_ser) = Branch::series_admittance(0.004, 0.008);
            net.branches.push(Branch {
                from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id,
                r: 0.004, x: 0.008, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0,
                rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
            });
            parent = idx;
        }
    }
    net
}

#[test]
fn p5_hv_non_negative_and_stressed_feeder_triggers_lazy_disaggregation() {
    let base = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    // 13 feeders of depth 4 (52 radial buses): stress feeder #0 with tight thermal limit & heavy load
    // so Lazy Disaggregation MUST unpack feeder #0 while keeping the other 12 feeders (48 buses) compressed!
    let mut net = attach_radial_feeders(&base, 13, 4, 0.002);
    let feeders = detect_radial_feeders(&net);
    assert!(!feeders.is_empty());
    let hv = compute_hv_loss_shift_matrix(&net, &feeders[0]);
    for row in &hv { for &val in row { assert!(val >= -1e-15); } }
    // Gap-band Lazy Disaggregation case: leaf shunt capacitor (`bs = 0.25`) draws `Q ~ bs*V^2`.
    // At natural root V~1.055, |S| = 0.278 > rate_a = 0.26 -> td_sweep detects thermal violation
    // -> Lazy Disaggregation unpacks ONLY that feeder (48/52 remain compressed) and lowers V_root!
    let target = feeders.iter().find(|f| f.root_bus == 13).unwrap_or(&feeders[0]);
    let leaf_bus = target.nodes.last().unwrap().bus_idx;
    let first_br = target.nodes[0].branch_idx;
    net.buses[leaf_bus].bs = 0.25;
    net.branches[first_br].rate_a = 0.26;

    let mut cfg_on = SolverConfig::default();
    cfg_on.enable_fas_warmstart = false; // Decoupled GS-4 P5 ablation (H4 OFF in both runs)
    let mut cfg_off = cfg_on.clone();
    cfg_off.enable_td_envelope = false;
    let sol_on = solve_acopf(&net, &cfg_on).expect("solve stressed T&D (P5 ON)");
    let sol_off = solve_acopf(&net, &cfg_off).expect("solve stressed T&D (P5 OFF)");
    assert_eq!(sol_on.metrics.td_compressed_buses, 48, "1 feeder of 4 must unpack");
    assert_eq!(sol_off.metrics.td_compressed_buses, 0);
    let vcfg = VerificationConfig { tol_power: 1e-9, tol_bounds: 1e-7, tol_thermal: 1e-7, tol_angle: 1e-7 };
    let (r_on, r_off) = (verify_solution(&net, &sol_on, vcfg), verify_solution(&net, &sol_off, vcfg));
    assert!(r_on.feasible && r_off.feasible, "GS-1 failed: on={:?} off={:?}", r_on.failure_reasons, r_off.failure_reasons);
    assert!((r_on.total_cost - r_off.total_cost).abs() / r_off.total_cost < 1e-4);
}

#[test]
fn h4_live_kolafa_series_damped_and_undamped() {
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let mut grids = Vec::new();
    for step in 0..6 {
        let mut g = base14.clone();
        let scale = 0.95 + 0.015 * (step as f64);
        for b in &mut g.buses { b.pd *= scale; b.qd *= scale; }
        if step == 5 { g.branches[4].status = false; } // Topology change triggers safe reset
        grids.push(g);
    }
    let cfg = SolverConfig::default();
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    for &damped in &[true, false] {
        let sols = solve_acopf_series(&grids, &cfg, damped).expect("kolafa series");
        assert_eq!(sols.len(), 6);
        for (k, (g, s)) in grids.iter().zip(&sols).enumerate() {
            assert!(verify_solution(g, s, vcfg).feasible, "series step {k} (damped={damped}) infeasible");
        }
        assert!(sols[4].metrics.warmstart_gate.starts_with("kolafa_"));
    }
}

#[test]
fn h4_honest_ablation_case118_counts_coarse_iters() {
    let c118 = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let mut cfg_cold = SolverConfig::default();
    cfg_cold.enable_fas_warmstart = false; cfg_cold.enable_td_envelope = false;
    let mut cfg_h4 = SolverConfig::default();
    cfg_h4.enable_td_envelope = false; cfg_h4.enable_fas_warmstart = true; cfg_h4.fas_min_buses = 40;
    let (s_cold, s_h4) = std::thread::scope(|s| {
        let h = s.spawn(|| solve_acopf(&c118, &cfg_cold).unwrap());
        let sh = solve_acopf(&c118, &cfg_h4).unwrap(); (h.join().unwrap(), sh)
    });
    let (r_cold, r_h4) = (verify_solution(&c118, &s_cold, vcfg), verify_solution(&c118, &s_h4, vcfg));
    assert!(r_cold.feasible && r_h4.feasible);
    assert!((r_cold.total_cost - 97214.0).abs() / 97214.0 < 1e-3);
    assert!((r_h4.total_cost - 97214.0).abs() / 97214.0 < 1e-3);
    assert!(s_h4.metrics.iterations_coarse_ipm > 0, "coarse iterations must be counted transparently");
}

#[test]
fn kolafa_predictor_o_dt5_accuracy_and_topology_reset() {
    let mut pred = KolafaAspcPredictor::new(6);
    let (topo_a, dt) = (0x1111_u64, 0.05);
    for step in 0..5 {
        let t = (step as f64) * dt;
        let y = 1.0 + 2.0 * t - 0.5 * t * t + 0.3 * t.powi(3) - 0.1 * t.powi(4);
        pred.push(vec![y, t.sin()], topo_a);
    }
    let t5 = 5.0 * dt;
    let y5 = 1.0 + 2.0 * t5 - 0.5 * t5 * t5 + 0.3 * t5.powi(3) - 0.1 * t5.powi(4);
    let p_lag = pred.predict(topo_a, false).unwrap();
    assert!((p_lag[0] - y5).abs() < 1e-12 && (p_lag[1] - t5.sin()).abs() < 1e-6);
    assert!(pred.predict(0x2222, true).is_none());
    pred.push(vec![1.0, 0.0], 0x2222);
    assert_eq!((pred.resets, pred.history_len()), (1, 1));
}

#[test]
#[ignore = "Tier 2/3 release scale test — run with cargo test --release -- --ignored"]
fn release_scale_50k_td_and_case1354_pegase() {
    let base14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let td_50k = attach_radial_feeders(&base14, 10_000, 5, 0.000015);
    let sol_td = solve_acopf(&td_50k, &SolverConfig { tol_feasibility: 5e-12, tol_optimality: 1e-10, ..SolverConfig::default() }).expect("50k T&D");
    assert_eq!(sol_td.metrics.td_compressed_buses, 50_000);
    let rep_td = verify_solution(&td_50k, &sol_td, VerificationConfig { tol_power: 1e-11, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 });
    assert!(rep_td.feasible, "50k T&D failed: worst_bus={} core_pq=({:.2e},{:.2e}) ver_pq=({:.2e},{:.2e})", rep_td.worst_bus_id, sol_td.metrics.max_p_mismatch, sol_td.metrics.max_q_mismatch, rep_td.max_p_mismatch, rep_td.max_q_mismatch);
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let c1354 = parse_matpower_file(pglib_path("pglib_opf_case1354_pegase.m")).unwrap();
    let rep_1354 = verify_solution(&c1354, &solve_acopf(&c1354, &SolverConfig::default()).expect("case1354"), vcfg);
    assert!(rep_1354.feasible && (rep_1354.total_cost - 1_258_800.0).abs() / 1_258_800.0 < 5e-3);
}
