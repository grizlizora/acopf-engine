use acopf_core::{
    from_json_str, load_grid_str, parse_psse_raw_str, populate_user_outputs, solution_to_csv,
    verify_solution, AcOpfSolution, KktTriple, SolveMetrics, SolveStatus, VerificationConfig,
};

const SAMPLE_PSSE_RAW: &str = "\
0, 100.00, 33, 0, 1, 60.00 / PSS/E v33 3-bus sample
TEST 3-BUS SYSTEM
CASE 2026
1, 'SLACK', 138.0, 3, 1, 1, 1, 1.0200, 0.0, 1.10, 0.90
2, 'GEN2',  138.0, 2, 1, 1, 1, 1.0000, -2.0, 1.10, 0.90
3, 'LOAD3', 138.0, 1, 1, 1, 1, 0.9900, -4.0, 1.10, 0.90
0 / END OF BUS DATA, BEGIN LOAD DATA
3, '1', 1, 1, 1, 85.0, 20.0
0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA
3, '1', 1, 0.0, 5.0
0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA
1, '1', 50.0, 10.0, 100.0, -50.0, 1.02, 0, 100.0, 0, 1, 0, 0, 1, 1, 100, 150.0, 10.0
2, '1', 40.0, 10.0, 100.0, -50.0, 1.00, 0, 100.0, 0, 1, 0, 0, 1, 1, 100, 100.0, 10.0
0 / END OF GENERATOR DATA, BEGIN BRANCH DATA
1, 3, '1', 0.01, 0.08, 0.02, 120.0, 120.0, 120.0, 0, 0, 0, 0, 1
2, 3, '1', 0.02, 0.10, 0.02, 120.0, 120.0, 120.0, 0, 0, 0, 0, 1
0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA
1, 2, 0, '1', 1, 1, 1, 0.0, 0.0, 2, '', 1, 1, 1.0
0.005, 0.05, 100.0
1.02, 138.0, 3.0, 150.0, 150.0, 150.0
1.00, 138.0
0 / END OF TRANSFORMER DATA
Q
";

#[test]
fn psse_raw_v33_parser_and_auto_detect_and_csv_export() {
    let net = parse_psse_raw_str(SAMPLE_PSSE_RAW, "sample3").expect("parse .raw");
    assert_eq!((net.buses.len(), net.generators.len(), net.branches.len()), (3, 2, 3));
    assert_eq!(net.ref_bus_idx, 0);
    assert!((net.buses[2].pd - 0.85).abs() < 1e-12 && (net.buses[2].bs - 0.05).abs() < 1e-12);
    assert!((net.branches[2].tap - 1.02).abs() < 1e-12);
    assert!((net.branches[2].shift_rad - 3.0_f64.to_radians()).abs() < 1e-12);

    // Unified load_grid_str auto-detection on .raw
    let net2 = load_grid_str(SAMPLE_PSSE_RAW, None).expect("auto-detect .raw");
    assert_eq!(net2.buses.len(), 3);

    // Populate user outputs (+LMP & branch flows) and export deterministic CSV
    let mut sol = AcOpfSolution {
        vm: vec![1.02, 1.0, 0.99], va: vec![0.0, -0.02, -0.04],
        pg: vec![0.5, 0.4], qg: vec![0.1, 0.1],
        lmp_p_per_mwh: vec![], lmp_q_per_mvar: vec![], branch_flows: vec![],
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0,
        kkt: Some(KktTriple {
            lambda_p: vec![-2000.0, -2100.0, -2200.0], lambda_q: vec![-100.0; 3],
            z_v_low: vec![0.0; 3], z_v_high: vec![0.0; 3], z_pg_low: vec![0.0; 2],
            z_pg_high: vec![0.0; 2], z_qg_low: vec![0.0; 2], z_qg_high: vec![0.0; 2],
            active_mask: vec![], lambda_th_f: vec![0.0; 3], lambda_th_t: vec![0.0; 3],
            lambda_ang_hi: vec![0.0; 3], lambda_ang_lo: vec![0.0; 3],
        }),
        metrics: SolveMetrics {
            status: SolveStatus::Optimal, objective_cost: 1800.0, iterations_coarse_ipm: 0,
            iterations_ipm: 5, iterations_pdas: 0, wall_time_ms: 1.0, max_p_mismatch: 0.0,
            max_q_mismatch: 0.0, max_kkt_residual: 0.0, td_compressed_buses: 0,
            warmstart_gate: "cold_start".into(), woodbury_updates: 0, anti_cycle_rollbacks: 0,
            nnz_l: 0, p6_reflux_drift_i128: 0, p7_snb_activations: 0, p7_min_ipr: 0.0, p7_load_shed_fraction: 0.0,
        },
        dual_certificate: None,
    };
    populate_user_outputs(&net, &mut sol, Some(true));
    assert!((sol.lmp_p_per_mwh[0] - 20.0).abs() < 1e-12 && (sol.lmp_p_per_mwh[2] - 22.0).abs() < 1e-12);
    assert_eq!(sol.branch_flows.len(), 3);
    let csv = solution_to_csv(&net, &sol);
    assert!(csv.starts_with("section,index,id_a,id_b,") && csv.contains("bus,0,1,0,") && csv.contains("branch,2,1,2,"));

    // End-to-end PSS/E .raw -> solve_acopf -> GS-1 verify_solution + solve_acopf_series user outputs
    let cfg = acopf_core::SolverConfig::default();
    let solved = acopf_solver::solve_acopf(&net, &cfg).expect("solve .raw");
    let vrep = verify_solution(&net, &solved, VerificationConfig::default());
    assert!(vrep.feasible, "PSS/E .raw GS-1 failed: {:?}", vrep.failure_reasons);
    assert_eq!(solved.lmp_p_per_mwh.len(), 3);
    assert_eq!(solved.branch_flows.len(), 3);
    assert!(solved.lmp_p_per_mwh.iter().all(|&p| p > 0.0));
    let series = acopf_solver::solve_acopf_series(&[net.clone(), net.clone()], &cfg, true).expect("series .raw");
    assert_eq!(series.len(), 2);
    for s in &series {
        assert!(verify_solution(&net, s, VerificationConfig::default()).feasible);
        assert_eq!(s.lmp_p_per_mwh.len(), 3);
        assert_eq!(s.branch_flows.len(), 3);
    }
}

#[test]
fn verifier_rejects_zero_tap_nan_net_and_pm_non_pu_angles() {
    let mut net = parse_psse_raw_str(SAMPLE_PSSE_RAW, "nan_test").unwrap();
    let sol = AcOpfSolution {
        vm: vec![1.0; 3], va: vec![0.0; 3], pg: vec![0.5, 0.4], qg: vec![0.0; 2],
        lmp_p_per_mwh: vec![], lmp_q_per_mvar: vec![], branch_flows: vec![],
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None,
        metrics: SolveMetrics {
            status: SolveStatus::Optimal, objective_cost: 0.0, iterations_coarse_ipm: 0,
            iterations_ipm: 0, iterations_pdas: 0, wall_time_ms: 0.0, max_p_mismatch: 0.0,
            max_q_mismatch: 0.0, max_kkt_residual: 0.0, td_compressed_buses: 0,
            warmstart_gate: "cold_start".into(), woodbury_updates: 0, anti_cycle_rollbacks: 0,
            nnz_l: 0, p6_reflux_drift_i128: 0, p7_snb_activations: 0, p7_min_ipr: 0.0, p7_load_shed_fraction: 0.0,
        },
        dual_certificate: None,
    };
    net.branches[0].tap = 0.0;
    let rep_tap = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(!rep_tap.feasible && rep_tap.has_nan_or_inf);

    net.branches[0].tap = 1.0;
    net.buses[1].pd = f64::NAN;
    let rep_nan = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(!rep_nan.feasible && rep_nan.has_nan_or_inf);

    // PowerModels JSON with per_unit = false must convert deg -> rad and reject model != 2
    let pm_deg = serde_json::json!({
        "baseMVA": 100.0, "per_unit": false,
        "bus": { "1": {"bus_i": 1, "bus_type": 3, "va": 0.0}, "2": {"bus_i": 2, "bus_type": 1, "va": -15.0} },
        "gen": { "1": {"gen_bus": 1, "model": 2, "cost": [0.0, 20.0, 0.0]} },
        "branch": { "1": {"f_bus": 1, "t_bus": 2, "br_r": 0.01, "br_x": 0.1, "shift": 5.0, "angmin": -30.0, "angmax": 30.0} }
    }).to_string();
    let pm_net = from_json_str(&pm_deg).expect("parse PM non-pu");
    assert!((pm_net.buses[1].va_init - (-15.0_f64).to_radians()).abs() < 1e-12);
    assert!((pm_net.branches[0].shift_rad - 5.0_f64.to_radians()).abs() < 1e-12);
    assert!((pm_net.branches[0].angmax_rad - 30.0_f64.to_radians()).abs() < 1e-12);

    let pm_bad = serde_json::json!({
        "baseMVA": 100.0, "per_unit": true,
        "bus": { "1": {"bus_i": 1, "bus_type": 3} },
        "gen": { "1": {"gen_bus": 1, "model": 1, "cost": [0.0, 0.0, 10.0, 100.0]} }
    }).to_string();
    assert!(from_json_str(&pm_bad).is_err());
}
