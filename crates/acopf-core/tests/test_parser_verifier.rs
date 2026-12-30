use acopf_core::{
    branch_flows, branch_flows_and_grads, from_json_str, parse_matpower_file, parse_matpower_str,
    to_json_pretty, verify_solution, AcOpfSolution, Branch, Bus, BusType, Generator, GridNetwork,
    SolveMetrics, SolveStatus, VerificationConfig,
};
use std::collections::HashMap;
use std::path::PathBuf;

fn pglib_path(name: &str) -> PathBuf {
    acopf_core::pglib_case_path(name)
}

fn empty_metrics() -> SolveMetrics {
    SolveMetrics {
        status: SolveStatus::Optimal, objective_cost: 0.0, iterations_coarse_ipm: 0, iterations_ipm: 0, iterations_pdas: 0,
        wall_time_ms: 0.0, max_p_mismatch: 0.0, max_q_mismatch: 0.0, max_kkt_residual: 0.0,
        td_compressed_buses: 0, warmstart_gate: "none".into(), woodbury_updates: 0,
        anti_cycle_rollbacks: 0, nnz_l: 0, p6_reflux_drift_i128: 0,
        p7_snb_activations: 0, p7_min_ipr: 0.0, p7_load_shed_fraction: 0.0,
    }
}

#[test]
fn parses_real_pglib_cases_and_rejects_piecewise_linear_gencost() {
    for (file, nb, ne) in [
        ("pglib_opf_case14_ieee.m", 14, 20),
        ("pglib_opf_case118_ieee.m", 118, 186),
        ("pglib_opf_case300_ieee.m", 300, 411),
        ("pglib_opf_case1354_pegase.m", 1354, 1991),
    ] {
        let net = parse_matpower_file(pglib_path(file)).expect("parse pglib");
        assert_eq!((net.buses.len(), net.branches.len()), (nb, ne));
        assert_eq!(net.build_csr().n_nodes, nb);
    }
    let bad_pwl = "mpc.baseMVA = 100;\nmpc.bus = [1 3 0 0 0 0 1 1 0 1 1 1.1 0.9];\n\
        mpc.gen = [1 0 0 10 -10 1 100 1 10 0];\nmpc.branch = [];\n\
        mpc.gencost = [1 0 0 2 0 0 10 100];";
    assert!(parse_matpower_str(bad_pwl).is_err(), "piecewise model=1 must return Err");
}

#[test]
fn json_roundtrip_and_branch_gradients_match_finite_differences() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let decoded = from_json_str(&to_json_pretty(&net).unwrap()).unwrap();
    assert_eq!(decoded.topology_hash(), net.topology_hash());

    let br = &net.branches[7];
    let (vi, vj, ti, tj, h) = (1.03, 0.98, 0.12, -0.09, 1e-7);
    let g = branch_flows_and_grads(br, vi, vj, ti, tj);
    let fd_pf_ti = (branch_flows(br, vi, vj, ti + h, tj).p_f - branch_flows(br, vi, vj, ti - h, tj).p_f) / (2.0 * h);
    let fd_qf_vi = (branch_flows(br, vi + h, vj, ti, tj).q_f - branch_flows(br, vi - h, vj, ti, tj).q_f) / (2.0 * h);
    let fd_pt_vj = (branch_flows(br, vi, vj + h, ti, tj).p_t - branch_flows(br, vi, vj - h, ti, tj).p_t) / (2.0 * h);
    let fd_qt_tj = (branch_flows(br, vi, vj, ti, tj + h).q_t - branch_flows(br, vi, vj, ti, tj - h).q_t) / (2.0 * h);
    assert!((g.dpf_dti - fd_pf_ti).abs() < 1e-7 && (g.dqf_dvi - fd_qf_vi).abs() < 1e-7);
    assert!((g.dpt_dvj - fd_pt_vj).abs() < 1e-7 && (g.dqt_dtj - fd_qt_tj).abs() < 1e-7);
}

#[test]
fn verifier_exact_nontrivial_tap_shift_charging_shunts_and_empty_bus_guard() {
    // 2-bus network with nontrivial tap=1.05, shift=8 deg, b=0.06, gs=0.02, bs=0.04
    let (r, x) = (0.03, 0.12);
    let (g_ser, b_ser) = Branch::series_admittance(r, x);
    let br = Branch {
        from_idx: 0, to_idx: 1, from_id: 1, to_id: 2, r, x, b: 0.06, g_ser, b_ser,
        tap: 1.05, shift_rad: 8.0_f64.to_radians(), rate_a: 5.0,
        angmin_rad: -0.5, angmax_rad: 0.5, status: true,
    };
    let (v0, v1, t0, t1) = (1.04, 0.98, 0.0, -0.11);
    let fl = branch_flows(&br, v0, v1, t0, t1);
    let (gs0, bs0, gs1, bs1) = (0.02, 0.04, 0.01, -0.03);
    let pg0 = fl.p_f + gs0 * v0 * v0;
    let qg0 = fl.q_f - bs0 * v0 * v0;
    let pd1 = -fl.p_t - gs1 * v1 * v1;
    let qd1 = -fl.q_t + bs1 * v1 * v1;
    let mut map = HashMap::new();
    map.insert(1, 0); map.insert(2, 1);
    let net = GridNetwork {
        name: "nontrivial_2bus".into(), base_mva: 100.0, ref_bus_idx: 0, bus_id_to_idx: map,
        buses: vec![
            Bus { id: 1, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: gs0, bs: bs0, vm_init: v0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 },
            Bus { id: 2, bus_type: BusType::Pq, pd: pd1, qd: qd1, gs: gs1, bs: bs1, vm_init: v1, va_init: t1, vmin: 0.9, vmax: 1.1, base_kv: 138.0 },
        ],
        generators: vec![Generator {
            bus_idx: 0, bus_id: 1, pg_init: pg0, qg_init: qg0, qmin: -5.0, qmax: 5.0,
            pmin: -5.0, pmax: 5.0, vg_set: v0, status: true, c2_pu: 1.0, c1_pu: 10.0, c0: 0.0,
        }],
        branches: vec![br],
    };
    let sol = AcOpfSolution { vm: vec![v0, v1], va: vec![t0, t1], pg: vec![pg0], qg: vec![qg0], lmp_p_per_mwh: vec![], lmp_q_per_mvar: vec![], branch_flows: vec![], total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, metrics: empty_metrics(), dual_certificate: None };
    let rep = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(rep.feasible && rep.max_p_mismatch < 1e-13 && rep.max_q_mismatch < 1e-13);

    // Empty network must not panic
    let empty_net = GridNetwork { name: "empty".into(), base_mva: 100.0, ref_bus_idx: 0, buses: vec![], generators: vec![], branches: vec![], bus_id_to_idx: HashMap::new() };
    assert!(!verify_solution(&empty_net, &sol, VerificationConfig::default()).feasible);
}

#[test]
fn falsifiable_oracle_rejects_dc_hidden_slack_overload_and_nan() {
    let mut net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let nb = net.buses.len();
    let cfg = VerificationConfig::default();

    let dc_like = AcOpfSolution {
        vm: vec![1.0; nb], va: vec![0.0; nb],
        pg: net.generators.iter().map(|g| g.pg_init).collect(),
        qg: net.generators.iter().map(|g| g.qg_init).collect(),
        lmp_p_per_mwh: vec![], lmp_q_per_mvar: vec![], branch_flows: vec![], total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0,
        kkt: None, metrics: empty_metrics(), dual_certificate: None,
    };
    assert!(!verify_solution(&net, &dc_like, cfg).feasible);

    let mut nan_sol = dc_like;
    nan_sol.vm[3] = f64::NAN;
    assert!(verify_solution(&net, &nan_sol, cfg).has_nan_or_inf);

    net.buses.truncate(2);
    net.buses[0].pd = 0.0; net.buses[0].qd = 0.0; net.buses[0].gs = 0.0; net.buses[0].bs = 0.0;
    net.buses[1].pd = 1.0; net.buses[1].gs = 0.0; net.buses[1].bs = 0.0;
    net.generators.truncate(1);
    net.generators[0].bus_idx = 0; net.generators[0].pmin = 0.0; net.generators[0].pmax = 5.0;
    net.generators[0].qmin = -5.0; net.generators[0].qmax = 5.0;
    net.branches.truncate(1);
    net.branches[0].from_idx = 0; net.branches[0].to_idx = 1;
    net.branches[0].r = 0.0; net.branches[0].x = 0.1; net.branches[0].b = 0.0;
    net.branches[0].g_ser = 0.0; net.branches[0].b_ser = -10.0; net.branches[0].tap = 1.0;
    let theta2 = -(0.1_f64).asin();
    let q0 = 10.0 * (1.0 - theta2.cos());
    net.buses[1].qd = -q0;
    let s_exact = (1.0_f64).hypot(q0);
    let exact_sol = AcOpfSolution { vm: vec![1.0, 1.0], va: vec![0.0, theta2], pg: vec![1.0], qg: vec![q0], lmp_p_per_mwh: vec![], lmp_q_per_mvar: vec![], branch_flows: vec![], total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, metrics: empty_metrics(), dual_certificate: None };
    net.branches[0].rate_a = s_exact - 1e-4;
    assert!(!verify_solution(&net, &exact_sol, cfg).feasible);
    net.branches[0].rate_a = s_exact + 0.01;
    let mut slack_sol = exact_sol;
    slack_sol.pg[0] -= 1e-4;
    assert!(!verify_solution(&net, &slack_sol, cfg).feasible);

    // Verify iterative Tarjan O(N+E) find_bridges: single link is bridge, parallel copy is NOT
    let b1 = net.build_csr().find_bridges(net.branches.len());
    assert_eq!(b1, vec![true]);
    let dup = net.branches[0].clone();
    net.branches.push(dup);
    let b2 = net.build_csr().find_bridges(net.branches.len());
    assert_eq!(b2, vec![false, false]);
}
