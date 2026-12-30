use acopf_core::{
    parse_psse_raw_str, verify_solution_mode, AcOpfSolution, Branch, Bus, BusType, Generator,
    GridNetwork, SolveMetrics, SolveStatus, StorageUnit, VerificationConfig,
};
use std::collections::HashMap;

#[test]
fn storage_unit_exact_kkt_saturation_zero_mu_and_scaled_delta() {
    let u = StorageUnit {
        bus_idx: 0, p_min: -5.0, p_max: 8.0, e_min: 1.0, e_max: 20.0, e_init: 10.0,
        eta_charge: 0.9, eta_discharge: 0.92, delta_huber: 1e-12, dt_hours: 1.0,
    };
    // Exact linear KKT branch when mu_soc <= 0
    assert_eq!(u.optimal_dispatch_for_price(10.0, 0.0), 8.0);
    assert_eq!(u.optimal_dispatch_for_price(-10.0, 0.0), -5.0);
    assert_eq!(u.optimal_dispatch_for_price(0.0, 0.0), 0.0);
    assert_eq!(u.optimal_dispatch_for_price(5.0, -1.0), 8.0);

    // Continuity across saturation boundary (no 1000x jump!)
    let (eb, kp) = (u.eta_bar(), u.kappa());
    let delta = 1e-9 * 8.0; // scaled by P_scale = 8.0
    let s_max = 8.0 / 8.0_f64.hypot(delta);
    let pi_sat = (eb + kp * s_max) * 20.0;
    let p_below = u.optimal_dispatch_for_price(pi_sat * (1.0 - 1e-6), 20.0);
    let p_at = u.optimal_dispatch_for_price(pi_sat, 20.0);
    assert!(p_below.is_finite() && p_below <= 8.0 && (p_at - 8.0).abs() < 1e-12);
    // Strict convexity and exact inverse roundtrip
    for &p in &[-4.5, -1.0, 0.0, 2.5, 7.5] {
        let ev = u.eval_huber(p);
        assert!(ev.hess > 0.0 && ev.value.is_finite());
        assert!((u.invert_huber(ev.value) - p).abs() < 1e-10);
    }
}

#[test]
fn hashes_smith_admittance_psse_raw_cw_cz_and_verifier_invariants() {
    // Smith scaling: no overflow at 1e200 and no underflow at 1e-200
    let (g_big, b_big) = Branch::series_admittance(1e200, 2e200);
    assert!(g_big.is_finite() && b_big.is_finite() && g_big > 0.0 && b_big < 0.0);
    let (g_sm, b_sm) = Branch::series_admittance(1e-200, 2e-200);
    assert!(g_sm.is_finite() && b_sm.is_finite() && g_sm > 0.0 && b_sm < 0.0);

    // PSS/E .raw with blank/comment lines, quoted comma in bus name, negative -J xfmr, CW=2, CZ=2
    let raw = "\
0, 100.0, 33 / header
line 2
line 3
/ comment inside bus section

1, 'BUS, ONE', 230.0, 3, 1, 1, 1, 1.0, 0.0, 1.1, 0.9
2, 'BUS, TWO', 115.0, 1, 1, 1, 1, 1.0, 0.0, 1.1, 0.9
0 / end bus
2, '1', 1, 1, 1, 50.0, 10.0
0 / end load
0 / end shunt
1, '1', 50.0, 10.0, 100.0, -100.0, 1.0, 0, 100.0, 0, 1, 0, 0, 1.0, 1, 100.0, 200.0, 0.0
0 / end gen
0 / end branch
1, -2, 0, '1', 2, 2, 1, 0, 0, 2, 'XFMR, A', 1
0.01, 0.05, 50.0
230.0, 230.0, 5.0, 100.0
115.0, 115.0
0 / end xfmr
Q
";
    let net = parse_psse_raw_str(raw, "cwcz_test").unwrap();
    assert_eq!(net.buses.len(), 2);
    assert_eq!(net.branches.len(), 1);
    let br = &net.branches[0];
    assert_eq!((br.from_id, br.to_id), (1, 2));
    // CZ=2 with SBASE1-2=50, system base=100 => z_scale = 2.0
    assert!((br.r - 0.02).abs() < 1e-12 && (br.x - 0.10).abs() < 1e-12);
    // CW=2 with w1=230kV/230kV=1.0, w2=115kV/115kV=1.0 => tap=1.0
    assert!((br.tap - 1.0).abs() < 1e-12);

    // topology_hash & physics_hash sensitivity
    let mut net2 = net.clone();
    net2.branches[0].r += 0.001;
    assert_eq!(net.topology_hash(), net2.topology_hash());
    assert_ne!(net.physics_hash(), net2.physics_hash());
    net2.base_mva = 200.0;
    assert_ne!(net.topology_hash(), net2.topology_hash());

    // Inactive generator violation & multi-ref angle check (serial & parallel agree bit-exact)
    let mut gnet = GridNetwork {
        name: "ver".into(), base_mva: 100.0, ref_bus_idx: 0,
        buses: vec![
            Bus { id: 1, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 },
            Bus { id: 2, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 },
        ],
        generators: vec![Generator {
            bus_idx: 0, bus_id: 1, pg_init: 0.0, qg_init: 0.0, qmin: -1.0, qmax: 1.0,
            pmin: 0.0, pmax: 1.0, vg_set: 1.0, status: false, c2_pu: 0.0, c1_pu: 10.0, c0: 0.0,
        }],
        branches: Vec::new(),
        bus_id_to_idx: HashMap::from([(1, 0), (2, 1)]),
    };
    let sol = AcOpfSolution {
        vm: vec![1.0, 1.0], va: vec![0.0, 0.05], pg: vec![0.25], qg: vec![-0.12],
        lmp_p_per_mwh: Vec::new(), lmp_q_per_mvar: Vec::new(), branch_flows: Vec::new(),
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, dual_certificate: None,
        metrics: SolveMetrics {
            status: SolveStatus::Optimal, objective_cost: 0.0, iterations_coarse_ipm: 0,
            iterations_ipm: 0, iterations_pdas: 0, wall_time_ms: 0.0, max_p_mismatch: 0.0,
            max_q_mismatch: 0.0, max_kkt_residual: 0.0, td_compressed_buses: 0,
            warmstart_gate: String::new(), woodbury_updates: 0, anti_cycle_rollbacks: 0,
            nnz_l: 0, p6_reflux_drift_i128: 0, p7_snb_activations: 0, p7_min_ipr: 0.0,
            p7_load_shed_fraction: 0.0,
        },
    };
    let rs = verify_solution_mode(&gnet, &sol, VerificationConfig::default(), false);
    let rp = verify_solution_mode(&gnet, &sol, VerificationConfig::default(), true);
    assert!(!rs.feasible && !rp.feasible);
    assert!((rs.max_pg_violation - 0.25).abs() < 1e-12 && (rs.max_qg_violation - 0.12).abs() < 1e-12);
    assert!((rs.ref_angle_violation - 0.05).abs() < 1e-12);
    assert_eq!(rs.max_pg_violation.to_bits(), rp.max_pg_violation.to_bits());
    assert_eq!(rs.ref_angle_violation.to_bits(), rp.ref_angle_violation.to_bits());
    gnet.buses[1].bus_type = BusType::Pq;
    assert_eq!(verify_solution_mode(&gnet, &sol, VerificationConfig::default(), false).ref_angle_violation, 0.0);
}
