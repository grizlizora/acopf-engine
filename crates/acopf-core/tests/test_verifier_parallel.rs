use acopf_core::physics_verifier::{verify_solution_mode, VerificationConfig};
use acopf_core::{AcOpfSolution, Branch, Bus, BusType, Generator, GridNetwork, SolveMetrics, SolveStatus, VerificationReport};
use std::collections::HashMap;

fn assert_reports_bit_exact(a: &VerificationReport, b: &VerificationReport) {
    assert_eq!(a.feasible, b.feasible);
    assert_eq!(a.has_nan_or_inf, b.has_nan_or_inf);
    assert_eq!(a.worst_bus_id, b.worst_bus_id);
    assert_eq!(a.worst_branch_idx, b.worst_branch_idx);
    assert_eq!(a.failure_reasons, b.failure_reasons);
    assert_eq!(a.max_p_mismatch.to_bits(), b.max_p_mismatch.to_bits());
    assert_eq!(a.mean_p_mismatch.to_bits(), b.mean_p_mismatch.to_bits());
    assert_eq!(a.max_q_mismatch.to_bits(), b.max_q_mismatch.to_bits());
    assert_eq!(a.mean_q_mismatch.to_bits(), b.mean_q_mismatch.to_bits());
    assert_eq!(a.max_vm_violation.to_bits(), b.max_vm_violation.to_bits());
    assert_eq!(a.max_pg_violation.to_bits(), b.max_pg_violation.to_bits());
    assert_eq!(a.max_qg_violation.to_bits(), b.max_qg_violation.to_bits());
    assert_eq!(a.max_thermal_violation.to_bits(), b.max_thermal_violation.to_bits());
    assert_eq!(a.max_angle_violation.to_bits(), b.max_angle_violation.to_bits());
    assert_eq!(a.ref_angle_violation.to_bits(), b.ref_angle_violation.to_bits());
    assert_eq!(a.total_cost.to_bits(), b.total_cost.to_bits());
}

fn build_12k_18k_case() -> (GridNetwork, AcOpfSolution) {
    let (nb, ne_target) = (12_000usize, 18_000usize);
    let (mut buses, mut bus_id_to_idx) = (Vec::with_capacity(nb), HashMap::with_capacity(nb));
    for i in 0..nb {
        bus_id_to_idx.insert((i + 1) as u32, i);
        buses.push(Bus {
            id: (i + 1) as u32, bus_type: if i == 0 { BusType::Ref } else { BusType::Pq },
            pd: if i == 0 { 0.0 } else { 0.005 + 0.001 * ((i % 7) as f64) },
            qd: if i == 0 { 0.0 } else { 0.002 - 0.0005 * ((i % 5) as f64) },
            gs: if i % 13 == 0 { 0.001 } else { 0.0 }, bs: if i % 11 == 0 { 0.002 } else { 0.0 },
            vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0,
        });
    }
    // Intentional bus mismatch tie at two distinct chunks (bus 100 and bus 7000)
    buses[100].pd = 9.0; buses[7000].pd = 9.0; buses[100].gs = 0.0; buses[7000].gs = 0.0;
    let generators = vec![
        Generator { bus_idx: 0, bus_id: 1, pg_init: 80.0, qg_init: 20.0, qmin: -200.0, qmax: 200.0, pmin: 0.0, pmax: 500.0, vg_set: 1.02, status: true, c2_pu: 0.02, c1_pu: 25.0, c0: 10.0 },
        Generator { bus_idx: 1, bus_id: 2, pg_init: 0.0, qg_init: 0.0, qmin: -10.0, qmax: 10.0, pmin: 0.0, pmax: 10.0, vg_set: 1.0, status: false, c2_pu: 0.0, c1_pu: 10.0, c0: 0.0 },
        Generator { bus_idx: 2, bus_id: 3, pg_init: 0.0, qg_init: 0.0, qmin: -10.0, qmax: 10.0, pmin: 0.0, pmax: 10.0, vg_set: 1.0, status: false, c2_pu: 0.0, c1_pu: 10.0, c0: 0.0 },
    ];
    let (r, x) = (0.01, 0.04);
    let (g_ser, b_ser) = Branch::series_admittance(r, x);
    let mut branches = Vec::with_capacity(ne_target);
    for i in 1..nb {
        let p = (i - 1) / 3;
        branches.push(Branch {
            from_idx: p, to_idx: i, from_id: (p + 1) as u32, to_id: (i + 1) as u32,
            r, x, b: 0.005, g_ser, b_ser, tap: if i % 17 == 0 { 1.02 } else { 1.0 },
            shift_rad: if i % 29 == 0 { 0.02 } else { 0.0 }, rate_a: 2.0,
            angmin_rad: -0.5, angmax_rad: 0.5, status: i % 101 != 0,
        });
    }
    for k in 0..(ne_target - (nb - 1)) {
        let (u, v) = (k % (nb - 2) + 1, (k * 7 + 3) % (nb - 2) + 1);
        let (u, v) = if u == v { (u, (v + 1) % nb) } else { (u, v) };
        branches.push(Branch {
            from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32,
            r, x, b: 0.002, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 1.5,
            angmin_rad: -0.5, angmax_rad: 0.5, status: k % 5 != 0,
        });
    }
    // Intentional exact thermal violation tie across two separate super-batch chunks (e = 50 and e = 13_000)
    branches[50] = Branch { from_idx: 10, to_idx: 11, from_id: 11, to_id: 12, r, x, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.01, angmin_rad: -0.5, angmax_rad: 0.5, status: true };
    branches[13_000] = Branch { from_idx: 10, to_idx: 11, from_id: 11, to_id: 12, r, x, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.01, angmin_rad: -0.5, angmax_rad: 0.5, status: true };
    let net = GridNetwork { name: "test_12k_18k_par_verify".into(), base_mva: 100.0, ref_bus_idx: 0, buses, generators, branches, bus_id_to_idx };
    let mut vm: Vec<f64> = (0..nb).map(|i| 0.99 + 0.00001 * ((i % 97) as f64)).collect();
    let mut va: Vec<f64> = (0..nb).map(|i| if i == 0 { 0.0 } else { -0.001 * ((i % 53) as f64) }).collect();
    vm[10] = 1.05; vm[11] = 0.95; va[10] = 0.05; va[11] = -0.05;
    let sol = AcOpfSolution {
        vm, va, pg: vec![80.0, 0.0, 0.25], qg: vec![15.0, 0.0, 0.0],
        lmp_p_per_mwh: Vec::new(), lmp_q_per_mvar: Vec::new(), branch_flows: Vec::new(),
        total_p_loss_mw: 0.0, total_q_loss_mvar: 0.0, kkt: None, dual_certificate: None,
        metrics: SolveMetrics {
            status: SolveStatus::Optimal, objective_cost: 0.0, iterations_coarse_ipm: 0, iterations_ipm: 0,
            iterations_pdas: 0, wall_time_ms: 0.0, max_p_mismatch: 0.0, max_q_mismatch: 0.0,
            max_kkt_residual: 0.0, td_compressed_buses: 0, warmstart_gate: String::new(),
            woodbury_updates: 0, anti_cycle_rollbacks: 0, nnz_l: 0, p6_reflux_drift_i128: 0,
            p7_snb_activations: 0, p7_min_ipr: 0.0, p7_load_shed_fraction: 0.0,
        },
    };
    (net, sol)
}

#[test]
fn parallel_verifier_matches_serial_bit_exact_ties_inactive_nan_and_tap0() {
    let (net, sol) = build_12k_18k_case();
    let vcfg = VerificationConfig::default();

    // 1. Base case: 12k buses, 18k branches, intentional ties, inactive branches & inactive nonzero gen
    let (rep_par, rep_ser) = (verify_solution_mode(&net, &sol, vcfg, true), verify_solution_mode(&net, &sol, vcfg, false));
    assert_reports_bit_exact(&rep_par, &rep_ser);
    assert_eq!(rep_par.worst_branch_idx, Some(50), "tie must pick earliest branch index 50");
    assert!(rep_par.failure_reasons.iter().any(|r| r.contains("inactive generator 2")));

    // 2. NaN in 2 buses (indices 500 and 9000): must report exact same first bus (501)
    let mut net_nan = net.clone();
    net_nan.buses[500].pd = f64::NAN;
    net_nan.buses[9000].qd = f64::NAN;
    let (rn_par, rn_ser) = (verify_solution_mode(&net_nan, &sol, vcfg, true), verify_solution_mode(&net_nan, &sol, vcfg, false));
    assert_reports_bit_exact(&rn_par, &rn_ser);
    assert!(rn_par.has_nan_or_inf && rn_par.failure_reasons[0].contains("bus 501"));

    // 3. tap = 0 in branch 300 and Inf in branch 15_000: must report exact same first invalid branch (300)
    let mut net_br = net.clone();
    net_br.branches[300].status = true;
    net_br.branches[300].tap = 0.0;
    net_br.branches[15_000].status = true;
    net_br.branches[15_000].r = f64::INFINITY;
    let (rb_par, rb_ser) = (verify_solution_mode(&net_br, &sol, vcfg, true), verify_solution_mode(&net_br, &sol, vcfg, false));
    assert_reports_bit_exact(&rb_par, &rb_ser);
    assert!(rb_par.has_nan_or_inf && rb_par.failure_reasons.iter().any(|r| r.contains("branch 300")));
    assert!(!rb_par.failure_reasons.iter().any(|r| r.contains("branch 15000")));
}
