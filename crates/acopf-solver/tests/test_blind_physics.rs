use acopf_core::{
    verify_solution, Branch, Bus, BusType, Generator, GpuMode, GridNetwork, SolveStatus,
    SolverConfig, VerificationConfig,
};
use acopf_solver::{nlp_eval::evaluate_nlp, solve_acopf, AcOpfModel};
use std::collections::HashMap;

fn mk_net(name: &str, buses: Vec<Bus>, generators: Vec<Generator>, branches: Vec<Branch>) -> GridNetwork {
    let map: HashMap<u32, usize> = buses.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    GridNetwork { name: name.into(), base_mva: 100.0, ref_bus_idx: 0, buses, generators, branches, bus_id_to_idx: map }
}

fn mk_br(u: usize, v: usize, r: f64, x: f64, b: f64, tap: f64, shift: f64, rate: f64) -> Branch {
    let (g_ser, b_ser) = Branch::series_admittance(r, x);
    Branch {
        from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32,
        r, x, b, g_ser, b_ser, tap, shift_rad: shift, rate_a: rate,
        angmin_rad: -0.8, angmax_rad: 0.8, status: true,
    }
}

#[test]
fn test_gauge_init_phase_shifter_and_staggered_vm() {
    let buses = vec![
        Bus { id: 1, bus_type: BusType::Ref, pd: 0.1, qd: 0.02, gs: 0.0, bs: 0.0, vm_init: 1.06, va_init: 0.0, base_kv: 230.0, vmax: 1.08, vmin: 0.92 },
        Bus { id: 2, bus_type: BusType::Pq, pd: 0.3, qd: 0.05, gs: 0.0, bs: 0.0, vm_init: 0.96, va_init: 0.0, base_kv: 230.0, vmax: 1.08, vmin: 0.92 },
        Bus { id: 3, bus_type: BusType::Pv, pd: 0.2, qd: 0.04, gs: 0.0, bs: 0.0, vm_init: 1.02, va_init: 0.0, base_kv: 230.0, vmax: 1.08, vmin: 0.92 },
    ];
    let gens = vec![
        Generator { bus_idx: 0, bus_id: 1, pg_init: 0.3, qg_init: 0.0, qmax: 2.0, qmin: -2.0, vg_set: 1.02, status: true, pmax: 2.0, pmin: 0.0, c2_pu: 10.0, c1_pu: 1000.0, c0: 0.0 },
        Generator { bus_idx: 2, bus_id: 3, pg_init: 0.3, qg_init: 0.0, qmax: 2.0, qmin: -2.0, vg_set: 1.02, status: true, pmax: 2.0, pmin: 0.0, c2_pu: 12.0, c1_pu: 1100.0, c0: 0.0 },
    ];
    // Stiff phase shifter (x=3e-4, shift=-10 deg) + stiff staggered-vm tie (x=1e-4)
    let branches = vec![
        mk_br(0, 1, 1e-5, 3e-4, 0.0, 1.0, (-10.0_f64).to_radians(), 3.0),
        mk_br(1, 2, 1e-5, 1e-4, 0.0, 1.0, 0.0, 3.0),
    ];
    let net = mk_net("fix28_gauge_3bus", buses, gens, branches);
    let model = AcOpfModel::new(&net);
    let mut x_raw = vec![0.0; model.nx];
    for (i, b) in net.buses.iter().enumerate() { x_raw[model.nb + i] = b.vm_init; }
    x_raw[2 * model.nb] = 1.0; x_raw[2 * model.nb + 1] = 1.0;
    let raw_ce = acopf_linalg::norm_inf(&evaluate_nlp(&model, &x_raw).c_e);
    let st_init = model.initial_state();
    let init_ce = acopf_linalg::norm_inf(&evaluate_nlp(&model, &st_init.x).c_e);
    assert!(init_ce * 20.0 < raw_ce, "gauge init must reduce ||c_e||_inf by >20x: raw={raw_ce:.2e} init={init_ce:.2e}");

    let mut cfg = SolverConfig::default(); cfg.gpu_mode = GpuMode::Cpu;
    let sol = solve_acopf(&net, &cfg).expect("solve gauge 3-bus");
    let ver = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(ver.feasible, "gauge 3-bus infeasible: {:?}", ver.failure_reasons);
    assert_eq!(sol.metrics.status, SolveStatus::Optimal, "metrics={:?}", sol.metrics);
}

#[test]
fn test_tiny_rate_a_thermal_scaling_and_dual_sign() {
    let buses = vec![
        Bus { id: 1, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.08, vmin: 0.92 },
        Bus { id: 2, bus_type: BusType::Pv, pd: 0.05, qd: 0.005, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.08, vmin: 0.92 },
    ];
    let gens = vec![
        Generator { bus_idx: 0, bus_id: 1, pg_init: 0.02, qg_init: 0.0, qmax: 0.5, qmin: -0.5, vg_set: 1.0, status: true, pmax: 0.5, pmin: 0.0, c2_pu: 5.0, c1_pu: 500.0, c0: 0.0 },
        Generator { bus_idx: 1, bus_id: 2, pg_init: 0.03, qg_init: 0.0, qmax: 0.5, qmin: -0.5, vg_set: 1.0, status: true, pmax: 0.5, pmin: 0.0, c2_pu: 20.0, c1_pu: 3000.0, c0: 0.0 },
    ];
    let branches = vec![mk_br(0, 1, 0.01, 0.05, 0.0, 1.09, 0.0, 0.015)];
    let net = mk_net("fix28_tiny_rate", buses, gens, branches);
    let mut cfg = SolverConfig::default(); cfg.gpu_mode = GpuMode::Cpu;
    let sol = solve_acopf(&net, &cfg).expect("solve tiny rate_a");
    let ver = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(ver.feasible, "tiny rate_a infeasible: {:?}", ver.failure_reasons);
    assert_eq!(sol.metrics.status, SolveStatus::Optimal, "metrics={:?}", sol.metrics);
    let kkt = sol.kkt.as_ref().expect("kkt");
    assert!(kkt.lambda_th_f[0] >= 0.0 && kkt.lambda_th_t[0] >= 0.0);
    assert!(kkt.lambda_th_f[0] + kkt.lambda_th_t[0] > 1e-3, "binding tiny thermal limit must have >0 dual");
}

#[test]
fn test_lossless_star_zero_c2() {
    let buses = vec![
        Bus { id: 1, bus_type: BusType::Ref, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.06, vmin: 0.94 },
        Bus { id: 2, bus_type: BusType::Pq, pd: 0.30, qd: 0.05, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.06, vmin: 0.94 },
        Bus { id: 3, bus_type: BusType::Pq, pd: 0.25, qd: 0.04, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.06, vmin: 0.94 },
        Bus { id: 4, bus_type: BusType::Pv, pd: 0.20, qd: 0.03, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.06, vmin: 0.94 },
    ];
    let gens = vec![
        Generator { bus_idx: 0, bus_id: 1, pg_init: 0.4, qg_init: 0.0, qmax: 2.0, qmin: -2.0, vg_set: 1.0, status: true, pmax: 2.0, pmin: 0.0, c2_pu: 0.0, c1_pu: 1000.0, c0: 0.0 },
        Generator { bus_idx: 3, bus_id: 4, pg_init: 0.4, qg_init: 0.0, qmax: 2.0, qmin: -2.0, vg_set: 1.0, status: true, pmax: 2.0, pmin: 0.0, c2_pu: 0.0, c1_pu: 1200.0, c0: 0.0 },
    ];
    let branches = vec![
        mk_br(0, 1, 0.0, 0.08, 0.0, 1.0, 0.0, 1.5),
        mk_br(0, 2, 0.0, 0.09, 0.0, 1.0, 0.0, 1.5),
        mk_br(0, 3, 0.0, 0.07, 0.0, 1.0, 0.0, 1.5),
    ];
    let net = mk_net("fix28_lossless_star", buses, gens, branches);
    let mut cfg = SolverConfig::default(); cfg.gpu_mode = GpuMode::Cpu;
    let sol = solve_acopf(&net, &cfg).expect("solve lossless star");
    let ver = verify_solution(&net, &sol, VerificationConfig::default());
    assert!(ver.feasible && ver.max_p_mismatch.max(ver.max_q_mismatch) < 1e-10);
    assert_eq!(sol.metrics.status, SolveStatus::Optimal, "metrics={:?}", sol.metrics);
}
