use acopf_core::{parse_matpower_file, verify_solution, Branch, Bus, BusType, GpuMode, GridNetwork, SolverConfig, VerificationConfig};
use acopf_solver::{screen_n1_three_tier, solve_acopf, solve_acopf_series};
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

fn make_mixed_td_grid(base: &GridNetwork) -> GridNetwork {
    let mut net = base.clone();
    let mut next_id = net.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let attach: Vec<usize> = (0..base.buses.len()).filter(|&i| i != base.ref_bus_idx).collect();
    let (g_ser, b_ser) = Branch::series_admittance(0.004, 0.008);
    // 10 GPU-eligible shunt-free linear chains (len = 4) + 2 non-chain branching feeders with shunts
    for f in 0..12 {
        let root = attach[f % attach.len()];
        let mut parent = root;
        for d in 0..4 {
            let (idx, id) = (net.buses.len(), next_id);
            next_id += 1;
            net.bus_id_to_idx.insert(id, idx);
            let is_non_chain = f >= 10;
            let p_node = if is_non_chain && d >= 2 { root } else { parent };
            net.buses.push(Bus {
                id, bus_type: BusType::Pq, pd: 0.001 / ((d + 1) as f64), qd: 0.0003 / ((d + 1) as f64),
                gs: if is_non_chain { 1e-4 } else { 0.0 }, bs: 0.0,
                vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66,
            });
            net.branches.push(Branch {
                from_idx: p_node, to_idx: idx, from_id: net.buses[p_node].id, to_id: id,
                r: 0.004, x: 0.008, b: if is_non_chain { 1e-4 } else { 0.0 }, g_ser, b_ser,
                tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
            });
            parent = idx;
        }
    }
    net
}

#[test]
fn phase11_e2e_gpu_vs_cpu_n1_series_and_mixed_td() {
    let vcfg = VerificationConfig::default();
    let mut cfg_cpu = SolverConfig::default();
    cfg_cpu.gpu_mode = GpuMode::Cpu;
    let mut cfg_gpu = SolverConfig::default();
    cfg_gpu.gpu_mode = GpuMode::Gpu;

    // 1. N-1 three-tier screening on case14_ieee (verifies `col[e] = -1.0` outaged-line zeroing on GPU!)
    let c14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let r_cpu = screen_n1_three_tier(&c14, 2, &cfg_cpu, 10_000.0).unwrap();
    let r_gpu = screen_n1_three_tier(&c14, 2, &cfg_gpu, 10_000.0).unwrap();
    assert_eq!(r_cpu.len(), r_gpu.len());
    for (a, b) in r_cpu.iter().zip(&r_gpu) {
        assert_eq!((a.branch_idx, a.is_bridge, a.feasible), (b.branch_idx, b.is_bridge, b.feasible),
            "N-1 ranking/status mismatch: cpu={a:?} gpu={b:?}");
        assert!((a.predicted_max_loading - b.predicted_max_loading).abs() <= 1e-10,
            "N-1 predicted loading mismatch on br {}: {} vs {}", a.branch_idx, a.predicted_max_loading, b.predicted_max_loading);
        if a.feasible {
            assert!((a.cost - b.cost).abs() <= 1e-5 * a.cost.abs().max(1.0),
                "N-1 cost mismatch on br {}: cpu={} gpu={}", a.branch_idx, a.cost, b.cost);
        }
    }
    assert!(r_cpu.iter().any(|r| r.feasible), "at least one N-1 contingency must be feasible");

    // 2. Time-series AC-OPF (T = 2): both invariant physics (batched GPU flows) AND varying branch impedance (physics_hash guard!)
    let grids_same: Vec<GridNetwork> = (0..2).map(|t| {
        let mut g = c14.clone();
        let sc = 0.95 + 0.06 * (t as f64);
        for b in &mut g.buses { b.pd *= sc; b.qd *= sc; }
        g
    }).collect();
    let s_cpu = solve_acopf_series(&grids_same, &cfg_cpu, true).unwrap();
    let s_gpu = solve_acopf_series(&grids_same, &cfg_gpu, true).unwrap();
    assert_eq!(s_cpu.len(), 2);
    for t in 0..2 {
        assert!(verify_solution(&grids_same[t], &s_gpu[t], vcfg).feasible);
        assert_eq!(s_cpu[t].branch_flows.len(), s_gpu[t].branch_flows.len());
        for (a, b) in s_cpu[t].branch_flows.iter().zip(&s_gpu[t].branch_flows) {
            assert!((a.pf_mw - b.pf_mw).abs() <= 1e-6 && (a.qf_mvar - b.qf_mvar).abs() <= 1e-6
                && (a.pt_mw - b.pt_mw).abs() <= 1e-6 && (a.qt_mvar - b.qt_mvar).abs() <= 1e-6);
        }
    }
    let mut grids_var = grids_same.clone();
    grids_var[1].branches[0].r *= 1.4;
    let (gs, bs) = Branch::series_admittance(grids_var[1].branches[0].r, grids_var[1].branches[0].x);
    grids_var[1].branches[0].g_ser = gs; grids_var[1].branches[0].b_ser = bs;
    let v_cpu = solve_acopf_series(&grids_var, &cfg_cpu, true).unwrap();
    let v_gpu = solve_acopf_series(&grids_var, &cfg_gpu, true).unwrap();
    assert!((v_cpu[1].branch_flows[0].pf_mw - v_gpu[1].branch_flows[0].pf_mw).abs() <= 1e-6, "physics_hash must guard GPU BrStatic reuse");

    // 3. Mixed T&D compression (eligible chains on GPU + non-chain shunt feeders on CPU rayon)
    let td = make_mixed_td_grid(&c14);
    let td_cpu = solve_acopf(&td, &cfg_cpu).unwrap();
    let td_gpu = solve_acopf(&td, &cfg_gpu).unwrap();
    assert!(verify_solution(&td, &td_cpu, vcfg).feasible && verify_solution(&td, &td_gpu, vcfg).feasible);
    assert!(td_gpu.metrics.td_compressed_buses >= 40);
    assert!((td_cpu.metrics.objective_cost - td_gpu.metrics.objective_cost).abs() <= 1e-5 * td_cpu.metrics.objective_cost.abs().max(1.0));
    for (a, b) in td_cpu.vm.iter().zip(&td_gpu.vm) { assert!((a - b).abs() <= 1e-7); }
    for (a, b) in td_cpu.va.iter().zip(&td_gpu.va) { assert!((a - b).abs() <= 1e-7); }
}
