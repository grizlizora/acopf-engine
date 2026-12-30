use acopf_core::{count_radial_buses_fast, is_grid_connected_fast, parse_matpower_file, Branch, Bus, BusType, GpuMode, SolverConfig};
use acopf_gpu::{fast_hash_f64_slice, gpu_spmv_sym_csc_hashed_into, median3_ns, payoff_threshold_est};
use acopf_linalg::{compute_adaptive_nd_thresh, compute_pattern_hash, TripletBuilder};
use acopf_solver::h1_neg_lmp::DualMoat;
use acopf_solver::p1_dual_duals::estimate_thermal_duals;
use acopf_solver::p1_edge_cone::{edge_lagrangian_coeffs, eval_edge_h1_coupled};
use acopf_solver::p1_shor_psd::evaluate_rump_shor_psd_bound;
use acopf_solver::{certify_acopf_solution, solve_acopf};
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn phase20_p1_coupled_edge_cone_and_rump_shor_psd_soundness() {
    // 1. Exhaustive grid check: `eval_edge_h1_coupled` MUST lower-bound exact edge function at every feasible point
    let (g_ser, b_ser) = Branch::series_admittance(0.02, 0.08);
    let br = Branch {
        from_idx: 0, to_idx: 1, from_id: 1, to_id: 2, r: 0.02, x: 0.08, b: 0.04, g_ser, b_ser,
        tap: 1.03, shift_rad: 0.07, rate_a: 2.0, angmin_rad: -0.5, angmax_rad: 0.5, status: true,
    };
    let c = edge_lagrangian_coeffs(&br, 35.0, -4.0, 28.0, 6.0);
    for &nu in &[-15.0, 0.0, 12.5] {
        let w = eval_edge_h1_coupled(c.a_i, c.a_j, c.a_c, c.a_s, c.r_cs, nu, 0.94, 1.06, 0.95, 1.05, -0.45, 0.35, 1.06 * 1.05, 0.2, br.tap);
        for iv in 0..=6 {
            let vi = 0.94 + 0.12 * (iv as f64) / 6.0;
            for jv in 0..=6 {
                let vj = 0.95 + 0.10 * (jv as f64) / 6.0;
                for kd in 0..=8 {
                    let d = -0.45 + 0.80 * (kd as f64) / 8.0;
                    let exact = c.a_i * vi * vi + c.a_j * vj * vj + vi * vj * (c.a_c * d.cos() + c.a_s * d.sin()) + nu * d;
                    assert!(w.lb <= exact + 1e-10, "coupled cone violated: lb={} > exact={}", w.lb, exact);
                }
            }
        }
    }
    // 2. Rump-verified Shor PSD & full P1+H1 certificate soundness on case14 & case30
    for name in ["pglib_opf_case14_ieee.m", "pglib_opf_case30_ieee.m"] {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let sol = solve_acopf(&net, &SolverConfig::default()).unwrap();
        let cert = certify_acopf_solution(&net, &sol);
        assert!(cert.valid_lower_bound && cert.c_dual_safe <= cert.c_primal, "{name}: {cert:?}");
        let k = sol.kkt.as_ref().unwrap();
        let (lp, lq): (Vec<f64>, Vec<f64>) = (k.lambda_p.iter().map(|&v| -v).collect(), k.lambda_q.iter().map(|&v| -v).collect());
        let moat = DualMoat::build(&net, &lp);
        let th = estimate_thermal_duals(&net, &sol, &lp, &lq);
        if let Some(shor) = evaluate_rump_shor_psd_bound(&net, &sol, &lp, &lq, &th, &moat) {
            assert!(shor.c_dual_safe.is_finite() && shor.c_dual_safe <= cert.c_primal, "Shor bound exceeded primal on {name}");
        }
    }
}

#[test]
fn phase20_adaptive_nd_thresh_fast_topo_and_gpu_cal_spmv_hash() {
    // 1. Adaptive `nd_thresh`: sparse dendritic grid stays in QAMD (`> 100k`), dense 3D mesh switches to ND (`<= 8k`)
    let t_sparse = compute_adaptive_nd_thresh(50_000, 3.2, 0.72);
    let t_dense3d = compute_adaptive_nd_thresh(50_000, 14.0, 0.0);
    assert!(t_sparse >= 100_000 && t_dense3d <= 8_192 && t_sparse > t_dense3d * 10, "t_sparse={t_sparse} t_dense3d={t_dense3d}");

    // 2. CSR-free DSU connectivity & Forest-Bound XOR peeling match exact CSR
    let mut net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    assert!(is_grid_connected_fast(&net) && count_radial_buses_fast(&net) == 0);
    let (g_ser, b_ser) = Branch::series_admittance(0.004, 0.008);
    let mut next_id = 100u32;
    for f in 0..12 {
        let mut par = (f % 13) + 1;
        for _ in 0..4 {
            let (idx, id) = (net.buses.len(), next_id); next_id += 1; net.bus_id_to_idx.insert(id, idx);
            net.buses.push(Bus { id, bus_type: BusType::Pq, pd: 0.002, qd: 0.001, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 12.66 });
            net.branches.push(Branch { from_idx: par, to_idx: idx, from_id: net.buses[par].id, to_id: id, r: 0.004, x: 0.008, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.5, angmax_rad: 0.5, status: true });
            par = idx;
        }
    }
    assert!(is_grid_connected_fast(&net) && count_radial_buses_fast(&net) == 48);
    net.branches[0].status = false; // still connected on case14 loop, disconnect one radial root instead:
    let last = net.branches.len() - 1; net.branches[last].status = false;
    assert!(!is_grid_connected_fast(&net));

    // 3. Honest `median3_ns`, `payoff_threshold_est` (discrete GPU crossover > w2 + flat g2 <= g1 guard), & SpMV hash
    let mut seq = [900u128, 120, 50, 80].into_iter(); // warmup=900, timed=[120, 50, 80] -> median=80
    assert_eq!(median3_ns(|| seq.next().unwrap()), 80.0);
    let (w_cross, sp_small) = payoff_threshold_est(10_000, 100_000.0, 500_000.0, 20_000, 200_000.0, 520_000.0);
    assert!(sp_small < 1.0 && w_cross > 20_000 && w_cross < 500_000, "discrete GPU crossover expected finite: w={w_cross} sp={sp_small}");
    let (w_slow, _) = payoff_threshold_est(10_000, 100_000.0, 500_000.0, 20_000, 200_000.0, 1_000_000.0);
    assert_eq!(w_slow, usize::MAX, "slower GPU slope must yield usize::MAX");

    let n = 64;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n { tb.add(i, i, 4.0 + i as f64 * 0.01); if i + 1 < n { tb.add(i + 1, i, -0.5); } }
    let a = tb.build();
    let (ph, vh) = (compute_pattern_hash(&a.col_ptr, &a.row_idx), fast_hash_f64_slice(&a.values));
    assert_eq!(ph, a.pattern_hash);
    let x: Vec<f64> = (0..n).map(|i| 1.0 + 0.03 * i as f64).collect();
    let (mut y_cpu, mut y_gpu) = (vec![0.0; n], vec![0.0; n]);
    a.matvec_into(&x, &mut y_cpu);
    gpu_spmv_sym_csc_hashed_into(n, &a.col_ptr, &a.row_idx, &a.values, &x, Some(ph), Some(vh), &mut y_gpu, GpuMode::Gpu);
    let max_err = y_cpu.iter().zip(&y_gpu).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max);
    assert!(max_err < 1e-11, "hashed GPU SpMV err={max_err:.2e}");
}

#[test]
fn phase21_fas_kkt_ctx_add_sym_upper_triangle_and_factor_bounds() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let model = acopf_solver::nlp_model::AcOpfModel::new(&net);
    let st = model.initial_state();
    let ev = acopf_solver::nlp_eval::evaluate_nlp(&model, &st.x);
    let mut ctx = acopf_solver::fas_kkt_ctx::FasKktCtx::build(&model, &st, &ev);
    let (mut off_r, mut off_c, mut slot) = (0usize, 0usize, usize::MAX);
    'find: for col in 0..ctx.csc.n {
        for p in ctx.csc.col_ptr[col]..ctx.csc.col_ptr[col + 1] {
            let row = ctx.csc.row_idx[p];
            if row < col { off_r = row; off_c = col; slot = p; break 'find; }
        }
    }
    assert!(slot != usize::MAX, "expected off-diagonal upper-triangle entry");
    ctx.zero_values();
    ctx.add_sym(off_r, off_c, 1.5);
    ctx.add_sym(off_c, off_r, 2.25);
    assert!((ctx.csc.values[slot] - 3.75).abs() < 1e-12, "add_sym missed upper-triangle slot: {}", ctx.csc.values[slot]);
    assert!(ctx.factor_numeric());
    assert!(ctx.ws.bounds.d_min > 0.0 && ctx.ws.bounds.d_max >= ctx.ws.bounds.d_min && ctx.ws.bounds.l_max.is_finite());
}
