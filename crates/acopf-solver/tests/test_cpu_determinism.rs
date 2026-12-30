use acopf_core::{
    hash_f64_slices, parse_matpower_file, verify_solution_mode, Branch, Bus, BusType, Generator,
    GpuMode, GridNetwork, SolverConfig, VerificationConfig,
};
use acopf_linalg::{
    factorize_dispatch, factorize_parallel_dispatch, PrecondSolve, SqdFactorView, SqdSymbolic,
    SqdWorkspace, TripletBuilder,
};
use acopf_solver::{certify_acopf_solution, solve_acopf};
use std::collections::HashMap;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> Option<PathBuf> {
    let p = acopf_core::resolve_pglib_dir()?.join(rel);
    p.is_file().then_some(p)
}

fn synthetic_ring_grid(nb: usize) -> GridNetwork {
    let mut buses = Vec::with_capacity(nb);
    let mut map = HashMap::new();
    for i in 0..nb {
        let bt = if i == 0 { BusType::Ref } else if i % 4 == 0 { BusType::Pv } else { BusType::Pq };
        buses.push(Bus {
            id: (i + 1) as u32, bus_type: bt, pd: 0.25, qd: 0.06, gs: 0.005, bs: 0.01,
            vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.06, vmin: 0.94,
        });
        map.insert((i + 1) as u32, i);
    }
    let gens: Vec<Generator> = (0..nb).step_by(4).map(|i| Generator {
        bus_idx: i, bus_id: (i + 1) as u32, pg_init: 1.0, qg_init: 0.0, qmax: 3.0, qmin: -3.0,
        vg_set: 1.0, status: true, pmax: 4.0, pmin: 0.0, c2_pu: 15.0 + (i as f64), c1_pu: 1200.0, c0: 10.0,
    }).collect();
    let mut branches = Vec::new();
    let mut add = |u: usize, v: usize, tap: f64, shift: f64| {
        let (g_ser, b_ser) = Branch::series_admittance(0.015, 0.08);
        branches.push(Branch {
            from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32,
            r: 0.015, x: 0.08, b: 0.02, g_ser, b_ser, tap, shift_rad: shift,
            rate_a: 3.0, angmin_rad: -0.6, angmax_rad: 0.6, status: true,
        });
    };
    for i in 0..nb { add(i, (i + 1) % nb, 1.0 + 0.02 * ((i % 3) as f64 - 1.0), 0.02 * ((i % 2) as f64)); }
    for i in (0..nb).step_by(3) { add(i, (i + 3) % nb, 1.01, -0.03); }
    GridNetwork { name: format!("syn_ring_{nb}"), base_mva: 100.0, ref_bus_idx: 0, buses, generators: gens, branches, bus_id_to_idx: map }
}

fn solution_digest(net: &GridNetwork, cfg: &SolverConfig) -> (String, acopf_core::AcOpfSolution) {
    let sol = solve_acopf(net, cfg).expect("solve");
    let cert = certify_acopf_solution(net, &sol);
    assert!(cert.valid_lower_bound, "{}: invalid cert", net.name);
    let h = hash_f64_slices(&[&sol.vm, &sol.va, &sol.pg, &sol.qg, &[sol.metrics.objective_cost, cert.c_dual_safe]]);
    (h, sol)
}

#[test]
fn test_end_to_end_bit_exact_determinism() {
    let mut cfg = SolverConfig::default();
    cfg.gpu_mode = GpuMode::Cpu;
    cfg.seed = 42;

    let syn = synthetic_ring_grid(24);
    let (h1, s1) = solution_digest(&syn, &cfg);
    let (h2, _) = solution_digest(&syn, &cfg);
    assert_eq!(h1, h2, "synthetic grid determinism mismatch");
    let v_ser = verify_solution_mode(&syn, &s1, VerificationConfig::default(), false);
    let v_par = verify_solution_mode(&syn, &s1, VerificationConfig::default(), true);
    assert_eq!(v_ser.feasible, v_par.feasible);
    assert_eq!(v_ser.total_cost.to_bits(), v_par.total_cost.to_bits());
    assert_eq!(v_ser.max_p_mismatch.to_bits(), v_par.max_p_mismatch.to_bits());
    assert_eq!(v_ser.max_q_mismatch.to_bits(), v_par.max_q_mismatch.to_bits());

    for rel in ["pglib_opf_case14_ieee.m", "pglib_opf_case30_ieee.m", "pglib_opf_case118_ieee.m"] {
        let Some(path) = pglib_path(rel) else { continue };
        let net = parse_matpower_file(&path).expect("parse");
        let (a, sol_a) = solution_digest(&net, &cfg);
        let (b, _) = solution_digest(&net, &cfg);
        assert_eq!(a, b, "{rel} bit-exact determinism mismatch");
        let vs = verify_solution_mode(&net, &sol_a, VerificationConfig::default(), false);
        let vp = verify_solution_mode(&net, &sol_a, VerificationConfig::default(), true);
        assert!(vs.feasible && vp.feasible);
        assert_eq!(vs.total_cost.to_bits(), vp.total_cost.to_bits());
        assert_eq!(vs.max_p_mismatch.to_bits(), vp.max_p_mismatch.to_bits());
        assert_eq!(vs.max_q_mismatch.to_bits(), vp.max_q_mismatch.to_bits());
    }
}

#[test]
fn test_sqd_parallel_vs_serial_parity() {
    // 2D 32x32 grid KKT (nx=1024 primal, me=512 dual) triggers etree parallelism
    let (gx, gy) = (32usize, 32usize);
    let (nx, me) = (gx * gy, (gx * gy) / 2);
    let n = nx + me;
    let mut tb = TripletBuilder::new(n);
    for r in 0..gy {
        for c in 0..gx {
            let u = r * gx + c;
            tb.add(u, u, 8.0 + 0.01 * ((u % 7) as f64));
            if c + 1 < gx { tb.add(u, u + 1, -0.75); }
            if r + 1 < gy { tb.add(u, u + gx, -0.65); }
        }
    }
    for k in 0..me {
        let d = nx + k;
        tb.add(d, d, -0.25);
        tb.add(2 * k, d, 1.0);
        tb.add((2 * k + 1) % nx, d, -0.8);
    }
    let csc = tb.build();
    let sym = SqdSymbolic::analyze(&csc);
    let (mut ws_ser, mut ws_par) = (SqdWorkspace::new(&sym), SqdWorkspace::new(&sym));
    sym.pattern.scatter_unscaled_into(&csc.values, &mut ws_ser.ap_vals);
    sym.pattern.scatter_unscaled_into(&csc.values, &mut ws_par.ap_vals);

    let (inh_ser, _) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, None, Some(nx), true).expect("serial sqd");
    let (inh_par, _) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, None, Some(nx)).expect("par sqd");
    assert_eq!(inh_ser, inh_par, "inertia mismatch");
    assert_eq!(inh_ser.pos, nx);
    assert_eq!(inh_ser.neg, me);

    let rhs: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 29) as f64 * 0.1 - 1.4).collect();
    let (mut x_ser, mut x_par, mut buf) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    SqdFactorView { sym: &sym, ws: &ws_ser }.solve_in_place(&rhs, &mut x_ser, &mut buf);
    SqdFactorView { sym: &sym, ws: &ws_par }.solve_in_place(&rhs, &mut x_par, &mut buf);
    let max_diff = x_ser.iter().zip(&x_par).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    assert!(max_diff < 1e-11, "par vs ser solve diff = {max_diff:.3e}");
}

#[test]
fn test_verifier_rejects_negative_tap() {
    let mut net = synthetic_ring_grid(6);
    let sol = solve_acopf(&net, &SolverConfig::default()).expect("solve");
    net.branches[0].tap = -1.0;
    let vs = verify_solution_mode(&net, &sol, VerificationConfig::default(), false);
    let vp = verify_solution_mode(&net, &sol, VerificationConfig::default(), true);
    assert!(!vs.feasible && !vp.feasible, "negative tap must be rejected");
}
