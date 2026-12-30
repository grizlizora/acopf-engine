use acopf_core::{Branch, Bus, BusType, Generator, GridNetwork, SolverConfig};
use acopf_solver::h1_neg_lmp::DualMoat;
use acopf_solver::p1_edge_cone::{eval_edge_h1_coupled, eval_edge_h1_tight, min_quad_box_constrained};
use acopf_solver::p1_safe_dual::{evaluate_safe_dual_bound_opts, SafeDualOpts};
use acopf_solver::p1_shor_psd::evaluate_rump_shor_psd_bound;
use acopf_solver::{certify_acopf_solution, solve_acopf};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

#[test]
fn test_p1_quadrant_and_edge_h1_fuzz_500() {
    let mut rng = Rng(0x27b0_0001);
    for trial in 0..500usize {
        let (si, sj) = match trial % 4 { 0 => (1.0, 1.0), 1 => (-1.0, -1.0), 2 => (1.0, -1.0), _ => (-1.0, 1.0) };
        let (ai, aj) = (si * rng.f64(0.05, 8.0), sj * rng.f64(0.05, 8.0));
        let (ac, a_s, nu) = (rng.f64(-6.0, 6.0), rng.f64(-6.0, 6.0), rng.f64(-3.0, 3.0));
        let (li, lj) = (rng.f64(0.85, 1.0), rng.f64(0.85, 1.0));
        let (hi, hj) = (li + rng.f64(0.05, 0.25), lj + rng.f64(0.05, 0.25));
        let (d_lo, d_hi) = (rng.f64(-0.9, -0.05), rng.f64(0.05, 0.9));
        let (tap, c0) = (rng.f64(0.92, 1.08), rng.f64(-4.0, 4.0));
        let prod_cap = if trial % 3 == 0 { (hi * hj * rng.f64(0.75, 1.05)).powi(2) } else { f64::INFINITY };
        let dv_cap = if trial % 5 == 0 { rng.f64(0.18, 0.45) } else { f64::INFINITY };
        let r_cs = ac.hypot(a_s);

        let (q_lb, _, _, _) = min_quad_box_constrained(ai, aj, c0, c0.abs(), li, hi, lj, hj, prod_cap, dv_cap, tap);
        let w = eval_edge_h1_coupled(ai, aj, ac, a_s, r_cs, nu, li, hi, lj, hj, d_lo, d_hi, prod_cap, dv_cap, tap);
        let (tight_lb, _) = eval_edge_h1_tight(ai, aj, ac, a_s, r_cs, c0, nu, li, hi, lj, hj, d_lo, d_hi, prod_cap, dv_cap, tap);

        for a in 0..=4 {
            let vi = li + (hi - li) * (a as f64) / 4.0;
            for b in 0..=4 {
                let vj = lj + (hj - lj) * (b as f64) / 4.0;
                if (vi * vj).powi(2) > prod_cap || (vi / tap - vj).abs() > dv_cap { continue; }
                let qv = ai * vi * vi + aj * vj * vj + c0 * vi * vj;
                assert!(q_lb <= qv + 1e-8, "quadrant trial {trial}: q_lb={q_lb} > qv={qv}");
                for c in 0..=4 {
                    let d = d_lo + (d_hi - d_lo) * (c as f64) / 4.0;
                    let ev = ai * vi * vi + aj * vj * vj + vi * vj * (ac * d.cos() + a_s * d.sin()) + nu * d;
                    assert!(w.lb <= ev + 1e-7, "coupled trial {trial}: lb={} > ev={ev}", w.lb);
                    assert!(tight_lb <= ev + 1e-7, "tight trial {trial}: tight_lb={tight_lb} > ev={ev}");
                }
            }
        }
    }
}

fn build_random_grid(rng: &mut Rng, idx: usize, disconnected: bool) -> GridNetwork {
    let nb = if disconnected { 6 } else { 5 + (idx % 4) };
    let mut buses = Vec::with_capacity(nb);
    let mut map = HashMap::new();
    for i in 0..nb {
        let bt = if i == 0 || (disconnected && i == 3) { BusType::Ref } else if i % 2 == 1 { BusType::Pv } else { BusType::Pq };
        let pd = if bt == BusType::Ref { 0.1 } else { rng.f64(0.15, 0.45) };
        buses.push(Bus { id: (i + 1) as u32, bus_type: bt, pd, qd: pd * 0.25, gs: rng.f64(0.0, 0.02), bs: rng.f64(-0.02, 0.02), vm_init: 1.0, va_init: 0.0, base_kv: 138.0, vmax: 1.08, vmin: 0.92 });
        map.insert((i + 1) as u32, i);
    }
    let mut gens = Vec::new();
    for gbus in [0usize, 1, if disconnected { 3 } else { nb - 1 }] {
        let zero_c = idx % 4 == 0 && gbus == 1;
        gens.push(Generator { bus_idx: gbus, bus_id: (gbus + 1) as u32, pg_init: 0.5, qg_init: 0.0, qmax: 1.5, qmin: -1.5, vg_set: 1.0, status: true, pmax: 3.0, pmin: 0.0, c2_pu: if zero_c { 0.0 } else { rng.f64(10.0, 60.0) }, c1_pu: if zero_c { 0.0 } else { rng.f64(800.0, 2200.0) }, c0: rng.f64(0.0, 50.0) });
    }
    // Add a parallel zero-cost generator on bus 0 for edge-case coverage
    if idx % 3 == 0 {
        gens.push(Generator { bus_idx: 0, bus_id: 1, pg_init: 0.2, qg_init: 0.0, qmax: 0.8, qmin: -0.8, vg_set: 1.0, status: true, pmax: 0.6, pmin: 0.0, c2_pu: 0.0, c1_pu: 0.0, c0: 0.0 });
    }
    let mut branches = Vec::new();
    let mut push_br = |u: usize, v: usize, r: f64, x: f64, b: f64, tap: f64, shift: f64, rate: f64| {
        let (g_ser, b_ser) = Branch::series_admittance(r, x);
        branches.push(Branch { from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32, r, x, b, g_ser, b_ser, tap, shift_rad: shift, rate_a: rate, angmin_rad: -0.6, angmax_rad: 0.6, status: true });
    };
    let split = if disconnected { 3 } else { nb };
    for i in 0..split - 1 { push_br(i, i + 1, rng.f64(0.01, 0.04), rng.f64(0.05, 0.14), rng.f64(0.0, 0.04), rng.f64(0.95, 1.05), rng.f64(-0.08, 0.08), if i == 0 && idx % 2 == 0 { 0.0 } else { 2.5 }); }
    push_br(0, split - 1, 0.02, 0.09, 0.02, 1.02, 0.05, 2.5);
    // Parallel branch with distinct parameters
    push_br(0, 1, 0.025, 0.11, 0.01, 0.98, -0.04, 2.5);
    if disconnected {
        for i in 3..nb - 1 { push_br(i, i + 1, 0.02, 0.08, 0.01, 1.0, 0.0, 2.5); }
        push_br(3, nb - 1, 0.02, 0.10, 0.02, 1.03, 0.03, 2.5);
    }
    GridNetwork { name: format!("fuzz_grid_{idx}"), base_mva: 100.0, ref_bus_idx: 0, buses, generators: gens, branches, bus_id_to_idx: map }
}

#[test]
fn test_p1_random_grids_and_adversarial_duals() {
    let mut rng = Rng(0x27b0_0002);
    let mut cfg = SolverConfig::default();
    cfg.gpu_mode = acopf_core::GpuMode::Cpu;
    let mut tested_connected = 0usize;
    for idx in 0..24usize {
        let disc = idx % 6 == 5;
        let net = build_random_grid(&mut rng, idx, disc);
        let sol = solve_acopf(&net, &cfg).expect("solve fuzz grid");
        let cert = certify_acopf_solution(&net, &sol);
        assert!(cert.valid_lower_bound, "grid {idx} (disc={disc}) invalid cert: {:?}", cert);
        assert!(cert.c_dual_safe <= cert.c_primal + 1e-9, "grid {idx}: {} > {}", cert.c_dual_safe, cert.c_primal);
        if !disc {
            let nb = net.buses.len();
            let (lp, lq): (Vec<f64>, Vec<f64>) = match &sol.kkt {
                Some(k) if k.lambda_p.len() == nb => (k.lambda_p.iter().map(|v| -v).collect(), k.lambda_q.iter().map(|v| -v).collect()),
                _ => (vec![1000.0; nb], vec![0.0; nb]),
            };
            let moat = DualMoat::build(&net, &lp);
            let zero_th = vec![(0.0, 0.0, 0.0, 0.0); net.branches.len()];
            let shor = evaluate_rump_shor_psd_bound(&net, &sol, &lp, &lq, &zero_th, &moat);
            assert!(shor.is_some(), "grid {idx}: Shor PSD bound returned None");
            let sb = shor.unwrap();
            assert!(sb.c_dual_safe <= cert.c_primal + 1e-9, "grid {idx}: Shor {} > {}", sb.c_dual_safe, cert.c_primal);
            if tested_connected == 0 {
                // 100 adversarial dual perturbations must never violate weak duality
                for _ in 0..100 {
                    let alp: Vec<f64> = (0..nb).map(|_| rng.f64(-4000.0, 4000.0)).collect();
                    let alq: Vec<f64> = (0..nb).map(|_| rng.f64(-1500.0, 1500.0)).collect();
                    let ev = evaluate_safe_dual_bound_opts(&net, &alp, &alq, &moat, &SafeDualOpts {
                        v_ref: Some(&sol.vm), th_dual: None, nu_h1: None, mu_w: None, use_h1_sector: true, check_farkas: false,
                    });
                    if ev.c_dual_safe.is_finite() {
                        assert!(ev.c_dual_safe <= cert.c_primal + 1e-8, "adversarial dual {} > {}", ev.c_dual_safe, cert.c_primal);
                    }
                }
            }
            tested_connected += 1;
        }
    }
    assert!(tested_connected >= 18);
}
