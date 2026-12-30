use acopf_core::{parse_matpower_file, verify_solution, SolverConfig, VerificationConfig};
use acopf_linalg::{norm_inf, TripletBuilder};
use acopf_solver::nlp_eval::evaluate_nlp;
use acopf_solver::nlp_hessian::accumulate_lagrangian_hessian;
use acopf_solver::nlp_model::push_interior;
use acopf_solver::pdas_kkt::solve_pdas_kkt_step;
use acopf_solver::{
    fischer_burmeister_box, solve_acopf, AcOpfModel, AntiCycleShield, CycleDecision, LyapunovBus,
};
use rayon::prelude::*;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn lagrangian_hessian_matches_central_finite_differences() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let model = AcOpfModel::new(&net);
    let st = model.initial_state();
    let mut lam_e = vec![0.3; model.me];
    lam_e[0] = -0.7;
    let lam_i = vec![0.5; model.mi];

    let mut tb = TripletBuilder::new(model.nx);
    accumulate_lagrangian_hessian(&model, &st.x, &lam_e, &lam_i, &mut tb);
    let h_mat = tb.build();
    let v: Vec<f64> = (0..model.nx)
        .map(|i| if model.is_fixed[i] { 0.0 } else { ((i as f64) * 0.37).sin() })
        .collect();
    let hv_exact = h_mat.matvec(&v);
    let eps = 1e-6;
    let xp: Vec<f64> = st.x.iter().zip(&v).map(|(x, d)| x + eps * d).collect();
    let xm: Vec<f64> = st.x.iter().zip(&v).map(|(x, d)| x - eps * d).collect();
    let grad_l = |xx: &[f64]| -> Vec<f64> {
        let ev = evaluate_nlp(&model, xx);
        let mut g = ev.grad_f;
        for &(r, c, val) in &ev.je_triplets { g[c] += val * lam_e[r]; }
        for &(r, c, val) in &ev.ji_triplets { g[c] += val * lam_i[r]; }
        g
    };
    let (gp, gm) = (grad_l(&xp), grad_l(&xm));
    let mut max_err = 0.0f64;
    for i in 0..model.nx {
        if !model.is_fixed[i] { max_err = max_err.max((hv_exact[i] - (gp[i] - gm[i]) / (2.0 * eps)).abs()); }
    }
    assert!(max_err < 1e-5, "Hessian-vector max_err={max_err:.3e}");
}

#[test]
fn fischer_burmeister_anti_cycle_rollback_woodbury_and_lyapunov_deadbeat() {
    for &q in &[-1.5, -1.0, 0.0, 0.5, 1.0, 1.5] {
        for &w in &[-2.0, 0.0, 2.0] {
            let fb = fischer_burmeister_box(q, -1.0, 1.0, w, 1e-3);
            assert!(fb.d_dq < 0.0 && fb.d_dw < 0.0);
        }
    }
    // Sign consistency for w_g = +lam_e = z_l - z_u: vanishes at (qmin, +z_l) and (qmax, -z_u)
    assert!(fischer_burmeister_box(-1.0, -1.0, 1.0, 2.0, 1e-12).value.abs() < 1e-10);
    assert!(fischer_burmeister_box(1.0, -1.0, 1.0, -2.0, 1e-12).value.abs() < 1e-10);
    assert!(fischer_burmeister_box(-1.0, -1.0, 1.0, -2.0, 1e-12).value.abs() > 0.5);
    assert_eq!(push_interior(0.5, 1.0, 1.0 + 1e-9, false), 1.0 + 5e-10);

    // CoW Point-A rollback preserves boosted tau_hysteresis + box-vs-ineq Woodbury guard
    let net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let model = AcOpfModel::new(&net);
    let st = model.initial_state();
    let mut shield = AntiCycleShield::new(8, 7);
    let mask = vec![true, false, true, false, false, false, false, false];
    shield.snapshot_point_a(&st, &mask, 1.0);
    assert_eq!(shield.register_active_flips(&[0, 1], 1e-2, 1.2), CycleDecision::Proceed);
    assert_eq!(shield.register_active_flips(&[0, 1], 1e-2, 1.2), CycleDecision::RollbackToPointA);
    let tau_boosted = shield.tau_hysteresis;
    let (restored_st, restored_mask) = shield.restore_point_a().unwrap();
    assert_eq!((restored_mask, restored_st.x.len()), (mask, st.x.len()));
    assert_eq!(shield.register_active_flips(&[], 1e-6, 1.0), CycleDecision::Proceed);
    assert!((shield.tau_hysteresis - tau_boosted).abs() < 1e-15 && shield.is_frozen(1));
    shield.note_accepted_progress();
    assert_eq!(shield.gate_flips_by_tropical_margin(&[0.0, 0.0, 1.0, 0.995, 0.99, 0.985], &[2, 3, 4, 5]).len(), 2);

    // #21 Zero-clone PDAS KKT: rebuilds/scatter_hits, ji_ptr stability, bit-exact refactor & gpu_mode
    let ev = evaluate_nlp(&model, &st.x);
    let mut amask = vec![false; 2 * model.nx + model.mi];
    let (mut pws, mut cache) = (acopf_solver::pdas_kkt::PdasKktWorkspace::default(), None);
    pws.gmres_ws.gpu_mode = acopf_core::GpuMode::Cpu;
    let (s0, wb0) = solve_pdas_kkt_step(&model, &st, &ev, &amask, &[], 1e-3, &mut pws, &mut cache).unwrap();
    assert!(!wb0 && cache.is_some() && pws.rebuilds == 1 && pws.scatter_hits == 0 && model.ji_ptr.len() == model.mi + 1);
    let csc_vals_addr = pws.cached_csc.as_ref().unwrap().values.as_ptr();
    amask[4 * model.nb] = true;
    let (s_box, wb_box) = solve_pdas_kkt_step(&model, &st, &ev, &amask, &[4 * model.nb], 1e-3, &mut pws, &mut cache).unwrap();
    assert!(wb_box && norm_inf(&s_box.dx).is_finite(), "wb_box={wb_box} dx={}", norm_inf(&s_box.dx));
    amask[2 * model.nx] = true;
    let (s_ineq, wb_ineq) = solve_pdas_kkt_step(&model, &st, &ev, &amask, &[2 * model.nx], 1e-3, &mut pws, &mut cache).unwrap();
    assert!(wb_ineq && norm_inf(&s_ineq.dlam_i) < 1e6);
    amask[4 * model.nb] = false; amask[2 * model.nx] = false; cache = None; pws.reg = Default::default();
    let (s_ref, wb_ref) = solve_pdas_kkt_step(&model, &st, &ev, &amask, &[], 1e-3, &mut pws, &mut cache).unwrap();
    assert!(!wb_ref && pws.scatter_hits == 1 && pws.rebuilds == 1 && pws.cached_csc.as_ref().unwrap().values.as_ptr() == csc_vals_addr);
    assert!(s0.dx.iter().zip(&s_ref.dx).all(|(a, b)| a.to_bits() == b.to_bits()) && s0.dlam_e.iter().zip(&s_ref.dlam_e).all(|(a, b)| a.to_bits() == b.to_bits()) && s0.dlam_i.iter().zip(&s_ref.dlam_i).all(|(a, b)| a.to_bits() == b.to_bits()));

    let mut bus = LyapunovBus::default();
    let (d1, d2) = (vec![1.0, -1.0], vec![-0.95, 0.95]);
    assert!(bus.detect_frenet_deadbeat(&d1, 0.0).is_none());
    assert!(bus.detect_frenet_deadbeat(&d2, 0.0).is_some() && bus.deadbeat_activations == 1);
}

#[test]
fn solves_pglib_case14_typ_api_sad_and_case118_typ_within_0_1_pct_of_baseline() {
    let cases = [
        ("pglib_opf_case14_ieee.m", 2178.1),
        ("api/pglib_opf_case14_ieee__api.m", 5999.4),
        ("sad/pglib_opf_case14_ieee__sad.m", 2776.8),
        ("pglib_opf_case118_ieee.m", 97214.0),
    ];
    let cfg = SolverConfig::default();
    let vcfg = VerificationConfig { tol_power: 1e-9, tol_bounds: 1e-7, tol_thermal: 1e-7, tol_angle: 1e-7 };
    cases.par_iter().for_each(|&(file, expected_cost)| {
        let net = parse_matpower_file(pglib_path(file)).unwrap();
        let sol = solve_acopf(&net, &cfg).expect("solve case");
        let rep = verify_solution(&net, &sol, vcfg);
        assert!(rep.feasible, "{file} infeasible: {:?}", rep.failure_reasons);
        let rel_gap = (rep.total_cost - expected_cost).abs() / expected_cost;
        assert!(rel_gap < 1e-3, "{file} cost={:.2} expected={expected_cost:.2} gap={rel_gap:.5}", rep.total_cost);
    });
}

#[test]
#[ignore = "Tier 2 release scale test — run with cargo test --release -- --ignored"]
fn solves_pglib_case118_api_sad_and_case300_typ_api_sad_within_0_1_pct() {
    let cases = [
        ("api/pglib_opf_case118_ieee__api.m", 249610.0),
        ("sad/pglib_opf_case118_ieee__sad.m", 105160.0),
        ("pglib_opf_case300_ieee.m", 565220.0),
        ("api/pglib_opf_case300_ieee__api.m", 686040.0),
        ("sad/pglib_opf_case300_ieee__sad.m", 565700.0),
    ];
    let cfg = SolverConfig::default();
    let vcfg = VerificationConfig { tol_power: 1e-9, tol_bounds: 1e-7, tol_thermal: 1e-7, tol_angle: 1e-7 };
    cases.par_iter().for_each(|&(file, expected_cost)| {
        let net = parse_matpower_file(pglib_path(file)).unwrap();
        let sol = solve_acopf(&net, &cfg).expect("solve case300");
        let rep = verify_solution(&net, &sol, vcfg);
        assert!(rep.feasible, "{file} infeasible: {:?}", rep.failure_reasons);
        let rel_gap = (rep.total_cost - expected_cost).abs() / expected_cost;
        assert!(rel_gap < 1e-3, "{file} cost={:.2} expected={expected_cost:.2} gap={rel_gap:.5}", rep.total_cost);
    });
}
