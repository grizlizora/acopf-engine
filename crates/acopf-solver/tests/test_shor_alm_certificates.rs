use acopf_core::{parse_matpower_file, pglib_case_path, SolverConfig};
use acopf_solver::h1_neg_lmp::DualMoat;
use acopf_solver::p1_shor_psd::evaluate_rump_shor_psd_explicit;
use acopf_solver::{certify_acopf_solution, solve_acopf};

#[test]
fn m4_shor_alm_soundness_tightness_and_determinism() {
    let cfg = SolverConfig::default();
    let cases = [
        ("pglib_opf_case14_ieee.m", 0.5),
        ("api/pglib_opf_case14_ieee__api.m", 2.0),
        ("sad/pglib_opf_case14_ieee__sad.m", 10.0),
        ("pglib_opf_case118_ieee.m", 2.0),
        ("api/pglib_opf_case118_ieee__api.m", 35.0),
        ("sad/pglib_opf_case118_ieee__sad.m", 15.0),
    ];
    for (rel, max_gap_pct) in cases {
        let net = parse_matpower_file(pglib_case_path(rel)).unwrap();
        let sol = solve_acopf(&net, &cfg).unwrap();
        let c1 = certify_acopf_solution(&net, &sol);
        assert!(c1.valid_lower_bound, "{rel}: invalid lower bound");
        assert!(c1.c_dual_safe <= c1.c_primal, "{rel}: soundness violation {} > {}", c1.c_dual_safe, c1.c_primal);
        assert!(!c1.farkas_ray_detected, "{rel}: unexpected farkas ray");
        assert!(c1.optimality_gap_pct <= max_gap_pct, "{rel}: gap={:.3}% > {max_gap_pct:.2}%", c1.optimality_gap_pct);
        eprintln!("[m4] {rel:36} cost={:.2} c_dual_safe={:.2} gap={:.4}%", c1.c_primal, c1.c_dual_safe, c1.optimality_gap_pct);
        if rel.contains("case14_ieee__sad") {
            let c2 = certify_acopf_solution(&net, &sol);
            assert_eq!(c1.c_dual_safe.to_bits(), c2.c_dual_safe.to_bits(), "P1+H1 must be bit-deterministic");
        }
    }
}

#[test]
fn m4_rump_shor_psd_adversarial_random_dual_fuzz_never_exceeds_primal() {
    let net = parse_matpower_file(pglib_case_path("sad/pglib_opf_case14_ieee__sad.m")).unwrap();
    let sol = solve_acopf(&net, &SolverConfig::default()).unwrap();
    let c_primal = sol.metrics.objective_cost;
    let kkt = sol.kkt.as_ref().unwrap();
    let (nb, ne, moat) = (net.buses.len(), net.branches.len(), DualMoat::build(&net, &kkt.lambda_p));
    let mut rng = 0x517cc1b727220a95u64;
    let mut next_s = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let zero_th = vec![(0.0, 0.0, 0.0, 0.0); ne];
    for trial in 0..10 {
        let lp: Vec<f64> = kkt.lambda_p.iter().map(|&v| v * (1.0 + 0.5 * next_s())).collect();
        let lq: Vec<f64> = kkt.lambda_q.iter().map(|&v| v * (1.0 + 0.5 * next_s())).collect();
        let ang_d: Vec<(f64, f64)> = (0..ne).map(|_| ((next_s() * 5.0).max(0.0), (next_s() * 5.0).max(0.0))).collect();
        let cur_d: Vec<(f64, f64)> = (0..ne).map(|_| ((next_s() * 5.0).max(0.0), (next_s() * 5.0).max(0.0))).collect();
        let gamma: Vec<f64> = (0..nb).map(|_| next_s() * 20.0).collect();
        if let Some(ev) = evaluate_rump_shor_psd_explicit(&net, &lp, &lq, &zero_th, &ang_d, &cur_d, &gamma, &moat) {
            assert!(ev.c_dual_safe.is_finite() && ev.c_dual_safe <= c_primal, "trial {trial}: Rump PSD bound {} > primal {c_primal}", ev.c_dual_safe);
        }
    }
}
