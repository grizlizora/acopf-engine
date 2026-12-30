use acopf_core::{parse_matpower_file, GpuMode, SolverConfig};
use acopf_solver::h1_neg_lmp::DualMoat;
use acopf_solver::p1_dual_duals::estimate_thermal_duals;
use acopf_solver::p1_shor_cuts::extract_angle_hermitian_duals;
use acopf_solver::p1_shor_psd::evaluate_rump_shor_psd_bound_with_cuts;
use acopf_solver::{certify_acopf_solution, solve_acopf};
use std::path::PathBuf;

fn pglib_file(rel: &str) -> Option<PathBuf> {
    let p = acopf_core::resolve_pglib_dir()?.join(rel);
    p.is_file().then_some(p)
}

#[test]
fn test_p1_angle_and_current_shor_cuts_soundness() {
    let mut cfg = SolverConfig::default();
    cfg.gpu_mode = GpuMode::Cpu;

    for rel in [
        "sad/pglib_opf_case14_ieee__sad.m",
        "sad/pglib_opf_case118_ieee__sad.m",
        "api/pglib_opf_case118_ieee__api.m",
    ] {
        let Some(path) = pglib_file(rel) else { continue };
        let net = parse_matpower_file(&path).expect("parse");
        let sol = solve_acopf(&net, &cfg).expect("solve");
        let cert = certify_acopf_solution(&net, &sol);
        assert!(cert.valid_lower_bound, "{rel}: invalid cert {:?}", cert);
        assert!(cert.c_dual_safe <= cert.c_primal + 1e-9, "{rel}: {} > {}", cert.c_dual_safe, cert.c_primal);

        let nb = net.buses.len();
        let (lp, lq): (Vec<f64>, Vec<f64>) = match &sol.kkt {
            Some(k) if k.lambda_p.len() == nb => (k.lambda_p.iter().map(|v| -v).collect(), k.lambda_q.iter().map(|v| -v).collect()),
            _ => (vec![0.0; nb], vec![0.0; nb]),
        };
        let moat = DualMoat::build(&net, &lp);
        let th = estimate_thermal_duals(&net, &sol, &lp, &lq);
        let ang = extract_angle_hermitian_duals(&net, &sol);
        let shor = evaluate_rump_shor_psd_bound_with_cuts(&net, &sol, &lp, &lq, &th, &moat, &ang, 0.5);
        if rel.contains("case14_ieee__sad") {
            assert!(shor.is_some(), "evaluate_rump_shor_psd_bound_with_cuts must return Some on case14_ieee__sad");
        }
        if let Some(sb) = shor {
            assert!(sb.c_dual_safe <= cert.c_primal + 1e-9, "{rel}: Shor with cuts {} > {}", sb.c_dual_safe, cert.c_primal);
        }

        // Adversarial non-negative random (eta_hi, eta_lo, cur_blend) must never violate weak duality
        let mut s = 28_001u64;
        let mut next_f = || -> f64 {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };
        if rel.contains("case14") {
            for trial in 0..8 {
                let rand_ang: Vec<(f64, f64)> = (0..net.branches.len()).map(|_| (next_f() * 500.0, next_f() * 500.0)).collect();
                let blend = if trial % 2 == 0 { 0.0 } else { next_f() };
                if let Some(ev) = evaluate_rump_shor_psd_bound_with_cuts(&net, &sol, &lp, &lq, &th, &moat, &rand_ang, blend) {
                    assert!(ev.c_dual_safe <= cert.c_primal + 1e-8, "adversarial cut trial {trial}: {} > {}", ev.c_dual_safe, cert.c_primal);
                }
            }
        }
    }
}
