use acopf_core::{
    case_family, evaluate_paired_gate, exact_sign_test_p, hash_f64_slices, parse_matpower_file,
    verify_solution, CalibrationProfile, GpuMode, IpmCalib, P1Calib, SolverConfig,
    VerificationConfig, BLIND_CASES, BLIND_P1_MAX_BUSES, BLIND_SPLIT_ID, TRAIN_CASES, VAL_CASES,
};
use acopf_solver::{certify_acopf_solution, certify_acopf_solution_with_profile, solve_acopf};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

fn pglib_dir() -> PathBuf { acopf_core::resolve_pglib_dir().expect("PGLib-OPF directory not found") }

#[test]
fn test_baseline_calibration_bit_exact_and_sha256_tamper_rejection() {
    assert!(exact_sign_test_p(10, 0) < 0.002, "10/0 sign test p must be < 0.002");
    assert!(exact_sign_test_p(5, 5) > 0.5, "5/5 sign test p must be > 0.5");
    let (acc_good, _) = evaluate_paired_gate(&[0.4; 10], 0, 0.15, 0.10, &[0.05]);
    assert!(acc_good);
    let (acc_reg, _) = evaluate_paired_gate(&[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.25], 0, 0.15, 0.10, &[0.0]);
    assert!(!acc_reg, "worst_regression > 0.10 must reject");

    let base = CalibrationProfile::baseline_aa4b914();
    assert_eq!(base, CalibrationProfile::default());
    assert!(base.is_valid());
    let signed = base.to_signed_file("57766b9", false, false);
    let json = serde_json::to_string_pretty(&signed).unwrap();
    assert_eq!(CalibrationProfile::from_json_verified(&json).expect("valid v2"), base);

    // Reject tampered SHA-256, modified param, zero_posthoc_offset=false, out-of-bounds, and !accepted with non-baseline
    let mut bad_sha = signed.clone(); bad_sha.sha256 = "0".repeat(64);
    assert!(CalibrationProfile::from_json_verified(&serde_json::to_string(&bad_sha).unwrap()).is_err());

    let mut tampered = signed.clone(); tampered.profile.ipm.reg_grow_early = 9.0;
    let tj = serde_json::to_string(&tampered).unwrap();
    assert!(CalibrationProfile::from_json_verified(&tj).is_err());
    assert_eq!(CalibrationProfile::from_json_or_baseline(&tj), base);

    assert_eq!(BLIND_SPLIT_ID, "pglib-lgfo-v3");
    let tr_f: HashSet<&str> = TRAIN_CASES.iter().map(|c| case_family(c)).collect();
    let va_f: HashSet<&str> = VAL_CASES.iter().map(|c| case_family(c)).collect();
    let bl_f: HashSet<&str> = BLIND_CASES.iter().map(|c| case_family(c)).collect();
    assert!(tr_f.is_disjoint(&va_f), "TRAIN/VAL family overlap: {:?}", tr_f.intersection(&va_f).collect::<Vec<_>>());
    assert!(tr_f.is_disjoint(&bl_f), "TRAIN/BLIND family overlap: {:?}", tr_f.intersection(&bl_f).collect::<Vec<_>>());
    assert!(va_f.is_disjoint(&bl_f), "VAL/BLIND family overlap: {:?}", va_f.intersection(&bl_f).collect::<Vec<_>>());

    // Strictly enforce `!accepted => baseline` even if freshly re-signed!
    let mut sneaky = base; sneaky.p1.alpha_init = 1.1;
    let sneaky_signed = sneaky.to_signed_file("57766b9", false, false);
    assert!(CalibrationProfile::from_json_verified(&serde_json::to_string(&sneaky_signed).unwrap()).is_err());
    let mut sneaky_alm = base; sneaky_alm.p1_alm.rho_init_scale = 2.0;
    assert!(CalibrationProfile::from_json_verified(&serde_json::to_string(&sneaky_alm.to_signed_file_v3("40dde58", false, false, false, None, None, None)).unwrap()).is_err());

    let mut bad_off = signed.clone(); bad_off.zero_posthoc_offset = false;
    assert!(CalibrationProfile::from_json_verified(&serde_json::to_string(&bad_off).unwrap()).is_err());

    let mut oob = base; oob.p1.alpha_init = 99.0;
    assert!(!oob.is_valid());
    assert!(CalibrationProfile::from_json_verified(&serde_json::to_string(&oob.to_signed_file("57766b9", false, true)).unwrap()).is_err());

    // Bit-exact parity between Default and baseline_aa4b914 on case14
    let c14 = pglib_dir().join("pglib_opf_case14_ieee.m");
    if c14.is_file() {
        let net = parse_matpower_file(&c14).unwrap();
        let (mut cfg1, mut cfg2) = (SolverConfig::default(), SolverConfig::default());
        cfg1.gpu_mode = GpuMode::Cpu; cfg2.gpu_mode = GpuMode::Cpu; cfg2.calibration = base;
        let (s1, s2) = (solve_acopf(&net, &cfg1).unwrap(), solve_acopf(&net, &cfg2).unwrap());
        let (c1, c2) = (certify_acopf_solution(&net, &s1), certify_acopf_solution_with_profile(&net, &s2, &base.p1, &base.p1_alm));
        assert_eq!(hash_f64_slices(&[&s1.vm, &s1.va, &s1.pg, &s1.qg, &[c1.c_dual_safe]]), hash_f64_slices(&[&s2.vm, &s2.va, &s2.pg, &s2.qg, &[c2.c_dual_safe]]));
    }
}

#[test]
#[ignore = "Release blind calibration evaluation on canonical BLIND_CASES vs 8 random canaries"]
fn release_fix27_calibration_blind_eval() {
    let pglib = pglib_dir();
    if !pglib.join("BASELINE.md").is_file() { return; }
    let disk_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../calibrated_profile.json");
    let prof = if disk_path.is_file() {
        CalibrationProfile::from_json_verified(&fs::read_to_string(&disk_path).unwrap()).expect("verified v2 disk profile")
    } else { CalibrationProfile::baseline_aa4b914() };
    let nets: Vec<_> = BLIND_CASES.iter().filter_map(|r| parse_matpower_file(pglib.join(r)).ok()).collect();
    let vcfg = VerificationConfig::default();

    let eval_all = |p: CalibrationProfile| -> (Vec<f64>, Vec<bool>, Vec<f64>) {
        let mut cfg = SolverConfig::default(); cfg.gpu_mode = GpuMode::Cpu; cfg.calibration = p;
        let (mut times, mut ok, mut p1s) = (Vec::with_capacity(nets.len()), Vec::with_capacity(nets.len()), Vec::new());
        for net in &nets {
            let sol = solve_acopf(net, &cfg).expect("solve blind");
            let feas = verify_solution(net, &sol, vcfg).feasible;
            times.push(sol.metrics.wall_time_ms.max(0.1)); ok.push(feas);
            if feas && net.buses.len() <= BLIND_P1_MAX_BUSES {
                let c = certify_acopf_solution_with_profile(net, &sol, &p.p1, &p.p1_alm);
                assert!(c.valid_lower_bound && c.c_dual_safe <= c.c_primal);
                p1s.push(c.optimality_gap_pct);
            }
        }
        (times, ok, p1s)
    };
    let (bt, bok, bp1) = eval_all(CalibrationProfile::baseline_aa4b914());
    let (ct, cok, cp1) = eval_all(prof);
    let ipm_bad = bok.iter().zip(&cok).filter(|(&a, &b)| a && !b).count();
    assert_eq!(ipm_bad, 0, "calibrated profile had feasibility regression on canonical BLIND_CASES");
    let ipm_gains: Vec<f64> = bt.iter().zip(&ct).zip(&bok).filter(|(_, &o)| o).map(|((&a, &b), _)| 100.0 * (a - b) / a.max(0.1)).collect();
    let p1_gains: Vec<f64> = bp1.iter().zip(&cp1).map(|(&a, &b)| a - b).collect();
    let (_, itel) = evaluate_paired_gate(&ipm_gains, ipm_bad, 5.0, 5.0, &[]);
    let (_, ptel) = evaluate_paired_gate(&p1_gains, 0, 0.15, 0.10, &[]);
    let (mut state, mut can_med) = (27_999u64, Vec::with_capacity(8));
    let mut rng_u = || -> f64 {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    for _ in 0..8 {
        let mut cp = CalibrationProfile::baseline_aa4b914();
        cp.ipm = IpmCalib { reg_grow_early: (8.0 * (0.85 + 0.3 * rng_u())).clamp(2.0, 20.0), ..cp.ipm };
        cp.p1 = P1Calib { alpha_init: (0.95 * (0.85 + 0.3 * rng_u())).clamp(0.3, 1.5), ..cp.p1 };
        let (kt, _, _) = eval_all(cp);
        let mut kg: Vec<f64> = bt.iter().zip(&kt).zip(&bok).filter(|(_, &o)| o).map(|((&a, &b), _)| 100.0 * (a - b) / a.max(0.1)).collect();
        kg.sort_by(f64::total_cmp); can_med.push(kg.get(kg.len() / 2).copied().unwrap_or(0.0));
    }
    can_med.sort_by(f64::total_cmp);
    println!("[blind-calib] split={} feas_base={}/{} feas_cal={}/{} | IPM med={:+.2}% p={:.3} can_med={:+.2}% | P1 med={:+.3}pp p={:.3} worst={:.3}pp",
        itel.split_id, bok.iter().filter(|&&x| x).count(), nets.len(), cok.iter().filter(|&&x| x).count(), nets.len(),
        itel.median_gain, itel.sign_test_p, can_med[4], ptel.median_gain, ptel.sign_test_p, ptel.worst_regression);
}
