//! Zero-leakage Leave-Grid-Family-Out (LGFO) calibration (`WP-5`: deterministic work & Rump gap, SHA-256 v2).
use acopf_core::{
    evaluate_paired_gate, parse_matpower_file, verify_solution, AcOpfSolution, CalibrationProfile,
    GpuMode, GridNetwork, IpmCalib, P1AlmCalib, P1Calib, SolverConfig, VerificationConfig,
    BLIND_CASES, BLIND_P1_MAX_BUSES, BLIND_SPLIT_ID, TRAIN_CASES, VAL_CASES,
};
use acopf_solver::{certify_acopf_solution_with_profile, solve_acopf};
use std::fs;
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn jit(&mut self, v: f64, lo: f64, hi: f64, rel: f64) -> f64 { (v * (1.0 + rel * (2.0 * self.u() - 1.0))).clamp(lo, hi) }
}
fn load_split(pglib: &Path, rels: &[&str]) -> Vec<GridNetwork> {
    rels.iter().filter_map(|r| { let p = pglib.join(r); p.is_file().then(|| parse_matpower_file(&p).ok()).flatten() }).collect()
}

fn eval_ipm_work(nets: &[GridNetwork], cal: IpmCalib) -> (Vec<f64>, Vec<bool>) {
    let (mut cfg, vcfg) = (SolverConfig::default(), VerificationConfig::default()); cfg.gpu_mode = GpuMode::Cpu; cfg.calibration.ipm = cal;
    let (mut vals, mut ok) = (Vec::with_capacity(nets.len()), Vec::with_capacity(nets.len()));
    for net in nets {
        match solve_acopf(net, &cfg) {
            Ok(s) if verify_solution(net, &s, vcfg).feasible => { vals.push(((s.metrics.iterations_ipm as f64) * 1.5 + (s.metrics.iterations_pdas as f64) * 0.5 + (s.metrics.anti_cycle_rollbacks as f64) * 2.0).max(1.0)); ok.push(true); }
            _ => { vals.push(1e6); ok.push(false); }
        }
    }
    (vals, ok)
}

fn eval_alm_gaps(nets: &[GridNetwork], sols: &[Option<AcOpfSolution>], cal: P1AlmCalib) -> (Vec<f64>, usize) {
    let (p1_base, mut gaps, mut bad) = (P1Calib::baseline_aa4b914(), Vec::new(), 0usize);
    for (net, os) in nets.iter().zip(sols) {
        if net.buses.len() > BLIND_P1_MAX_BUSES { continue; }
        let Some(sol) = os else { continue; };
        let c = certify_acopf_solution_with_profile(net, sol, &p1_base, &cal);
        if !c.valid_lower_bound || c.c_dual_safe > c.c_primal { bad += 1; gaps.push(100.0); } else { gaps.push(c.optimality_gap_pct); }
    }
    (gaps, bad)
}

fn ipm_l2(a: IpmCalib, b: IpmCalib) -> f64 {
    let pairs = [(a.reg_warm_decay, b.reg_warm_decay), (a.reg_init_dh, b.reg_init_dh), (a.reg_grow_early, b.reg_grow_early), (a.reg_div_last, b.reg_div_last), (a.reg_clean_decay, b.reg_clean_decay), (a.guided_kkt_gate, b.guided_kkt_gate), (a.sigma_aff_slope, b.sigma_aff_slope), (a.sigma_reg_floor, b.sigma_reg_floor), (a.mcc_step_boost, b.mcc_step_boost), (a.mcc_accept_delta, b.mcc_accept_delta)];
    pairs.iter().map(|&(x, y)| ((x - y) / y.abs().max(1e-6)).powi(2)).sum()
}
fn alm_l2(a: P1AlmCalib, b: P1AlmCalib) -> f64 {
    let pairs = [(a.flow_thr, b.flow_thr), (a.ang_thr, b.ang_thr), (a.rho_init_scale, b.rho_init_scale), (a.eps_g_init, b.eps_g_init), (a.eps_g_decay, b.eps_g_decay), (a.lbfgs_bt, b.lbfgs_bt), (a.rho_grow_hi, b.rho_grow_hi), (a.rho_grow_lo, b.rho_grow_lo)];
    pairs.iter().map(|&(x, y)| ((x - y) / y.abs().max(1e-6)).powi(2)).sum()
}
fn rand_ipm(rng: &mut Rng, rel: f64) -> IpmCalib {
    let b = IpmCalib::baseline_aa4b914();
    IpmCalib { reg_warm_decay: rng.jit(b.reg_warm_decay, 0.05, 0.75, rel), reg_init_dh: rng.jit(b.reg_init_dh, 1e-6, 1e-2, rel), reg_grow_early: rng.jit(b.reg_grow_early, 2.0, 20.0, rel), reg_div_last: rng.jit(b.reg_div_last, 1.5, 10.0, rel), reg_clean_decay: rng.jit(b.reg_clean_decay, 0.1, 0.9, rel), guided_kkt_gate: rng.jit(b.guided_kkt_gate, 0.05, 1.0, rel), sigma_aff_slope: rng.jit(b.sigma_aff_slope, 0.1, 0.75, rel), sigma_reg_floor: rng.jit(b.sigma_reg_floor, 0.01, 0.35, rel), mcc_step_boost: rng.jit(b.mcc_step_boost, 0.03, 0.30, rel), mcc_accept_delta: rng.jit(b.mcc_accept_delta, 0.01, 0.15, rel) }
}
fn rand_alm(rng: &mut Rng, rel: f64) -> P1AlmCalib {
    let b = P1AlmCalib::baseline_wp3();
    let rho_lo = rng.jit(b.rho_grow_lo, 1.00, 2.00, rel);
    P1AlmCalib { flow_thr: rng.jit(b.flow_thr, 0.50, 0.99, rel), ang_thr: rng.jit(b.ang_thr, 0.20, 0.99, rel), rho_init_scale: rng.jit(b.rho_init_scale, 0.10, 10.0, rel), eps_g_init: rng.jit(b.eps_g_init, 0.01, 0.50, rel), eps_g_decay: rng.jit(b.eps_g_decay, 0.40, 0.95, rel), lbfgs_bt: rng.jit(b.lbfgs_bt, 0.20, 0.70, rel), rho_grow_hi: rng.jit(b.rho_grow_hi, rho_lo.max(1.20), 4.00, rel), rho_grow_lo: rho_lo }
}
fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }
fn gmean(v: &[f64]) -> f64 { (v.iter().map(|x| x.max(0.1).ln()).sum::<f64>() / v.len().max(1) as f64).exp() }

fn search_ipm(train: &[GridNetwork], base: IpmCalib) -> IpmCalib {
    let (mut cur, mut best_s) = (base, gmean(&eval_ipm_work(train, base).0));
    for step in [0.20f64, 0.10] {
        for dim in 0..4 {
            for &sgn in &[-1.0, 1.0] {
                let (mut cand, f) = (cur, 1.0 + sgn * step);
                match dim { 0 => cand.reg_warm_decay = (cand.reg_warm_decay * f).clamp(0.05, 0.75), 1 => cand.reg_grow_early = (cand.reg_grow_early * f).clamp(2.0, 20.0), 2 => cand.sigma_aff_slope = (cand.sigma_aff_slope * f).clamp(0.1, 0.75), _ => cand.mcc_step_boost = (cand.mcc_step_boost * f).clamp(0.03, 0.30) }
                let (w, ok) = eval_ipm_work(train, cand);
                let sc = if ok.iter().all(|&x| x) { gmean(&w) * (1.0 + 0.005 * ipm_l2(cand, base)) } else { 1e9 };
                if sc < best_s { best_s = sc; cur = cand; }
            }
        }
    }
    cur
}

fn search_alm(train: &[GridNetwork], sols: &[Option<AcOpfSolution>], base: P1AlmCalib) -> P1AlmCalib {
    let (mut cur, mut best_s) = (base, mean(&eval_alm_gaps(train, sols, base).0));
    for step in [0.20f64, 0.10] {
        for dim in 0..5 {
            for &sgn in &[-1.0, 1.0] {
                let mut cand = cur;
                let f = 1.0 + sgn * step;
                match dim {
                    0 => cand.rho_init_scale = (cand.rho_init_scale * f).clamp(0.10, 10.0),
                    1 => cand.eps_g_init = (cand.eps_g_init * f).clamp(0.01, 0.50),
                    2 => cand.eps_g_decay = (cand.eps_g_decay * f).clamp(0.40, 0.95),
                    3 => cand.rho_grow_hi = (cand.rho_grow_hi * f).clamp(cand.rho_grow_lo.max(1.20), 4.00),
                    _ => cand.lbfgs_bt = (cand.lbfgs_bt * f).clamp(0.20, 0.70),
                }
                let (g, bad) = eval_alm_gaps(train, sols, cand);
                let sc = if bad == 0 { mean(&g) + 0.02 * alm_l2(cand, base) } else { 1e9 };
                if sc < best_s { best_s = sc; cur = cand; }
            }
        }
    }
    cur
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pglib = acopf_core::resolve_pglib_dir().expect("PGLib-OPF dataset not found");
    let (train, val, blind) = (load_split(&pglib, TRAIN_CASES), load_split(&pglib, VAL_CASES), load_split(&pglib, BLIND_CASES));
    assert!(!train.is_empty() && !val.is_empty() && !blind.is_empty(), "LGFO splits must be non-empty");
    let (mut cfg0, vcfg) = (SolverConfig::default(), VerificationConfig::default()); cfg0.gpu_mode = GpuMode::Cpu;
    let solve_all = |nets: &[GridNetwork]| nets.iter().map(|n| solve_acopf(n, &cfg0).ok().filter(|s| verify_solution(n, s, vcfg).feasible)).collect::<Vec<_>>();
    let (train_sols, val_sols, blind_sols) = (solve_all(&train), solve_all(&val), solve_all(&blind));
    let (base_i, base_a, mut rng) = (IpmCalib::baseline_aa4b914(), P1AlmCalib::baseline_wp3(), Rng(44_2026));
    let ipm_tr = search_ipm(&train, base_i);
    let alm_tr = search_alm(&train, &train_sols, base_a);
    let ipm_cand = if gmean(&eval_ipm_work(&val, ipm_tr).0) < gmean(&eval_ipm_work(&val, base_i).0) { ipm_tr } else { base_i };
    let alm_cand = if mean(&eval_alm_gaps(&val, &val_sols, alm_tr).0) < mean(&eval_alm_gaps(&val, &val_sols, base_a).0) { alm_tr } else { base_a };

    let ((bi_w0, bi_ok0), (bi_w1, bi_ok1)) = (eval_ipm_work(&blind, base_i), eval_ipm_work(&blind, ipm_cand));
    let ipm_bad = bi_ok0.iter().zip(&bi_ok1).filter(|(&a, &b)| a && !b).count();
    let ipm_gains: Vec<f64> = bi_w0.iter().zip(&bi_w1).zip(&bi_ok0).filter(|(_, &o)| o).map(|((&w0, &w1), _)| 100.0 * (w0 - w1) / w0.max(1.0)).collect();
    let ((ba_g0, ba_b0), (ba_g1, ba_b1)) = (eval_alm_gaps(&blind, &blind_sols, base_a), eval_alm_gaps(&blind, &blind_sols, alm_cand));
    let alm_gains: Vec<f64> = ba_g0.iter().zip(&ba_g1).map(|(&g0, &g1)| g0 - g1).collect();

    let (mut can_ipm, mut can_alm) = (Vec::with_capacity(8), Vec::with_capacity(8));
    for _ in 0..8 {
        let (cw, _) = eval_ipm_work(&blind, rand_ipm(&mut rng, 0.20));
        let mut cg: Vec<f64> = bi_w0.iter().zip(&cw).zip(&bi_ok0).filter(|(_, &o)| o).map(|((&w0, &w1), _)| 100.0 * (w0 - w1) / w0.max(1.0)).collect();
        cg.sort_by(f64::total_cmp); can_ipm.push(cg.get(cg.len() / 2).copied().unwrap_or(0.0));
        let (ca, _) = eval_alm_gaps(&blind, &blind_sols, rand_alm(&mut rng, 0.20));
        let mut ag: Vec<f64> = ba_g0.iter().zip(&ca).map(|(&g0, &g1)| g0 - g1).collect();
        ag.sort_by(f64::total_cmp); can_alm.push(ag.get(ag.len() / 2).copied().unwrap_or(0.0));
    }
    let (ipm_acc, ipm_tel) = evaluate_paired_gate(&ipm_gains, ipm_bad, 5.0, 5.0, &can_ipm);
    let (alm_acc, alm_tel) = evaluate_paired_gate(&alm_gains, ba_b1.saturating_sub(ba_b0), 0.15, 0.10, &can_alm);
    let prof = CalibrationProfile { ipm: if ipm_acc { ipm_cand } else { base_i }, p1: P1Calib::baseline_aa4b914(), p1_alm: if alm_acc { alm_cand } else { base_a } };
    let signed = prof.to_signed_file_v3("40dde58", ipm_acc, false, alm_acc, Some(ipm_tel.clone()), None, Some(alm_tel.clone()));
    let out_path = root.join("calibrated_profile.json");
    fs::write(&out_path, serde_json::to_string_pretty(&signed).unwrap()).unwrap();
    println!("[calibrate] split={BLIND_SPLIT_ID} IPM: ipm_accepted={ipm_acc} n={} wins={} losses={} sign_test_p={:.4} med={:+.2}% worst={:.2}% canary_max_gain={:+.2}%", ipm_tel.n_cases, ipm_tel.wins, ipm_tel.losses, ipm_tel.sign_test_p, ipm_tel.median_gain, ipm_tel.worst_regression, ipm_tel.canary_max_gain);
    println!("[calibrate] split={BLIND_SPLIT_ID} P1_ALM: p1_alm_accepted={alm_acc} n={} wins={} losses={} sign_test_p={:.4} med={:+.3}pp worst={:.3}pp canary_max_gain={:+.3}pp", alm_tel.n_cases, alm_tel.wins, alm_tel.losses, alm_tel.sign_test_p, alm_tel.median_gain, alm_tel.worst_regression, alm_tel.canary_max_gain);
    println!("[calibrate] wrote {} | sha256={}", out_path.display(), signed.sha256);
}
