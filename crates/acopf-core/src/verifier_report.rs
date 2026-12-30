use crate::physics_verifier::VerificationConfig;
use crate::solution::VerificationReport;

#[allow(clippy::too_many_arguments)]
pub fn check_thresholds(
    reasons: &mut Vec<String>,
    cfg: VerificationConfig,
    mp: f64,
    mq: f64,
    mv: f64,
    mpg: f64,
    mqg: f64,
    mth: f64,
    mang: f64,
    rvio: f64,
) {
    if mp > cfg.tol_power {
        reasons.push(format!("P balance violation {mp:.3e} > {:.1e}", cfg.tol_power));
    }
    if mq > cfg.tol_power {
        reasons.push(format!("Q balance violation {mq:.3e} > {:.1e}", cfg.tol_power));
    }
    if mv > cfg.tol_bounds {
        reasons.push(format!("|V| bound violation {mv:.3e}"));
    }
    if mpg > cfg.tol_bounds {
        reasons.push(format!("Pg bound violation {mpg:.3e}"));
    }
    if mqg > cfg.tol_bounds {
        reasons.push(format!("Qg bound violation {mqg:.3e}"));
    }
    if mth > cfg.tol_thermal {
        reasons.push(format!("thermal S_ij violation {mth:.3e}"));
    }
    if mang > cfg.tol_angle {
        reasons.push(format!("angle diff violation {mang:.3e}"));
    }
    if rvio > cfg.tol_angle {
        reasons.push(format!("ref bus angle != 0 ({rvio:.3e})"));
    }
}

pub fn invalid_report(nan: bool, reasons: Vec<String>) -> VerificationReport {
    VerificationReport {
        feasible: false,
        has_nan_or_inf: nan,
        max_p_mismatch: f64::INFINITY,
        mean_p_mismatch: f64::INFINITY,
        max_q_mismatch: f64::INFINITY,
        mean_q_mismatch: f64::INFINITY,
        max_vm_violation: f64::INFINITY,
        max_pg_violation: f64::INFINITY,
        max_qg_violation: f64::INFINITY,
        max_thermal_violation: f64::INFINITY,
        max_angle_violation: f64::INFINITY,
        ref_angle_violation: f64::INFINITY,
        total_cost: f64::NAN,
        worst_bus_id: 0,
        worst_branch_idx: None,
        failure_reasons: reasons,
    }
}
