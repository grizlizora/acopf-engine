//! Canonical Leave-Grid-Family-Out (LGFO) calibration split & 6-criteria paired sign-test gate (`B7`/`WP-5`, `0` unsafe).
use serde::{Deserialize, Serialize};

pub const BLIND_SPLIT_ID: &str = "pglib-lgfo-v3";
pub const BLIND_P1_MAX_BUSES: usize = 1400;

/// Strict family-disjoint TRAIN split (`ieee` + `small_misc` families, `<= 300` buses).
pub const TRAIN_CASES: &[&str] = &[
    "pglib_opf_case3_lmbd.m", "pglib_opf_case5_pjm.m", "pglib_opf_case14_ieee.m",
    "sad/pglib_opf_case14_ieee__sad.m", "pglib_opf_case24_ieee_rts.m", "pglib_opf_case30_as.m",
    "pglib_opf_case30_ieee.m", "pglib_opf_case39_epri.m", "pglib_opf_case57_ieee.m",
    "pglib_opf_case60_c.m", "pglib_opf_case118_ieee.m", "sad/pglib_opf_case118_ieee__sad.m",
    "pglib_opf_case200_activ.m", "pglib_opf_case300_ieee.m",
];

/// Strict family-disjoint VAL split (`goc` + `sdet` families, `<= 800` buses).
pub const VAL_CASES: &[&str] = &[
    "pglib_opf_case179_goc.m", "sad/pglib_opf_case179_goc__sad.m",
    "pglib_opf_case500_goc.m", "sad/pglib_opf_case500_goc__sad.m",
    "pglib_opf_case588_sdet.m", "sad/pglib_opf_case588_sdet__sad.m",
    "pglib_opf_case793_goc.m", "sad/pglib_opf_case793_goc__sad.m",
];

/// Strict family-disjoint BLIND split (`pegase` + `rte` + `k` families — zero sibling overlap with TRAIN/VAL).
pub const BLIND_CASES: &[&str] = &[
    "pglib_opf_case89_pegase.m", "api/pglib_opf_case89_pegase__api.m", "sad/pglib_opf_case89_pegase__sad.m",
    "pglib_opf_case1354_pegase.m", "api/pglib_opf_case1354_pegase__api.m", "sad/pglib_opf_case1354_pegase__sad.m",
    "pglib_opf_case1888_rte.m", "pglib_opf_case1951_rte.m",
    "pglib_opf_case2383wp_k.m", "pglib_opf_case2848_rte.m", "pglib_opf_case2868_rte.m",
    "pglib_opf_case2869_pegase.m", "pglib_opf_case3120sp_k.m", "pglib_opf_case6470_rte.m",
];

/// Canonical grid-family classifier enforcing zero-leakage Leave-Grid-Family-Out splits (`WP-5`).
pub fn case_family(rel: &str) -> &'static str {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    let stem = base.split("__").next().unwrap_or(base).trim_end_matches(".m");
    if stem.contains("_ieee") { "ieee" }
    else if stem.contains("_goc") { "goc" }
    else if stem.contains("_sdet") { "sdet" }
    else if stem.contains("_pegase") { "pegase" }
    else if stem.contains("_rte") { "rte" }
    else if stem.ends_with("_k") { "k" }
    else if stem.contains("_snem") { "snem" }
    else { "small_misc" }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationTelemetry {
    pub split_id: String,
    pub n_cases: usize,
    pub wins: usize,
    pub losses: usize,
    pub sign_test_p: f64,
    pub median_gain: f64,
    pub trimmed_mean_gain: f64,
    pub worst_regression: f64,
    pub canary_max_gain: f64,
}

/// Exact one-sided binomial sign-test p-value: `P(Bin(n, 0.5) >= wins)` computed in log-space (0 overflow for any `n`).
pub fn exact_sign_test_p(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    if n == 0 || wins == 0 { return 1.0; }
    let log_scale = -(n as f64) * std::f64::consts::LN_2;
    let (mut log_comb, mut p_sum) = (0.0f64, 0.0f64);
    for k in 0..=n {
        if k > 0 { log_comb += ((n - k + 1) as f64).ln() - (k as f64).ln(); }
        if k >= wins { p_sum += (log_comb + log_scale).exp(); }
    }
    p_sum.clamp(0.0, 1.0)
}

fn median_val(sorted: &[f64]) -> f64 {
    if sorted.is_empty() { return 0.0; }
    let m = sorted.len() / 2;
    if sorted.len() % 2 == 1 { sorted[m] } else { 0.5 * (sorted[m - 1] + sorted[m]) }
}

fn trimmed_mean_val(sorted: &[f64]) -> f64 {
    if sorted.is_empty() { return 0.0; }
    let slice = if sorted.len() >= 4 { &sorted[1..sorted.len() - 1] } else { sorted };
    slice.iter().sum::<f64>() / (slice.len() as f64)
}

/// Evaluates all 6 Principle #6 acceptance criteria on paired per-case gains (`> 0` = improvement):
/// 1. `bad_regressions == 0`, 2. `median_gain >= min_gain`, 3. `trimmed_mean_gain >= min_gain`,
/// 4. `exact_sign_test_p(wins, losses) <= 0.05`, 5. `worst_regression <= max_worst_regression`,
/// 6. Beats `canary_max_gain.max(0.0)` and `2.0 * canary_max_gain.max(0.0)`.
pub fn evaluate_paired_gate(
    paired_gains: &[f64], bad_regressions: usize, min_gain: f64,
    max_worst_regression: f64, canary_gains: &[f64],
) -> (bool, CalibrationTelemetry) {
    let mut sorted: Vec<f64> = paired_gains.iter().copied().filter(|x| x.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let wins = sorted.iter().filter(|&&g| g > 1e-9).count();
    let losses = sorted.iter().filter(|&&g| g < -1e-9).count();
    let sign_test_p = exact_sign_test_p(wins, losses);
    let median_gain = median_val(&sorted);
    let trimmed_mean_gain = trimmed_mean_val(&sorted);
    let worst_regression = sorted.first().map_or(0.0, |&g| (-g).max(0.0));
    let canary_max_gain = canary_gains.iter().copied().filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    let c_pos = if canary_max_gain.is_finite() { canary_max_gain.max(0.0) } else { 0.0 };

    let accepted = !sorted.is_empty()
        && sorted.len() == paired_gains.len()
        && bad_regressions == 0
        && median_gain >= min_gain
        && trimmed_mean_gain >= min_gain
        && sign_test_p <= 0.05
        && worst_regression <= max_worst_regression
        && median_gain > c_pos
        && median_gain >= 2.0 * c_pos
        && trimmed_mean_gain >= 2.0 * c_pos;

    let tel = CalibrationTelemetry {
        split_id: BLIND_SPLIT_ID.to_string(), n_cases: sorted.len(), wins, losses, sign_test_p,
        median_gain, trimmed_mean_gain, worst_regression,
        canary_max_gain: if canary_max_gain.is_finite() { canary_max_gain } else { 0.0 },
    };
    (accepted, tel)
}
