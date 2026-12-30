//! First-principles bounded calibration profile (`20` params, SHA-256 tamper-verified, `0` unsafe).
use crate::calibration_gate::CalibrationTelemetry;
use crate::p1_alm_calib::P1AlmCalib;
use crate::sha256::sha256_hex;
use serde::{Deserialize, Serialize};

#[inline]
fn ok(v: f64, lo: f64, hi: f64) -> bool { v.is_finite() && v >= lo && v <= hi }

/// 10 dimensionless IPM regularization & Mehrotra/Gondzio step parameters (`Default == baseline_aa4b914`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IpmCalib {
    pub reg_warm_decay: f64, pub reg_init_dh: f64, pub reg_grow_early: f64, pub reg_div_last: f64,
    pub reg_clean_decay: f64, pub guided_kkt_gate: f64, pub sigma_aff_slope: f64,
    pub sigma_reg_floor: f64, pub mcc_step_boost: f64, pub mcc_accept_delta: f64,
}

impl IpmCalib {
    pub const fn baseline_aa4b914() -> Self {
        Self {
            reg_warm_decay: 0.25, reg_init_dh: 1e-4, reg_grow_early: 8.0, reg_div_last: 3.0,
            reg_clean_decay: 0.5, guided_kkt_gate: 0.25, sigma_aff_slope: 0.45,
            sigma_reg_floor: 0.1, mcc_step_boost: 0.12, mcc_accept_delta: 0.04,
        }
    }
    pub fn is_valid(&self) -> bool {
        ok(self.reg_warm_decay, 0.05, 0.75) && ok(self.reg_init_dh, 1e-6, 1e-2)
            && ok(self.reg_grow_early, 2.0, 20.0) && ok(self.reg_div_last, 1.5, 10.0)
            && ok(self.reg_clean_decay, 0.1, 0.9) && ok(self.guided_kkt_gate, 0.05, 1.0)
            && ok(self.sigma_aff_slope, 0.1, 0.75) && ok(self.sigma_reg_floor, 0.01, 0.35)
            && ok(self.mcc_step_boost, 0.03, 0.30) && ok(self.mcc_accept_delta, 0.01, 0.15)
    }
}
impl Default for IpmCalib { fn default() -> Self { Self::baseline_aa4b914() } }

/// 10 dimensionless Plugin P1+H1 Stage-1 Polyak-CFM parameters (`Default == baseline_aa4b914`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct P1Calib {
    pub alpha_init: f64, pub alpha_grow: f64, pub alpha_max: f64, pub alpha_decay: f64,
    pub cfm_beta_cap: f64, pub w_p: f64, pub w_q: f64, pub w_mw: f64, pub w_th: f64, pub cong_edge_scale: f64,
}

impl P1Calib {
    pub const fn baseline_aa4b914() -> Self {
        Self {
            alpha_init: 0.95, alpha_grow: 1.04, alpha_max: 1.6, alpha_decay: 0.68,
            cfm_beta_cap: 0.8, w_p: 0.50, w_q: 0.18, w_mw: 0.22, w_th: 0.10, cong_edge_scale: 0.01,
        }
    }
    pub fn is_valid(&self) -> bool {
        ok(self.alpha_init, 0.3, 1.5) && ok(self.alpha_grow, 1.0, 1.2)
            && ok(self.alpha_max, 1.0, 3.0) && ok(self.alpha_decay, 0.3, 0.9)
            && ok(self.cfm_beta_cap, 0.0, 0.95) && ok(self.w_p, 0.1, 0.85)
            && ok(self.w_q, 0.02, 0.5) && ok(self.w_mw, 0.02, 0.6)
            && ok(self.w_th, 0.01, 0.4) && ok(self.cong_edge_scale, 1e-4, 0.25)
            && self.alpha_max >= self.alpha_init
    }
}
impl Default for P1Calib { fn default() -> Self { Self::baseline_aa4b914() } }

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationProfile {
    #[serde(default)] pub ipm: IpmCalib,
    #[serde(default)] pub p1: P1Calib,
    #[serde(default)] pub p1_alm: P1AlmCalib,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedCalibrationFile {
    pub schema_version: u32,
    pub baseline_sha: String,
    pub zero_posthoc_offset: bool,
    pub ipm_accepted: bool,
    pub p1_accepted: bool,
    #[serde(default)] pub p1_alm_accepted: bool,
    #[serde(default)] pub ipm_telemetry: Option<CalibrationTelemetry>,
    #[serde(default)] pub p1_telemetry: Option<CalibrationTelemetry>,
    #[serde(default)] pub p1_alm_telemetry: Option<CalibrationTelemetry>,
    pub profile: CalibrationProfile,
    pub sha256: String,
}

impl CalibrationProfile {
    pub const fn baseline_aa4b914() -> Self {
        Self { ipm: IpmCalib::baseline_aa4b914(), p1: P1Calib::baseline_aa4b914(), p1_alm: P1AlmCalib::baseline_wp3() }
    }
    pub fn is_valid(&self) -> bool { self.ipm.is_valid() && self.p1.is_valid() && self.p1_alm.is_valid() }

    /// Canonical sorted-key JSON string (`{:.12e}` for cross-parser IEEE-754 invariance) for SHA-256 signing.
    pub fn canonical_json(&self) -> String {
        let (a, b, c) = (&self.ipm, &self.p1, &self.p1_alm);
        format!(
            "{{\"ipm\":{{\"guided_kkt_gate\":{:.12e},\"mcc_accept_delta\":{:.12e},\"mcc_step_boost\":{:.12e},\"reg_clean_decay\":{:.12e},\"reg_div_last\":{:.12e},\"reg_grow_early\":{:.12e},\"reg_init_dh\":{:.12e},\"reg_warm_decay\":{:.12e},\"sigma_aff_slope\":{:.12e},\"sigma_reg_floor\":{:.12e}}},\"p1\":{{\"alpha_decay\":{:.12e},\"alpha_grow\":{:.12e},\"alpha_init\":{:.12e},\"alpha_max\":{:.12e},\"cfm_beta_cap\":{:.12e},\"cong_edge_scale\":{:.12e},\"w_mw\":{:.12e},\"w_p\":{:.12e},\"w_q\":{:.12e},\"w_th\":{:.12e}}},\"p1_alm\":{{\"ang_thr\":{:.12e},\"eps_g_decay\":{:.12e},\"eps_g_init\":{:.12e},\"flow_thr\":{:.12e},\"lbfgs_bt\":{:.12e},\"rho_grow_hi\":{:.12e},\"rho_grow_lo\":{:.12e},\"rho_init_scale\":{:.12e}}}}}",
            a.guided_kkt_gate, a.mcc_accept_delta, a.mcc_step_boost, a.reg_clean_decay, a.reg_div_last, a.reg_grow_early, a.reg_init_dh, a.reg_warm_decay, a.sigma_aff_slope, a.sigma_reg_floor,
            b.alpha_decay, b.alpha_grow, b.alpha_init, b.alpha_max, b.cfm_beta_cap, b.cong_edge_scale, b.w_mw, b.w_p, b.w_q, b.w_th,
            c.ang_thr, c.eps_g_decay, c.eps_g_init, c.flow_thr, c.lbfgs_bt, c.rho_grow_hi, c.rho_grow_lo, c.rho_init_scale,
        )
    }
    pub fn digest_sha256(&self) -> String { sha256_hex(self.canonical_json().as_bytes()) }

    pub fn to_signed_file(&self, baseline_sha: &str, ipm_accepted: bool, p1_accepted: bool) -> SignedCalibrationFile {
        self.to_signed_file_v3(baseline_sha, ipm_accepted, p1_accepted, false, None, None, None)
    }
    pub fn to_signed_file_with_telemetry(&self, baseline_sha: &str, ipm_accepted: bool, p1_accepted: bool, ipm_t: Option<CalibrationTelemetry>, p1_t: Option<CalibrationTelemetry>) -> SignedCalibrationFile {
        self.to_signed_file_v3(baseline_sha, ipm_accepted, p1_accepted, false, ipm_t, p1_t, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn to_signed_file_v3(&self, baseline_sha: &str, ipm_accepted: bool, p1_accepted: bool, p1_alm_accepted: bool, ipm_telemetry: Option<CalibrationTelemetry>, p1_telemetry: Option<CalibrationTelemetry>, p1_alm_telemetry: Option<CalibrationTelemetry>) -> SignedCalibrationFile {
        SignedCalibrationFile { schema_version: 2, baseline_sha: baseline_sha.to_string(), zero_posthoc_offset: true, ipm_accepted, p1_accepted, p1_alm_accepted, ipm_telemetry, p1_telemetry, p1_alm_telemetry, profile: *self, sha256: self.digest_sha256() }
    }

    pub fn from_json_verified(raw: &str) -> Result<Self, String> {
        let f: SignedCalibrationFile = serde_json::from_str(raw).map_err(|e| format!("invalid calibration JSON: {e}"))?;
        if f.schema_version != 2 { return Err(format!("unsupported schema_version {} (expected 2)", f.schema_version)); }
        if !f.zero_posthoc_offset { return Err("zero_posthoc_offset must be true".into()); }
        if !f.profile.is_valid() { return Err("calibration parameter out of bounds or non-finite".into()); }
        if !f.ipm_accepted && f.profile.ipm != IpmCalib::baseline_aa4b914() { return Err("ipm_accepted=false but IPM parameters differ from baseline".into()); }
        if !f.p1_accepted && f.profile.p1 != P1Calib::baseline_aa4b914() { return Err("p1_accepted=false but P1 parameters differ from baseline".into()); }
        if !f.p1_alm_accepted && f.profile.p1_alm != P1AlmCalib::default() { return Err("p1_alm_accepted=false but P1Alm parameters differ from baseline".into()); }
        let expect = f.profile.digest_sha256();
        if f.sha256 != expect { return Err(format!("SHA-256 mismatch: file={} expected={expect}", f.sha256)); }
        Ok(f.profile)
    }

    pub fn from_json_or_baseline(raw: &str) -> Self {
        Self::from_json_verified(raw).unwrap_or_else(|_| Self::baseline_aa4b914())
    }
}

impl Default for CalibrationProfile { fn default() -> Self { Self::baseline_aa4b914() } }
