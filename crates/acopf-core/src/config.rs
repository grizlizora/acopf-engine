use crate::calibration::CalibrationProfile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuMode { #[default] Auto, Cpu, Gpu }

/// Honest P6 Sheaf decomposition mode (`#17`: `Off` on single machine so 0 duplicate ND overhead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum P6SheafMode { #[default] Off, DistributedMultiArea }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SolverConfig {
    pub tol_feasibility: f64,
    pub tol_optimality: f64,
    pub max_ipm_iters: usize,
    pub max_pdas_iters: usize,
    pub enable_td_envelope: bool,
    pub enable_fas_warmstart: bool,
    pub fas_min_buses: usize,
    pub enable_pdas_polish: bool,
    pub enable_lyapunov_bus: bool,
    pub enable_t_dual: bool,
    pub enable_p1_certificate: bool,
    pub enable_p4_island_guard: bool,
    pub enable_p7_load_shed_escalation: bool,
    pub p6_sheaf_mode: P6SheafMode,
    pub include_branch_flows: Option<bool>,
    pub gpu_mode: GpuMode,
    pub calibration: CalibrationProfile,
    pub seed: u64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            tol_feasibility: 1e-10,
            tol_optimality: 1e-8,
            max_ipm_iters: 100,
            max_pdas_iters: 25,
            enable_td_envelope: true,
            enable_fas_warmstart: false,
            fas_min_buses: 15_000,
            enable_pdas_polish: true,
            enable_lyapunov_bus: true,
            enable_t_dual: true,
            enable_p1_certificate: false,
            enable_p4_island_guard: true,
            enable_p7_load_shed_escalation: true,
            p6_sheaf_mode: P6SheafMode::Off,
            include_branch_flows: None,
            gpu_mode: GpuMode::Auto,
            calibration: CalibrationProfile::baseline_aa4b914(),
            seed: 42,
        }
    }
}
